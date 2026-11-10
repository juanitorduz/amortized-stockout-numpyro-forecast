"""Step 4: the cold-start evaluation on the held-out cold-test series.

Every method sees the same ``k``-day context (the last ``k`` training days)
and the same realized covariates over the 14 test days. Methods: the trained
amortizers, per-series mean-field VI under the base and the population prior,
the prior predictives (no conditioning), and two seasonal-naive baselines.
Scores are CRPS (sale units and scaled by the context mean), 90% coverage,
median absolute error and interval width, stratified by whether the context
contains a stockout day, with paired bootstrap intervals against the base
amortizer. On synthetic data the counterfactual full-availability forecasts
are also scored against the hidden true demand. Finally, on the panel's own
training series, the warm panel forecast (76 days of history plus pooling)
is compared with the base amortizer's cold forecast from the last ``k`` days.
"""

from __future__ import annotations

import logging

import jax
import numpy as np
import polars as pl

from amortized_stockout.amortized.estimator import load_estimator
from amortized_stockout.config import AmortizerKind
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation import metrics
from amortized_stockout.evaluation.coldstart import (
    ForecastResult,
    amortized_forecast,
    baseline_forecasts,
    make_coldstart_data,
    paired_bootstrap,
    prior_predictive_forecast,
    score_results,
    svi_forecast,
)
from amortized_stockout.io import save_npz
from amortized_stockout.model.priors import BasePrior, PopulationPrior
from common import parse, read_json, setup, write_json

log = logging.getLogger(__name__)
KINDS: tuple[AmortizerKind, ...] = ("base", "population", "population_endogenous")


def main() -> None:
    """Run step 4."""
    args = parse(
        "Cold-start evaluation.",
        extra=[("--skip-svi", {"action": "store_true", "help": "Skip the per-series VI fits."})],
    )
    cfg, paths = setup(args)
    if cfg.reference.burn_in != cfg.simulation.burn_in:
        msg = "The reference fits and the simulator must use the same burn-in."
        raise ValueError(msg)
    k = cfg.simulation.context_length
    cold = load_panel(paths.panel("cold_test"))
    data = make_coldstart_data(cold, cfg.feature_names, k)
    log.info(
        "cold-test: %d series, context %d days, horizon %d; %d%% with a stockout day in context",
        data.n_series,
        k,
        data.horizon,
        int(100 * data.stockout_in_context.mean()),
    )
    key = jax.random.PRNGKey(cfg.seed + 7)
    keys = iter(jax.random.split(key, 16))
    n = cfg.n_forecast_samples
    results: list[ForecastResult] = []

    estimators = {}
    for kind in KINDS:
        if paths.estimator(kind).exists():
            estimators[kind] = load_estimator(paths.estimator(kind))
            results.append(
                amortized_forecast(
                    estimators[kind],
                    data,
                    name=f"amortized_{kind}",
                    n_samples=n,
                    key=next(keys),
                    seed=cfg.seed,
                )
            )
            log.info(
                "amortized_%s: cold %.2fs, warm %.2fs for %d series",
                kind,
                results[-1].seconds_cold,
                results[-1].seconds_warm,
                data.n_series,
            )

    base_prior = BasePrior(n_cov=cfg.n_cov)
    priors: dict[str, BasePrior | PopulationPrior] = {"base": base_prior}
    if paths.population_prior.exists():
        priors["population"] = PopulationPrior.load(str(paths.population_prior))
    svi_losses = {}
    if not args.skip_svi:
        for name, prior in priors.items():
            result, losses = svi_forecast(
                prior, data, cfg.reference, name=f"svi_{name}", key=next(keys)
            )
            results.append(result)
            svi_losses[name] = losses
            log.info(
                "svi_%s: cold %.1fs, warm %.1fs for %d series; mean final loss %.1f",
                name,
                result.seconds_cold,
                result.seconds_warm,
                data.n_series,
                float(losses[:, -100:].mean()),
            )
    for name, prior in priors.items():
        results.append(
            prior_predictive_forecast(
                prior,
                data,
                cfg.simulation,
                name=f"prior_predictive_{name}",
                n_samples=n,
                key=next(keys),
            )
        )
    results.extend(baseline_forecasts(data, n_samples=n, rng=np.random.default_rng(cfg.seed)))

    if "base" not in estimators:
        msg = "The base amortizer is the bootstrap reference; train it first (step 3, --kind base)."
        raise FileNotFoundError(msg)
    scores = score_results(results, data)
    scores.write_parquet(paths.coldstart_scores)
    log.info(
        "\n%s",
        scores.filter(pl.col("stratum") == "all").select(
            "method",
            "crps",
            "crps_scaled",
            "coverage",
            "mae_median",
            "demand_crps_scaled",
            "seconds_warm",
        ),
    )
    rng = np.random.default_rng(cfg.seed + 1)
    boot = paired_bootstrap(
        results, data, reference="amortized_base", n_boot=cfg.n_bootstrap, rng=rng
    )
    if data.demand_test is not None:
        boot = pl.concat(
            [
                boot,
                paired_bootstrap(
                    results,
                    data,
                    reference="amortized_base",
                    n_boot=cfg.n_bootstrap,
                    rng=rng,
                    on_demand=True,
                ),
            ]
        )
    boot.write_parquet(paths.coldstart_bootstrap)
    log.info("\n%s", boot)

    keep = min(n, 200)
    payload: dict[str, np.ndarray] = {
        "series_ids": np.asarray(data.series_ids),
        "y_context": data.y_context,
        "availability_context": data.cov_context[:, :, 0],
        "y_test": data.y_test,
        "availability_test": data.cov_test[:, :, 0],
        "demand_test": data.demand_test if data.demand_test is not None else np.zeros(0),
        "stockout_in_context": data.stockout_in_context,
        "methods": np.asarray([r.name for r in results]),
    }
    for r in results:
        payload[f"sales__{r.name}"] = r.sales[:, :keep].astype(np.float32)
        if r.demand is not None:
            payload[f"demand__{r.name}"] = r.demand[:, :keep].astype(np.float32)
        if r.theta is not None:
            payload[f"theta__{r.name}"] = r.theta[:, :keep].astype(np.float32)
    for name, losses in svi_losses.items():
        payload[f"svi_losses__{name}"] = losses.astype(np.float32)
    save_npz(paths.coldstart_forecasts, payload)

    # The cold-validation series: amortizers and baselines only, reported next to
    # the test scores as a check against selective reporting; the example series
    # of the figures are drawn from here.
    if paths.panel("cold_validation").exists() and estimators:
        val = make_coldstart_data(load_panel(paths.panel("cold_validation")), cfg.feature_names, k)
        val_results = [
            amortized_forecast(
                est, val, name=f"amortized_{kind}", n_samples=n, key=next(keys), seed=cfg.seed
            )
            for kind, est in estimators.items()
        ]
        val_results.extend(
            baseline_forecasts(val, n_samples=n, rng=np.random.default_rng(cfg.seed))
        )
        score_results(val_results, val).write_parquet(paths.coldstart_scores_validation)
        val_payload: dict[str, np.ndarray] = {
            "series_ids": np.asarray(val.series_ids),
            "y_context": val.y_context,
            "availability_context": val.cov_context[:, :, 0],
            "y_test": val.y_test,
            "availability_test": val.cov_test[:, :, 0],
            "demand_test": val.demand_test if val.demand_test is not None else np.zeros(0),
            "stockout_in_context": val.stockout_in_context,
            "methods": np.asarray([r.name for r in val_results]),
        }
        for r in val_results:
            val_payload[f"sales__{r.name}"] = r.sales[:, :keep].astype(np.float32)
            if r.demand is not None:
                val_payload[f"demand__{r.name}"] = r.demand[:, :keep].astype(np.float32)
            if r.theta is not None:
                val_payload[f"theta__{r.name}"] = r.theta[:, :keep].astype(np.float32)
        save_npz(paths.coldstart_forecasts_validation, val_payload)

    # Warm (panel) vs cold (base amortizer) on the panel's own training series.
    warm: dict[str, object] = {}
    if "base" in estimators and paths.panel_forecast.exists():
        train = load_panel(paths.panel("train"))
        train_data = make_coldstart_data(train, cfg.feature_names, k)
        with np.load(paths.panel_forecast) as f:
            panel_fc = f["forecast"]
        cold_fc = amortized_forecast(
            estimators["base"],
            train_data,
            name="amortized_base",
            n_samples=n,
            key=next(keys),
            seed=cfg.seed,
        )
        panel_metrics = read_json(paths.panel_metrics)
        scale = train_data.scale
        warm = {
            "n_series": train_data.n_series,
            "panel_fit_seconds": panel_metrics["seconds_fit"],
            "panel_num_steps": panel_metrics["num_steps"],
            "amortized_seconds_warm": cold_fc.seconds_warm,
            "amortized_seconds_cold": cold_fc.seconds_cold,
            "panel_model": metrics.summarize(panel_fc, train_data.y_test),
            "amortized_base_cold_context": metrics.summarize(cold_fc.sales, train_data.y_test),
            "panel_model_crps_scaled": float(
                metrics.crps(
                    panel_fc / scale[:, None, None], train_data.y_test / scale[:, None]
                ).mean()
            ),
            "amortized_base_crps_scaled": float(
                metrics.crps(
                    cold_fc.sales / scale[:, None, None], train_data.y_test / scale[:, None]
                ).mean()
            ),
        }
        log.info("warm vs cold: %s", warm)
    write_json(paths.warm_vs_cold, warm)


if __name__ == "__main__":
    main()
