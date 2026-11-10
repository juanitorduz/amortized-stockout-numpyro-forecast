"""Head-to-head: the v1 approach and the v2 system on the same cold-start series.

v1 and v2 were first evaluated on different synthetic panels, so their
headline numbers are not comparable. This script rebuilds v1 exactly as the
``full`` preset ran it, but on the v2 panel-training series: the example
panel model (path sampled with ``innovations``, mean-field SVI), the
Gaussian-mixture population prior on its pooled per-series posteriors, and
the fixed-14-day amortizer. Then every approach forecasts the same v2 cold
series (known-store and new-store splits):

- ``k = 14``: v1's native setting;
- ``k = 28``: v1 sees only the last 14 days (its input length is fixed),
  v2 the full 28;
- day 0: v1's population prior predictive vs v2's hierarchical predictive.

Scores are also broken down by the realized availability of the test day,
which is where the two approaches differ.

The v2 amortizers (Kalman prior, and the earlier sampled-path prior) are
loaded from step 3. Every method in one split and context length shares the
forecast key, and the bootstrap pairs per-series CRPS against the v2
store-aware amortizer.
"""

from __future__ import annotations

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from bayesflow import BasicEstimator

from amortized_stockout.amortized.dataset import simulate_set
from amortized_stockout.amortized.estimator import (
    build_estimator,
    load_estimator,
    save_estimator,
    train_estimator,
)
from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.config import FULL, Paths
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.evaluation import metrics
from amortized_stockout.evaluation.coldstart import (
    MIN_SCALE,
    ColdStartData,
    ForecastResult,
    amortized_forecast,
    make_coldstart_data,
    paired_bootstrap,
    prior_predictive_forecast,
    score_results,
)
from amortized_stockout.evaluation.coldstart_v2 import (
    amortized_forecast_v2,
    amortizer_recovery,
    day0_forecast,
)
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.panel_fit import (
    draw_panel_posterior,
    fit_panel,
    series_posterior,
)
from amortized_stockout.model.panel_model import make_panel_model
from amortized_stockout.model.priors import PopulationPrior, pooled_panel_draws
from common import parse, setup, write_json

log = logging.getLogger(__name__)
REFERENCE = "v2_amortized_store"
V1_CONTEXT = FULL.simulation.context_length


def build_v1(
    cfg_seed: int, paths: Paths, train_panel: Panel
) -> tuple[PopulationPrior, BasicEstimator, dict[str, float]]:
    """Fit the example panel model, pool its posteriors into the GMM prior, train v1's amortizer."""
    scale = train_panel.scale()
    sales = train_panel.values(schema.COL_SALES)
    t_train = train_panel.t_train
    y_train = jnp.asarray(sales[:t_train] / scale, dtype=jnp.float32)
    covariates = jnp.asarray(train_panel.inputs(FULL.panel_feature_names), dtype=jnp.float32)
    model = make_panel_model(
        series_to_store=jnp.asarray(train_panel.store_index, dtype=jnp.int32),
        n_stores=train_panel.n_stores,
        n_series=train_panel.n_series,
        n_cov=len(FULL.panel_feature_names),
    )
    key_fit, key_draw, key_sim = jax.random.split(jax.random.PRNGKey(cfg_seed), 3)
    t0 = time.perf_counter()
    fit = fit_panel(key_fit, model, covariates[:, :t_train, :], y_train, FULL.svi)
    seconds_fit = time.perf_counter() - t0
    posterior = series_posterior(draw_panel_posterior(key_draw, fit, FULL.svi))
    params, state0 = pooled_panel_draws(
        posterior,
        scale,
        covariate_index=FULL.covariate_index,
        level_offset_index=FULL.level_offset_index,
        dow0=train_panel.dow0,
    )
    prior = PopulationPrior.fit(
        params, state0, n_components=FULL.population_components, seed=cfg_seed
    )
    sampler = CovariateWindowSampler.from_panel(train_panel, FULL.feature_names, V1_CONTEXT)
    t0 = time.perf_counter()
    train_set = simulate_set(key_sim, prior, sampler, FULL.simulation)
    estimator = build_estimator(FULL.estimator)
    history = train_estimator(estimator, train_set.as_bayesflow(), FULL.estimator, verbose=0)
    seconds_train = time.perf_counter() - t0
    save_estimator(estimator, paths.estimator("v1_population"))
    prior.save(str(paths.root / "population_prior_v1.npz"))
    meta = {
        "panel_fit_seconds": seconds_fit,
        "panel_final_loss": float(fit.losses[-500:].mean()),
        "drift_scale_mean": float(posterior["drift_scale"].mean()),
        "seasonal_amplitude_mean": float(posterior["seasonal"].std(axis=-1).mean()),
        "simulate_and_train_seconds": seconds_train,
        "final_loss": float(history["loss"][-1]),
    }
    log.info("v1 rebuilt on the v2 panel: %s", meta)
    return prior, estimator, meta


AVAILABILITY_BUCKETS = (("in stock", 0.9, 1.01), ("partial", 0.5, 0.9), ("severe", -0.01, 0.5))
"""Test days by realized availability: ``[low, high)``."""


def by_availability(results: list[ForecastResult], data: ColdStartData) -> pl.DataFrame:
    """Scaled CRPS, median bias and 90% coverage per method, by the test day's availability."""
    scale = np.maximum(data.scale, MIN_SCALE)[:, None]
    availability = data.cov_test[:, :, 0]
    rows = []
    for result in results:
        crps = metrics.crps(result.sales, data.y_test) / scale
        bias = (np.median(result.sales, axis=1) - data.y_test) / scale
        lo, hi = np.quantile(result.sales, [0.05, 0.95], axis=1)
        covered = (data.y_test >= lo) & (data.y_test <= hi)
        for bucket, low, high in AVAILABILITY_BUCKETS:
            mask = (availability >= low) & (availability < high)
            rows.append(
                {
                    "method": result.name,
                    "availability": bucket,
                    "share_of_days": float(mask.mean()),
                    "crps_scaled": float(crps[mask].mean()),
                    "median_bias_scaled": float(bias[mask].mean()),
                    "coverage": float(covered[mask].mean()),
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    """Run the head-to-head."""
    cfg, paths = setup(parse("Compare the v1 approach with the v2 system on the same series."))
    train_panel = load_panel(paths.panel("train"))
    if (
        paths.estimator("v1_population").exists()
        and (paths.root / "population_prior_v1.npz").exists()
    ):
        prior_v1 = PopulationPrior.load(str(paths.root / "population_prior_v1.npz"))
        estimator_v1 = load_estimator(paths.estimator("v1_population"))
        meta: dict[str, object] = {"v1": "loaded"}
    else:
        prior_v1, estimator_v1, v1_meta = build_v1(cfg.seed, paths, train_panel)
        meta = {"v1": v1_meta}
    prior_v2 = HierarchicalPrior.load(paths.hier_prior)
    prior_latent = HierarchicalPrior.load(paths.hier_prior_latent)
    estimator_v2 = load_estimator(paths.estimator("store"))
    estimator_latent = load_estimator(paths.estimator("store_latent"))
    truth_frame = pl.read_parquet(paths.truth_frame) if paths.truth_frame.exists() else None
    rng = np.random.default_rng(cfg.seed + 700)
    key = jax.random.PRNGKey(cfg.seed + 700)
    n = cfg.n_forecast_samples
    scores, boots, recoveries, by_day = [], [], [], []

    for split in ("cold_known", "cold_new"):
        panel = load_panel(paths.panel(split))
        demand_origin = panel.values(schema.COL_TRUE_DEMAND)[panel.t_train - 1]
        for k in (V1_CONTEXT, 28):
            key, k_fc = jax.random.split(key)
            data = make_coldstart_data(panel, cfg.feature_names, k)
            data_v1 = make_coldstart_data(panel, cfg.feature_names, V1_CONTEXT)
            v1 = amortized_forecast(
                estimator_v1, data_v1, name="v1_amortized_population", n_samples=n, key=k_fc
            )
            results: list[ForecastResult] = [
                amortized_forecast_v2(
                    estimator_v2,
                    prior_v2,
                    data,
                    k_max=cfg.k_max,
                    name=REFERENCE,
                    n_samples=n,
                    key=k_fc,
                    with_context=True,
                    warm_timing=False,
                ),
                amortized_forecast_v2(
                    estimator_latent,
                    prior_latent,
                    data,
                    k_max=cfg.k_max,
                    name="v2_amortized_store_sampled_path_prior",
                    n_samples=n,
                    key=k_fc,
                    with_context=True,
                    warm_timing=False,
                ),
                v1,
            ]
            tag = [pl.lit(split).alias("split"), pl.lit(k).alias("k")]
            scores.append(score_results(results, data).with_columns(*tag))
            by_day.append(by_availability(results, data).with_columns(*tag))
            for on_demand in (False, True):
                boots.append(
                    paired_bootstrap(
                        results,
                        data,
                        reference=REFERENCE,
                        n_boot=cfg.n_bootstrap,
                        rng=rng,
                        on_demand=on_demand,
                    ).with_columns(*tag)
                )
            if truth_frame is not None:
                for result in results:
                    if result.theta is not None:
                        recoveries.append(
                            amortizer_recovery(
                                result.theta,
                                data,
                                truth_frame,
                                cfg.feature_names,
                                demand_origin=demand_origin,
                            ).with_columns(pl.lit(result.name).alias("method"), *tag)
                        )
            log.info(
                "%s k=%d:\n%s",
                split,
                k,
                scores[-1]
                .filter(pl.col("stratum") == "all")
                .select("method", "crps_scaled", "coverage", "width", "demand_crps_scaled"),
            )
        # Day 0.
        key, k0 = jax.random.split(key)
        data0 = make_coldstart_data(panel, cfg.feature_names, V1_CONTEXT)
        results0 = [
            day0_forecast(
                prior_v2,
                data0,
                burn_in=panel.t_train,
                name="v2_day0_hierarchical",
                n_samples=n,
                key=k0,
                with_context=True,
            ),
            prior_predictive_forecast(
                prior_v1, data0, FULL.simulation, name="v1_day0_population", n_samples=n, key=k0
            ),
        ]
        tag0 = [pl.lit(split).alias("split"), pl.lit(0).alias("k")]
        scores.append(score_results(results0, data0).with_columns(*tag0))
        boots.append(
            paired_bootstrap(
                results0, data0, reference="v2_day0_hierarchical", n_boot=cfg.n_bootstrap, rng=rng
            ).with_columns(*tag0)
        )

    pl.concat(scores, how="diagonal").write_parquet(paths.root / "v1_vs_v2_scores.parquet")
    pl.concat(boots, how="diagonal").write_parquet(paths.root / "v1_vs_v2_bootstrap.parquet")
    pl.concat(by_day, how="diagonal").write_parquet(paths.root / "v1_vs_v2_by_availability.parquet")
    if recoveries:
        pl.concat(recoveries, how="diagonal").write_parquet(
            paths.root / "v1_vs_v2_recovery.parquet"
        )
    write_json(paths.root / "v1_vs_v2.json", meta)


if __name__ == "__main__":
    main()
