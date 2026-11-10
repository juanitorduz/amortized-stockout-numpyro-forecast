"""v2 step 4: the cold-start evaluation.

For both cold splits (known store, new store) and every context length in
``eval_contexts`` the store-aware amortizer, its no-store ablation, the
per-series mean-field VI reference under the same hierarchical prior and the
model-free baselines forecast the test window; on the known-store split the
store-aware amortizer also runs with the new-store context (the paired
control of the store-context test). When trained, the store amortizer built on
the sampled-path panel fit's prior runs too (the downstream ablation of the
Kalman filter), with the same forecast key as the reference so the
bootstrap is paired. Day 0 (no sales seen) is forecast from
the hierarchical predictive with and without the store, against the
store-siblings baseline. Scores are stratified, bootstrapped against the
store-aware amortizer, kept per series, and the amortized posteriors are
checked against the generator truth.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import jax
import numpy as np
import polars as pl

from amortized_stockout.amortized.estimator import load_estimator
from amortized_stockout.data import schema
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation.coldstart import (
    baseline_forecasts,
    make_coldstart_data,
    paired_bootstrap,
    score_results,
)
from amortized_stockout.evaluation.coldstart_v2 import (
    amortized_forecast_v2,
    amortizer_recovery,
    day0_forecast,
    per_series_scores,
    sibling_counts,
    store_sibling_forecast,
    svi_forecast_v2,
)
from amortized_stockout.io import save_npz
from amortized_stockout.model.hier_prior import HierarchicalPrior
from common import parse, setup, write_json

log = logging.getLogger(__name__)
SPLITS = ("cold_known", "cold_new")
REFERENCE = "amortized_store"
LATENT_PATH = "amortized_store_latent_path"
SAVE_FORECASTS_AT = 14
TIMING_AT = 14


def main() -> None:
    """Run v2 step 4."""
    cfg, paths = setup(parse("Evaluate the v2 cold-start system."))
    prior = HierarchicalPrior.load(paths.hier_prior)
    estimators = {kind: load_estimator(paths.estimator(kind)) for kind in ("store", "nostore")}
    # The Kalman-filter ablation: the store amortizer trained on the prior of the
    # sampled-path panel fit (skipped when it was not trained).
    prior_latent = (
        HierarchicalPrior.load(paths.hier_prior_latent)
        if paths.hier_prior_latent.exists()
        else None
    )
    if prior_latent is not None and paths.estimator("store_latent").exists():
        estimators["store_latent"] = load_estimator(paths.estimator("store_latent"))
    train_panel = load_panel(paths.panel("train"))
    truth_frame = pl.read_parquet(paths.truth_frame) if paths.truth_frame.exists() else None
    rng = np.random.default_rng(cfg.seed + 500)
    key = jax.random.PRNGKey(cfg.seed + 500)
    n = cfg.n_forecast_samples
    scores, series_scores, boots, recoveries = [], [], [], []
    meta: dict[str, object] = {"splits": {}, "timings": {}}

    for split in SPLITS:
        panel = load_panel(paths.panel(split))
        siblings = sibling_counts(train_panel, make_coldstart_data(panel, cfg.feature_names, 1))
        meta["splits"][split] = {
            "n_series": panel.n_series,
            "n_stores": panel.n_stores,
            "siblings_histogram": {
                str(k): int(v)
                for k, v in zip(*np.unique(siblings, return_counts=True), strict=True)
            },
        }
        demand_origin = (
            panel.values(schema.COL_TRUE_DEMAND)[panel.t_train - 1]
            if panel.has_true_demand
            else None
        )
        for k in cfg.eval_contexts:
            key, k_a, k_b, k_c, _k_d = jax.random.split(key, 5)
            data = make_coldstart_data(panel, cfg.feature_names, k)
            timing = k == TIMING_AT
            t0 = time.perf_counter()
            results = baseline_forecasts(data, n_samples=n, rng=rng)
            results.append(
                amortized_forecast_v2(
                    estimators["store"],
                    prior,
                    data,
                    k_max=cfg.k_max,
                    name=REFERENCE,
                    n_samples=n,
                    key=k_a,
                    with_context=True,
                    warm_timing=timing,
                )
            )
            if split == "cold_known":
                results.append(
                    amortized_forecast_v2(
                        estimators["store"],
                        prior,
                        data,
                        k_max=cfg.k_max,
                        name="amortized_store_as_new",
                        n_samples=n,
                        key=k_a,
                        with_context=True,
                        as_new_store=True,
                        warm_timing=False,
                    )
                )
            results.append(
                amortized_forecast_v2(
                    estimators["nostore"],
                    prior,
                    data,
                    k_max=cfg.k_max,
                    name="amortized_nostore",
                    n_samples=n,
                    key=k_b,
                    with_context=False,
                    warm_timing=timing,
                )
            )
            if prior_latent is not None and "store_latent" in estimators:
                results.append(
                    amortized_forecast_v2(
                        estimators["store_latent"],
                        prior_latent,
                        data,
                        k_max=cfg.k_max,
                        name=LATENT_PATH,
                        n_samples=n,
                        key=k_a,
                        with_context=True,
                        warm_timing=False,
                    )
                )
            ref_cfg = replace(cfg.reference, burn_in=panel.t_train - k)
            results.append(
                svi_forecast_v2(
                    prior, data, ref_cfg, name="svi_hierarchical", key=k_c, warm_timing=timing
                )
            )
            seconds = time.perf_counter() - t0
            meta["timings"][f"{split}_k{k}"] = seconds
            scored = score_results(results, data).with_columns(
                pl.lit(split).alias("split"), pl.lit(k).alias("k")
            )
            scores.append(scored)
            series_scores.append(
                per_series_scores(results, data, siblings=siblings).with_columns(
                    pl.lit(split).alias("split"), pl.lit(k).alias("k")
                )
            )
            for on_demand in (False, True) if data.demand_test is not None else (False,):
                boots.append(
                    paired_bootstrap(
                        results,
                        data,
                        reference=REFERENCE,
                        n_boot=cfg.n_bootstrap,
                        rng=rng,
                        on_demand=on_demand,
                    ).with_columns(pl.lit(split).alias("split"), pl.lit(k).alias("k"))
                )
            if truth_frame is not None and demand_origin is not None:
                for result in results:
                    if result.theta is not None:
                        recoveries.append(
                            amortizer_recovery(
                                result.theta,
                                data,
                                truth_frame,
                                cfg.feature_names,
                                demand_origin=demand_origin,
                            ).with_columns(
                                pl.lit(result.name).alias("method"),
                                pl.lit(split).alias("split"),
                                pl.lit(k).alias("k"),
                            )
                        )
            if k == SAVE_FORECASTS_AT:
                payload = {
                    "series_ids": np.asarray(data.series_ids),
                    "y_context": data.y_context,
                    "y_test": data.y_test,
                    "availability_test": data.cov_test[:, :, 0],
                    "availability_context": data.cov_context[:, :, 0],
                    "siblings": siblings,
                }
                if data.demand_test is not None:
                    payload["demand_test"] = data.demand_test
                for result in results:
                    payload[f"sales__{result.name}"] = result.sales[:, : min(n, 200)]
                    if result.demand is not None:
                        payload[f"demand__{result.name}"] = result.demand[:, : min(n, 200)]
                save_npz(paths.coldstart_forecasts_v2(split, k), payload)
            log.info(
                "%s k=%d (%.0fs):\n%s",
                split,
                k,
                seconds,
                scored.filter(pl.col("stratum") == "all").select(
                    "method", "crps_scaled", "coverage", "demand_crps_scaled", "seconds_cold"
                ),
            )

        # Day 0: nothing observed; the hierarchical predictive vs the store's siblings.
        key, k_e, k_f = jax.random.split(key, 3)
        data0 = make_coldstart_data(panel, cfg.feature_names, cfg.eval_contexts[0])
        results0 = [
            day0_forecast(
                prior,
                data0,
                burn_in=panel.t_train,
                name="day0_hierarchical_store",
                n_samples=n,
                key=k_e,
                with_context=True,
            ),
            day0_forecast(
                prior,
                data0,
                burn_in=panel.t_train,
                name="day0_hierarchical_global",
                n_samples=n,
                key=k_f,
                with_context=False,
            ),
            *(
                [
                    day0_forecast(
                        prior_latent,
                        data0,
                        burn_in=panel.t_train,
                        name="day0_latent_path_store",
                        n_samples=n,
                        key=k_e,
                        with_context=True,
                    )
                ]
                if prior_latent is not None
                else []
            ),
            store_sibling_forecast(train_panel, data0, name="store_siblings", n_samples=n, rng=rng),
        ]
        scores.append(
            score_results(results0, data0).with_columns(
                pl.lit(split).alias("split"), pl.lit(0).alias("k")
            )
        )
        series_scores.append(
            per_series_scores(results0, data0, siblings=siblings).with_columns(
                pl.lit(split).alias("split"), pl.lit(0).alias("k")
            )
        )
        boots.append(
            paired_bootstrap(
                results0,
                data0,
                reference="day0_hierarchical_store",
                n_boot=cfg.n_bootstrap,
                rng=rng,
            ).with_columns(pl.lit(split).alias("split"), pl.lit(0).alias("k"))
        )
        log.info(
            "%s day 0:\n%s",
            split,
            scores[-1]
            .filter(pl.col("stratum") == "all")
            .select("method", "crps", "crps_scaled", "coverage"),
        )

    pl.concat(scores, how="diagonal").write_parquet(paths.coldstart_scores_v2)
    pl.concat(series_scores, how="diagonal").write_parquet(paths.coldstart_series_scores_v2)
    pl.concat(boots, how="diagonal").write_parquet(paths.coldstart_bootstrap_v2)
    if recoveries:
        pl.concat(recoveries, how="diagonal").write_parquet(paths.amortizer_recovery_v2)
    meta.update(
        {
            "reference": REFERENCE,
            "eval_contexts": list(cfg.eval_contexts),
            "n_forecast_samples": n,
            "n_bootstrap": cfg.n_bootstrap,
            "svi_steps": cfg.reference.svi_steps,
            "note": (
                "Context lengths share one calendar (the last k training days), so k strata are "
                "calendar-confounded; read them as a report, not a monotonicity test."
            ),
        }
    )
    write_json(paths.evaluation_meta_v2, meta)


if __name__ == "__main__":
    main()
