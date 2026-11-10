"""Step 6: the cold-start evaluation, scored against the pre-registered criteria.

On both cold splits and every context length ``k`` (plus day 0) the methods
are run on the same series and reduced to daily scores
(`amortized_stockout.evaluation.scoring.DailyScores`):

- ``final``: the amortizer ensemble (replicates pooled) on the hierarchical
  prior; at day 0, that prior's predictive;
- ``final_r<i>``: each replicate alone;
- ``mixture_prior``: the amortizer trained on the mixture prior (ablation);
  at day 0, the mixture's predictive;
- ``reference_vi``: per-series VI under the hierarchical prior, the context
  filtered exactly (the non-amortized reference);
- baselines: ``seasonal_naive``, ``seasonal_naive_adjusted`` and, at day 0,
  ``store_siblings``;
- ``v1``, ``v2``: the frozen forecasts of the earlier systems (where they
  exist for that split and ``k``).

Everything downstream (tables, bootstraps, the criteria, figures, summary)
is an aggregate of the saved daily scores.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

import jax
import numpy as np
import polars as pl

from amortized_stockout.amortized.estimator import load_estimator
from amortized_stockout.config import REFERENCES, SPLITS, Config, Paths
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.evaluation import scoring
from amortized_stockout.evaluation.coldstart import (
    ColdStartData,
    Forecast,
    amortized_forecast,
    baseline_forecasts,
    day0_forecast,
    make_coldstart_data,
    reference_forecast,
    sibling_counts,
    sibling_forecast,
)
from amortized_stockout.evaluation.recovery import amortizer_recovery
from amortized_stockout.evaluation.scoring import DailyScores
from amortized_stockout.io import save_npz
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.priors import load_prior
from common import parse, setup, write_json

log = logging.getLogger(__name__)

FINAL: str = "final"
QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
SAVED_FORECASTS: tuple[str, ...] = (FINAL, "reference_vi", "mixture_prior", "seasonal_naive")
"""Methods whose forecast quantiles are kept for the figures."""

COVERAGE_RANGE: tuple[float, float] = (0.85, 0.95)
BASELINES_AT_K: tuple[str, ...] = ("reference_vi", "seasonal_naive", "seasonal_naive_adjusted")
BASELINES_AT_DAY0: tuple[str, ...] = ("store_siblings",)


class Methods:
    """The trained objects every method needs, loaded once."""

    def __init__(self, cfg: Config, paths: Paths) -> None:
        self.cfg = cfg
        self.train = load_panel(paths.panel("train"))
        self.hierarchical = HierarchicalPrior.load(paths.prior("hierarchical"))
        self.mixture = load_prior("mixture", paths.prior("mixture"))
        self.replicates = [
            load_estimator(paths.estimator("hierarchical", r)) for r in range(cfg.n_replicates)
        ]
        self.mixture_estimator = [load_estimator(paths.estimator("mixture", 0))]

    def run(self, data: ColdStartData, key: jax.Array, rng: np.random.Generator) -> list[Forecast]:
        """Every method on one split and context length (common random numbers across methods)."""
        cfg = self.cfg
        n = cfg.n_forecast_samples
        if data.context_length == 0:
            return [
                day0_forecast(self.hierarchical, data, name=FINAL, n_samples=n, key=key),
                day0_forecast(self.mixture, data, name="mixture_prior", n_samples=n, key=key),
                sibling_forecast(self.train, data, name="store_siblings", n_samples=n, rng=rng),
            ]
        amortized = {
            FINAL: self.replicates,
            **{f"final_r{r}": [est] for r, est in enumerate(self.replicates)},
            "mixture_prior": self.mixture_estimator,
        }
        out = [
            amortized_forecast(
                estimators,
                data,
                k_max=cfg.k_max,
                name=name,
                n_samples=n,
                key=key,
                seed=cfg.seed,
            )
            for name, estimators in amortized.items()
        ]
        out.append(
            reference_forecast(self.hierarchical, data, cfg.reference, name="reference_vi", key=key)
        )
        out.extend(baseline_forecasts(data, n_samples=n, rng=rng))
        return out


def forecast_quantiles(forecasts: list[Forecast], data: ColdStartData) -> dict[str, np.ndarray]:
    """Context, test window and forecast quantiles of the saved methods (figures)."""
    arrays: dict[str, np.ndarray] = {
        "series_ids": np.asarray(data.series_ids),
        "y_context": data.y_context,
        "availability_context": data.cov_context[:, :, 0],
        "y_test": data.y_test,
        "availability_test": data.cov_test[:, :, 0],
        "training_scale": data.training_scale,
        "quantiles": np.asarray(QUANTILES),
    }
    if data.demand_test is not None:
        arrays["demand_test"] = data.demand_test
    for f in forecasts:
        if f.name not in SAVED_FORECASTS:
            continue
        arrays[f"{f.name}|sales"] = np.quantile(f.sales, QUANTILES, axis=1).astype(np.float32)
        if f.demand is not None:
            arrays[f"{f.name}|demand"] = np.quantile(f.demand, QUANTILES, axis=1).astype(np.float32)
    return arrays


def load_references(split: str, k: int, data: ColdStartData) -> dict[str, DailyScores]:
    """The frozen v1/v2 scores of this split and context length, when they exist."""
    out: dict[str, DailyScores] = {}
    for name in ("v1", "v2"):
        path = REFERENCES / f"{name}.npz"
        if not path.exists():
            continue
        frozen = scoring.load_scores(path).get(f"{split}/k{k}")
        if frozen is None:
            continue
        if frozen.series_ids != tuple(data.series_ids):
            log.info("%s scores different series on %s k=%d; skipped", name, split, k)
            continue
        out[name] = frozen.renamed(name)
    return out


def headline(table: pl.DataFrame, split: str, k: int, method: str, column: str) -> float:
    """One number of the stratified table (``all`` stratum)."""
    row = table.filter(
        (pl.col("split") == split)
        & (pl.col("k") == k)
        & (pl.col("method") == method)
        & (pl.col("stratum") == "all")
    )
    return float(row[column][0]) if row.height else float("nan")


def bucket_value(
    frame: pl.DataFrame, split: str, k: int, method: str, bucket: str, column: str
) -> float:
    """One number of the by-availability table."""
    row = frame.filter(
        (pl.col("split") == split)
        & (pl.col("k") == k)
        & (pl.col("method") == method)
        & (pl.col("availability") == bucket)
    )
    return float(row[column][0]) if row.height else float("nan")


def criteria(
    cfg: Config,
    table: pl.DataFrame,
    availability: pl.DataFrame,
    bootstrap: pl.DataFrame,
) -> dict[str, object]:
    """The four pre-registered success criteria (`PLAN_FINAL.md`), evaluated."""
    k0 = cfg.headline_context
    contexts = [*cfg.eval_contexts, 0]
    c1: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        final = headline(table, split, k0, FINAL, "crps_scaled")
        v1 = headline(table, split, k0, "v1", "crps_scaled")
        c1[split] = {
            "final": final,
            "v1": v1,
            "pass": bool(final < v1) if np.isfinite(v1) else None,
        }

    def boot(split: str, reference: str, target: str) -> tuple[float, float] | None:
        """95% interval of ``final - reference`` at the headline context, if computed."""
        rows = bootstrap.filter(
            (pl.col("split") == split)
            & (pl.col("k") == k0)
            & (pl.col("method") == FINAL)
            & (pl.col("reference") == reference)
            & (pl.col("target") == target)
        )
        return (float(rows["ci_low"][0]), float(rows["ci_high"][0])) if rows.height else None

    c2: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        severe = boot(split, "v2", "sales|severe stockout")
        in_stock = boot(split, "v2", "sales|in stock")
        c2[split] = {
            "severe_stockout": {
                "final": bucket_value(
                    availability, split, k0, FINAL, "severe stockout", "crps_scaled"
                ),
                "v2": bucket_value(availability, split, k0, "v2", "severe stockout", "crps_scaled"),
                "diff_ci": severe,
            },
            "in_stock": {
                "final": bucket_value(availability, split, k0, FINAL, "in stock", "crps_scaled"),
                "v2": bucket_value(availability, split, k0, "v2", "in stock", "crps_scaled"),
                "diff_ci": in_stock,
            },
        }
        # Better on severe stockout days: the paired difference is negative with
        # its 95% interval below zero. Not worse in stock: the interval reaches zero.
        c2[split]["pass"] = (
            bool(severe[1] < 0 and in_stock[0] <= 0)
            if severe is not None and in_stock is not None
            else None
        )
    c3 = {
        split: {f"k={k}": headline(table, split, k, FINAL, "coverage") for k in contexts}
        for split in SPLITS
    }
    for row in c3.values():
        values = [v for key, v in row.items() if key.startswith("k=")]
        row["pass"] = all(COVERAGE_RANGE[0] <= v <= COVERAGE_RANGE[1] for v in values)
    c4: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        cells: dict[str, object] = {}
        ok = True
        for k in contexts:
            final = headline(table, split, k, FINAL, "crps_scaled")
            others = BASELINES_AT_DAY0 if k == 0 else BASELINES_AT_K
            values = {name: headline(table, split, k, name, "crps_scaled") for name in others}
            cells[f"k={k}"] = {FINAL: final, **values}
            ok &= all(final < v for v in values.values() if np.isfinite(v))
        cells["pass"] = ok
        c4[split] = cells
    return {
        "1_beats_v1_at_headline_k": c1,
        "2_stockout_days_vs_v2": c2,
        "3_coverage_in_range": c3,
        "4_beats_reference_and_baselines": c4,
        "headline_context": k0,
        "coverage_range": list(COVERAGE_RANGE),
    }


def main() -> None:
    """Run step 6."""
    cfg, paths = setup(parse("Evaluate the cold-start system."))
    methods = Methods(cfg, paths)
    truth = pl.read_parquet(paths.truth_frame) if paths.truth_frame.exists() else None
    key = jax.random.PRNGKey(cfg.seed + 6)
    rng = np.random.default_rng(cfg.seed + 6)
    all_scores: dict[str, DailyScores] = {}
    tables, availability, boots, recoveries = [], [], [], []
    timings: dict[str, dict[str, float]] = {}
    sizes: dict[str, int] = {}
    for split in SPLITS:
        panel: Panel = load_panel(paths.panel(split))
        sizes[split] = panel.n_series
        siblings = None
        for k in (*cfg.eval_contexts, 0):
            data = make_coldstart_data(panel, cfg.feature_names, k)
            if siblings is None:
                siblings = sibling_counts(methods.train, data)
            cell_key = jax.random.fold_in(key, 1000 * SPLITS.index(split) + k)
            forecasts = methods.run(data, cell_key, rng)
            scores = {f.name: f.scores(data) for f in forecasts}
            scores.update(load_references(split, k, data))
            save_npz(paths.forecasts(split, k), forecast_quantiles(forecasts, data))
            tag = {"split": split, "k": k}
            strata = data.strata()
            if split == "cold_known":
                strata["few_siblings"] = siblings <= 1
            for name, s in scores.items():
                all_scores[f"{split}/k{k}/{name}"] = s
                tables.append(
                    scoring.summarize(s, data.y_test, data.training_scale, strata).with_columns(
                        **{c: pl.lit(v) for c, v in tag.items()}
                    )
                )
                availability.append(
                    scoring.by_availability(
                        s, data.y_test, data.cov_test[:, :, 0], data.training_scale
                    ).with_columns(**{c: pl.lit(v) for c, v in tag.items()})
                )
            for f in forecasts:
                timings[f"{split}/k{k}/{f.name}"] = {
                    "seconds": f.seconds,
                    "seconds_first": f.seconds_first,
                }
            # Paired bootstraps, always ``final - other`` (negative: the final system is better):
            # over all days, for sales and demand, and over the days of each availability bucket.
            final = scores[FINAL]
            test_availability = data.cov_test[:, :, 0]
            day_sets: dict[str, tuple[str, np.ndarray | None]] = {
                "sales": ("sales", None),
                "demand": ("demand", None),
                **{
                    f"sales|{bucket}": (
                        "sales",
                        (test_availability >= low) & (test_availability < high),
                    )
                    for bucket, low, high in scoring.AVAILABILITY_BUCKETS
                },
            }
            for name, other in scores.items():
                if name == FINAL:
                    continue
                for label, (target, days) in day_sets.items():
                    row = scoring.paired_bootstrap(
                        final,
                        other,
                        data.training_scale,
                        target=target,
                        days=days,
                        n_boot=cfg.n_bootstrap,
                        rng=rng,
                    )
                    if row is not None:
                        boots.append({**asdict(row), "target": label, **tag})
            if truth is not None and data.demand_origin is not None:
                for f in forecasts:
                    if f.theta is None:
                        continue
                    recoveries.append(
                        amortizer_recovery(
                            f.theta,
                            data.series_ids,
                            data.training_scale,
                            data.demand_origin,
                            data.cov_context[:, -1, :],
                            data.dow_origin,
                            truth,
                            cfg.feature_names,
                        ).with_columns(
                            pl.lit(f.name).alias("method"),
                            **{c: pl.lit(v) for c, v in tag.items()},
                        )
                    )
            means = {
                name: scoring.per_series(s, data.y_test, data.training_scale)["crps_scaled"].mean()
                for name, s in scores.items()
            }
            log.info("%s k=%d: %s", split, k, ", ".join(f"{n} {v:.3f}" for n, v in means.items()))
    scoring.save_scores(paths.scores, all_scores)
    table = pl.concat(tables, how="diagonal_relaxed")
    table.write_parquet(paths.scores_table)
    by_avail = pl.concat(availability, how="diagonal_relaxed")
    by_avail.write_parquet(paths.by_availability)
    bootstrap = pl.DataFrame(boots)
    bootstrap.write_parquet(paths.bootstrap)
    if recoveries:
        pl.concat(recoveries, how="diagonal_relaxed").write_parquet(paths.amortizer_recovery)
    write_json(
        paths.evaluation_meta,
        {
            "sizes": sizes,
            "contexts": [*cfg.eval_contexts, 0],
            "n_forecast_samples": cfg.n_forecast_samples,
            "n_replicates": cfg.n_replicates,
            "timings": timings,
            "criteria": criteria(cfg, table, by_avail, bootstrap),
        },
    )


if __name__ == "__main__":
    main()
