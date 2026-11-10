"""Daily scores: score a forecast once, aggregate it every way the evaluation needs.

A probabilistic forecast of every cold series and test day is reduced to
per-series-and-day statistics (`DailyScores`): the CRPS of the sales
forecast, the CRPS of the counterfactual expected-demand forecast against the
hidden true demand (when both exist), and the 5%, 50% and 95% sales
quantiles. Everything reported is an aggregate of those arrays: scores by
stratum (`summarize`), paired bootstraps over series (`paired_bootstrap`) and
the breakdown by the test day's availability (`by_availability`). Because
the arrays are small, the forecasts of earlier systems are frozen as
`DailyScores` files (`save_scores`, `load_scores`) and compared with new
methods on exactly the same series.

Scaled quantities divide each series by its training-window mean sales,
floored at `MIN_SCALE` units, so a handful of near-dead series cannot
dominate a mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from jaxtyping import Bool, Float

from amortized_stockout.evaluation import metrics
from amortized_stockout.io import load_npz, save_npz
from amortized_stockout.typing import typechecked

MIN_SCALE: float = 1.0
"""Floor (sale units) of the per-series normalizer of scaled scores."""

COVERAGE_LEVEL: float = 0.9
"""Central interval reported as coverage and width."""

AVAILABILITY_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("in stock", 0.9, np.inf),
    ("partial stockout", 0.5, 0.9),
    ("severe stockout", -np.inf, 0.5),
)
"""Test days by realized availability, ``[low, high)``."""

_FIELDS = ("crps", "crps_demand", "lower", "median", "upper")


@dataclass(frozen=True)
class DailyScores:
    """Per-series-and-day statistics of one method's forecasts.

    Attributes
    ----------
    method
        Method label.
    series_ids
        Series in row order.
    crps
        CRPS of the sales forecast, sale units ``(n_series, horizon)``.
    crps_demand
        CRPS of the expected-demand forecast against true demand, or ``None``.
    lower, median, upper
        5%, 50% and 95% quantiles of the sales forecast.
    seconds
        Wall-clock of the method for all series (``nan`` when not timed).
    """

    method: str
    series_ids: tuple[str, ...]
    crps: Float[np.ndarray, " n_series horizon"]
    crps_demand: Float[np.ndarray, " n_series horizon"] | None
    lower: Float[np.ndarray, " n_series horizon"]
    median: Float[np.ndarray, " n_series horizon"]
    upper: Float[np.ndarray, " n_series horizon"]
    seconds: float = float("nan")

    @classmethod
    @typechecked
    def from_samples(
        cls,
        method: str,
        series_ids: tuple[str, ...] | list[str],
        sales: Float[np.ndarray, " n_series n_samples horizon"],
        y_test: Float[np.ndarray, " n_series horizon"],
        *,
        demand: Float[np.ndarray, " n_series n_samples horizon"] | None = None,
        demand_test: Float[np.ndarray, " n_series horizon"] | None = None,
        seconds: float = float("nan"),
    ) -> DailyScores:
        """Score forecast samples against the realized sales (and true demand)."""
        alpha = (1.0 - COVERAGE_LEVEL) / 2.0
        lower, median, upper = np.quantile(sales, [alpha, 0.5, 1.0 - alpha], axis=1)
        crps_demand = (
            metrics.crps(demand, demand_test)
            if demand is not None and demand_test is not None
            else None
        )
        return cls(
            method=method,
            series_ids=tuple(series_ids),
            crps=metrics.crps(sales, y_test),
            crps_demand=crps_demand,
            lower=lower,
            median=median,
            upper=upper,
            seconds=seconds,
        )

    def renamed(self, method: str) -> DailyScores:
        """The same scores under another label."""
        return DailyScores(
            method,
            self.series_ids,
            self.crps,
            self.crps_demand,
            self.lower,
            self.median,
            self.upper,
            self.seconds,
        )


def scale_of(training_scale: np.ndarray) -> np.ndarray:
    """Per-series normalizer of scaled scores (training mean floored at `MIN_SCALE`)."""
    return np.maximum(np.asarray(training_scale, dtype=np.float64), MIN_SCALE)


def per_series(
    scores: DailyScores,
    y_test: np.ndarray,
    training_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-series means over the horizon: scaled CRPS (sales, demand), coverage, width."""
    scale = scale_of(training_scale)
    covered = (y_test >= scores.lower) & (y_test <= scores.upper)
    out = {
        "crps": scores.crps.mean(axis=1),
        "crps_scaled": scores.crps.mean(axis=1) / scale,
        "coverage": covered.mean(axis=1),
        "width": (scores.upper - scores.lower).mean(axis=1),
        "demand_crps_scaled": np.full(len(scale), np.nan),
    }
    if scores.crps_demand is not None:
        out["demand_crps_scaled"] = scores.crps_demand.mean(axis=1) / scale
    return out


def _nanmean(x: np.ndarray) -> float:
    """Mean over the finite entries (``nan`` when there are none)."""
    finite = np.isfinite(x)
    return float(x[finite].mean()) if finite.any() else float("nan")


def summarize(
    scores: DailyScores,
    y_test: np.ndarray,
    training_scale: np.ndarray,
    strata: dict[str, Bool[np.ndarray, " n_series"]],
) -> pl.DataFrame:
    """One row per stratum: mean scores over the series in it."""
    rows = per_series(scores, y_test, training_scale)
    out = []
    for name, mask in strata.items():
        if not mask.any():
            continue
        out.append(
            {
                "method": scores.method,
                "stratum": name,
                "n_series": int(mask.sum()),
                **{key: _nanmean(value[mask]) for key, value in rows.items()},
                "seconds": scores.seconds,
            }
        )
    return pl.DataFrame(out)


@dataclass(frozen=True)
class PairedDifference:
    """A paired bootstrap of the scaled-CRPS difference ``method - reference``.

    Attributes
    ----------
    method, reference
        The two methods.
    target
        ``"sales"`` or ``"demand"``.
    n_series
        Series with at least one selected day.
    mean_diff
        Mean difference over the selected series-days (negative: ``method`` better).
    ci_low, ci_high
        95% bootstrap interval (series resampled).
    share_series_better
        Share of series on which ``method`` scores lower.
    """

    method: str
    reference: str
    target: str
    n_series: int
    mean_diff: float
    ci_low: float
    ci_high: float
    share_series_better: float


def paired_bootstrap(
    scores: DailyScores,
    reference: DailyScores,
    training_scale: np.ndarray,
    *,
    target: str = "sales",
    days: Bool[np.ndarray, " n_series horizon"] | None = None,
    n_boot: int = 2000,
    rng: np.random.Generator,
) -> PairedDifference | None:
    """Bootstrap over series of the scaled-CRPS difference ``scores - reference``.

    The statistic is the mean over the selected series-days of the scaled
    CRPS difference (all days by default; ``days`` restricts it, e.g. to the
    test days of one availability bucket, matching `by_availability`), and
    the bootstrap resamples whole series, so a series' days stay together.
    Returns ``None`` when either method has no forecast of the target.
    Negative means ``scores`` is better than ``reference``.
    """
    if scores.series_ids != reference.series_ids:
        msg = f"{scores.method} and {reference.method} score different series."
        raise ValueError(msg)
    pair = (
        (scores.crps, reference.crps)
        if target == "sales"
        else (scores.crps_demand, reference.crps_demand)
    )
    if pair[0] is None or pair[1] is None:
        return None
    mask = np.ones(pair[0].shape, dtype=bool) if days is None else np.asarray(days, dtype=bool)
    cell = (pair[0] - pair[1]) / scale_of(training_scale)[:, None]
    total = np.where(mask, cell, 0.0).sum(axis=1)
    count = mask.sum(axis=1).astype(np.float64)
    keep = count > 0
    if not keep.any():
        return None
    total, count = total[keep], count[keep]
    idx = rng.integers(0, len(total), size=(n_boot, len(total)))
    boot = total[idx].sum(axis=1) / count[idx].sum(axis=1)
    return PairedDifference(
        method=scores.method,
        reference=reference.method,
        target=target,
        n_series=int(keep.sum()),
        mean_diff=float(total.sum() / count.sum()),
        ci_low=float(np.quantile(boot, 0.025)),
        ci_high=float(np.quantile(boot, 0.975)),
        share_series_better=float((total < 0).mean()),
    )


def by_availability(
    scores: DailyScores,
    y_test: np.ndarray,
    availability_test: np.ndarray,
    training_scale: np.ndarray,
) -> pl.DataFrame:
    """Scaled CRPS, median bias and coverage on test days grouped by realized availability."""
    scale = scale_of(training_scale)[:, None]
    crps = scores.crps / scale
    bias = (scores.median - y_test) / scale
    covered = (y_test >= scores.lower) & (y_test <= scores.upper)
    rows = []
    for name, low, high in AVAILABILITY_BUCKETS:
        mask = (availability_test >= low) & (availability_test < high)
        if not mask.any():
            continue
        rows.append(
            {
                "method": scores.method,
                "availability": name,
                "share_of_days": float(mask.mean()),
                "crps_scaled": float(crps[mask].mean()),
                "median_bias_scaled": float(bias[mask].mean()),
                "coverage": float(covered[mask].mean()),
            }
        )
    return pl.DataFrame(rows)


def save_scores(path: str | Path, scores: dict[str, DailyScores]) -> None:
    """Save labelled `DailyScores` (e.g. ``"cold_known/k14"``) to one ``.npz``."""
    arrays: dict[str, np.ndarray] = {}
    for key, s in scores.items():
        arrays[f"{key}|method"] = np.asarray(s.method)
        arrays[f"{key}|series_ids"] = np.asarray(s.series_ids)
        arrays[f"{key}|seconds"] = np.asarray(s.seconds)
        for field in _FIELDS:
            value = getattr(s, field)
            if value is not None:
                arrays[f"{key}|{field}"] = np.asarray(value, dtype=np.float32)
    save_npz(path, arrays)


def load_scores(path: str | Path) -> dict[str, DailyScores]:
    """Load scores saved with `save_scores`."""
    arrays = load_npz(path)
    keys = sorted({name.split("|")[0] for name in arrays})
    out = {}
    for key in keys:

        def get(field: str, key: str = key) -> np.ndarray | None:
            value = arrays.get(f"{key}|{field}")
            return None if value is None else np.asarray(value, dtype=np.float64)

        out[key] = DailyScores(
            method=str(arrays[f"{key}|method"]),
            series_ids=tuple(str(s) for s in arrays[f"{key}|series_ids"]),
            crps=get("crps"),  # ty: ignore[invalid-argument-type]
            crps_demand=get("crps_demand"),
            lower=get("lower"),  # ty: ignore[invalid-argument-type]
            median=get("median"),  # ty: ignore[invalid-argument-type]
            upper=get("upper"),  # ty: ignore[invalid-argument-type]
            seconds=float(arrays[f"{key}|seconds"]),
        )
    return out
