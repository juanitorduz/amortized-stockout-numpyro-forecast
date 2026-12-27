r"""Scores of quantile forecasts and paired comparisons between methods.

Every method of the study is reduced to the same 19 quantile levels
(`src.names.QUANTILES`), so one score treats sample-based and quantile-based
forecasts alike. The score is the CRPS approximated on those levels,

$$
\text{CRPS}(F, y) \approx \frac{2}{19} \sum_{q} \rho_q\left(y - F^{-1}(q)\right),
$$

with the pinball loss $\rho_q$ computed by ``utilsforecast``. It is not the
exact CRPS: it does not score the tails beyond the 5% and 95% levels, and for a
calibrated Normal forecast it is about 5% above the exact value.
"""

from collections.abc import Sequence
from datetime import date
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
from jaxtyping import Float
from scipy.stats import bootstrap
from utilsforecast.losses import mqloss

from src.data import FORECAST_SCHEMA
from src.names import QUANTILE_COLUMNS, QUANTILES, Column, Score

Verdict = Literal["better", "not worse", "worse", "undecided"]
"""The outcome of comparing a method with a reference (see `verdict()`)."""


class Comparison(NamedTuple):
    """A paired difference of mean scores between a method and a reference.

    Attributes
    ----------
    difference
        Mean score of the method minus mean score of the reference. Negative
        favors the method.
    low, high
        The bounds of the bootstrap interval of ``difference``.
    reference
        Mean score of the reference.
    """

    difference: float
    low: float
    high: float
    reference: float


def quantile_forecast(
    draws: Float[np.ndarray, " draws time series"],
    unique_id: Sequence[str],
    ds: Sequence[date],
    method: str,
) -> pl.DataFrame:
    """Reduce forecast draws to the quantile forecast frame.

    Sales cannot be negative, so the draws are clipped at zero first.

    Parameters
    ----------
    draws
        Sales draws in sale units, shape ``(draws, time, series)``.
    unique_id
        The series labels, in the order of the last axis.
    ds
        The forecast dates, in the order of the time axis.
    method
        The name of the method.

    Returns
    -------
    polars.DataFrame
        A frame in the `src.data.FORECAST_SCHEMA` layout.
    """
    quantiles = np.quantile(np.clip(draws, 0.0, None), QUANTILES, axis=0)
    num_days, num_series = quantiles.shape[1:]
    frame = pl.DataFrame(
        {
            Column.UNIQUE_ID: np.repeat(np.asarray(unique_id), num_days),
            Column.DS: list(ds) * num_series,
            Column.METHOD: method,
            **{
                name: quantiles[i].T.reshape(-1).astype(np.float64)
                for i, name in enumerate(QUANTILE_COLUMNS)
            },
        }
    )
    return FORECAST_SCHEMA.validate(frame)


def score_forecasts(forecasts: pl.DataFrame, actuals: pl.DataFrame) -> pl.DataFrame:
    """Score quantile forecasts against the observed sales.

    Parameters
    ----------
    forecasts
        Quantile forecasts in the `src.data.FORECAST_SCHEMA` layout, of one or
        several methods.
    actuals
        The observed sales, with the columns ``unique_id``, ``ds`` and ``y``.

    Returns
    -------
    polars.DataFrame
        One row per method, series and day with the columns

        - ``y`` and ``crps`` (the approximation on 19 levels);
        - ``covered``: the sales lie in the central 90% interval;
        - ``below`` and ``above``: the sales lie under the 5% quantile, or
          over the 95% quantile;
        - ``lower_at_zero``: the 5% quantile is zero. Sales are never
          negative, so such an interval can only be missed from above and
          its nominal coverage is 95%, not 90%;
        - ``zero_width``: the 5% and the 95% quantile are equal;
        - ``pit`` (the number of quantile levels below the sales, 0 to 19)
          and ``pit_ties`` (the number of levels equal to the sales). For a
          calibrated forecast without ties ``pit`` is uniform over its 20
          values. Sales and quantiles clipped at zero tie at zero: the PIT of
          such a cell lies anywhere from ``pit`` to ``pit + pit_ties``.

    Raises
    ------
    pandera.errors.SchemaError
        If ``forecasts`` breaks `src.data.FORECAST_SCHEMA`.
    ValueError
        If a forecast row has no observed sales.
    """
    keys = [Column.METHOD, Column.UNIQUE_ID, Column.DS]
    forecasts = FORECAST_SCHEMA.validate(forecasts)
    scored = forecasts.join(
        actuals.select(Column.UNIQUE_ID, Column.DS, Column.Y), on=[Column.UNIQUE_ID, Column.DS]
    )
    if scored.height != forecasts.height or scored[Column.Y].null_count() > 0:
        msg = "every forecast row needs observed sales"
        raise ValueError(msg)
    scored = scored.with_row_index("cell").with_columns(pl.col("cell").cast(pl.String))
    pinball = mqloss(
        scored.select("cell", Column.Y, *QUANTILE_COLUMNS),
        models={"pinball": list(QUANTILE_COLUMNS)},
        quantiles=np.asarray(QUANTILES),
        id_col="cell",
    )
    low, high = QUANTILE_COLUMNS[0], QUANTILE_COLUMNS[-1]
    return (
        scored.join(pinball, on="cell")
        .select(
            *keys,
            Column.Y,
            (2.0 * pl.col("pinball")).alias(Score.CRPS),
            pl.col(Column.Y).is_between(pl.col(low), pl.col(high)).alias(Score.COVERED),
            (pl.col(Column.Y) < pl.col(low)).alias(Score.BELOW),
            (pl.col(Column.Y) > pl.col(high)).alias(Score.ABOVE),
            (pl.col(low) == 0.0).alias(Score.LOWER_AT_ZERO),
            (pl.col(low) == pl.col(high)).alias(Score.ZERO_WIDTH),
            pl.sum_horizontal([pl.col(name) < pl.col(Column.Y) for name in QUANTILE_COLUMNS])
            .cast(pl.Int32)
            .alias(Score.PIT),
            pl.sum_horizontal([pl.col(name) == pl.col(Column.Y) for name in QUANTILE_COLUMNS])
            .cast(pl.Int32)
            .alias(Score.PIT_TIES),
        )
        .sort(keys)
    )


def _mean_of_sums(
    sums: Float[np.ndarray, " *resamples clusters"],
    counts: Float[np.ndarray, " *resamples clusters"],
    axis: int = -1,
) -> Float[np.ndarray, " *resamples"]:
    """Mean over cells from per-cluster sums and counts."""
    return sums.sum(axis=axis) / counts.sum(axis=axis)


def paired_bootstrap(
    scores: pl.DataFrame,
    method: str,
    reference: str,
    *,
    keys: Sequence[str] = (Column.UNIQUE_ID, Column.DS),
    cluster: str = Column.UNIQUE_ID,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> Comparison:
    """Compare the mean score of a method with a reference on the same cells.

    The clusters are resampled with replacement and both methods keep the same
    resample, with ``scipy.stats.bootstrap`` and its percentile interval.
    Resampling series treats the days of a series as dependent. Resampling
    products (``cluster="product_id"``) also treats the series of a product as
    dependent.

    Parameters
    ----------
    scores
        One row per method and cell, with the columns ``method``, ``crps``,
        the ``keys`` and the ``cluster`` column.
    method, reference
        The two methods to compare.
    keys
        The columns that identify a cell. Only cells scored for both methods
        enter the comparison.
    cluster
        The column whose values are resampled.
    n_resamples
        Number of bootstrap resamples.
    confidence_level
        Level of the interval.
    seed
        Seed of the resampling.

    Returns
    -------
    Comparison
        The mean difference, its interval and the mean score of the reference.

    Raises
    ------
    ValueError
        If the two methods share no cell, or if the shared cells belong to
        fewer than two clusters.
    """
    columns = list(dict.fromkeys([*keys, cluster]))
    ours = scores.filter(pl.col(Column.METHOD) == method).select(*columns, Score.CRPS)
    theirs = scores.filter(pl.col(Column.METHOD) == reference).select(*columns, Score.CRPS)
    paired = ours.join(theirs, on=columns, suffix="_reference")
    if paired.is_empty():
        msg = f"{method!r} and {reference!r} share no scored cell"
        raise ValueError(msg)
    clusters = (
        paired.group_by(cluster)
        .agg(
            (pl.col(Score.CRPS) - pl.col("crps_reference")).sum().alias("difference"),
            pl.col("crps_reference").sum().alias("reference"),
            pl.len().cast(pl.Float64).alias("cells"),
        )
        .sort(cluster)
    )
    if clusters.height < 2:
        msg = f"the bootstrap needs at least two values of {cluster!r}, got {clusters.height}"
        raise ValueError(msg)
    difference, cells = clusters["difference"].to_numpy(), clusters["cells"].to_numpy()
    interval = bootstrap(
        (difference, cells),
        _mean_of_sums,
        paired=True,
        vectorized=True,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        method="percentile",
        rng=seed,
    ).confidence_interval
    return Comparison(
        difference=float(difference.sum() / cells.sum()),
        low=float(interval.low),
        high=float(interval.high),
        reference=float(clusters["reference"].sum() / cells.sum()),
    )


def verdict(comparison: Comparison, margin: float = 0.02) -> Verdict:
    """Classify a comparison with the rule fixed before the study was run.

    Parameters
    ----------
    comparison
        A paired comparison whose score is lower for a better forecast.
    margin
        The non-inferiority margin, as a share of the reference score.

    Returns
    -------
    str
        The first that applies: ``"better"`` if the whole interval is below
        zero, ``"not worse"`` if its upper bound is below the margin,
        ``"worse"`` if the whole interval is above zero, and ``"undecided"``
        otherwise. An interval between zero and the margin is ``"not worse"``.
    """
    if comparison.high < 0.0:
        return "better"
    if comparison.high < margin * comparison.reference:
        return "not worse"
    if comparison.low > 0.0:
        return "worse"
    return "undecided"
