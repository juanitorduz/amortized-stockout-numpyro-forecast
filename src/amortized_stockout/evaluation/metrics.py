"""Probabilistic forecast scores in sale units.

All scorers take forecast samples with layout ``(n_series, n_samples, horizon)``
and ground truth ``(n_series, horizon)``, and return per-series-and-step
scores so that aggregation (over series, over horizon steps) is explicit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float
from numpyro_forecast.metrics import crps_empirical

from amortized_stockout.typing import ArrayLike, typechecked


@typechecked
def crps(
    samples: Float[ArrayLike, " n_series n_samples horizon"],
    truth: Float[ArrayLike, " n_series horizon"],
) -> Float[np.ndarray, " n_series horizon"]:
    """Empirical CRPS per series and horizon step.

    Parameters
    ----------
    samples
        Forecast samples.
    truth
        Observed values.

    Returns
    -------
    Float[np.ndarray, "n_series horizon"]
        The CRPS of each cell.
    """
    pred = jnp.moveaxis(jnp.asarray(samples, dtype=jnp.float32), 1, 0)
    return np.asarray(crps_empirical(pred, jnp.asarray(truth, dtype=jnp.float32)), dtype=np.float64)


@typechecked
def coverage(
    samples: Float[ArrayLike, " n_series n_samples horizon"],
    truth: Float[ArrayLike, " n_series horizon"],
    *,
    alpha: float = 0.9,
) -> Float[np.ndarray, " n_series horizon"]:
    """Indicator of the truth lying inside the central ``alpha`` interval, per cell.

    Parameters
    ----------
    samples
        Forecast samples.
    truth
        Observed values.
    alpha
        Nominal central interval level.

    Returns
    -------
    Float[np.ndarray, "n_series horizon"]
        ``1.0`` where the truth is covered, ``0.0`` otherwise.
    """
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}."
        raise ValueError(msg)
    lower = np.quantile(np.asarray(samples), (1 - alpha) / 2, axis=1)
    upper = np.quantile(np.asarray(samples), 1 - (1 - alpha) / 2, axis=1)
    truth_arr = np.asarray(truth)
    return ((truth_arr >= lower) & (truth_arr <= upper)).astype(np.float64)


@typechecked
def absolute_error_of_median(
    samples: Float[ArrayLike, " n_series n_samples horizon"],
    truth: Float[ArrayLike, " n_series horizon"],
) -> Float[np.ndarray, " n_series horizon"]:
    """Absolute error of the forecast median per cell."""
    median = np.median(np.asarray(samples), axis=1)
    return np.abs(median - np.asarray(truth))


@typechecked
def interval_width(
    samples: Float[ArrayLike, " n_series n_samples horizon"], *, alpha: float = 0.9
) -> Float[np.ndarray, " n_series horizon"]:
    """Width of the central ``alpha`` interval per cell (sharpness)."""
    lower = np.quantile(np.asarray(samples), (1 - alpha) / 2, axis=1)
    upper = np.quantile(np.asarray(samples), 1 - (1 - alpha) / 2, axis=1)
    return upper - lower


def summarize(
    samples: Float[ArrayLike, " n_series n_samples horizon"],
    truth: Float[ArrayLike, " n_series horizon"],
    *,
    alpha: float = 0.9,
) -> dict[str, float]:
    """Average CRPS, coverage, median absolute error and interval width over all cells.

    Parameters
    ----------
    samples
        Forecast samples.
    truth
        Observed values.
    alpha
        Nominal central interval level for coverage and width.

    Returns
    -------
    dict[str, float]
        ``crps``, ``coverage``, ``mae_median``, ``width``.
    """
    return {
        "crps": float(crps(samples, truth).mean()),
        "coverage": float(coverage(samples, truth, alpha=alpha).mean()),
        "mae_median": float(absolute_error_of_median(samples, truth).mean()),
        "width": float(interval_width(samples, alpha=alpha).mean()),
    }
