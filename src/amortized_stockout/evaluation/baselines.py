"""Model-free forecast baselines on short contexts."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int

from amortized_stockout.typing import typechecked


@typechecked
def seasonal_naive_samples(
    history: Float[np.ndarray, " n_series context"],
    horizon: int,
    *,
    n_samples: int,
    rng: np.random.Generator,
    period: int = 7,
) -> Float[np.ndarray, " n_series n_samples horizon"]:
    """Seasonal-naive forecast with bootstrapped in-sample residuals.

    The point forecast repeats the last ``period`` observations; the predictive
    spread resamples the one-step seasonal-naive errors observed inside the
    context (``history[t] - history[t - period]``), so the baseline is
    probabilistic and scorable with CRPS. A context of ``period`` days or
    fewer has no such errors, so the deviations from the context mean are
    resampled instead (and the point forecast cycles through the whole
    context). Samples are clipped at zero.

    Parameters
    ----------
    history
        Observed context per series.
    horizon
        Steps to forecast.
    n_samples
        Samples per series.
    rng
        NumPy generator.
    period
        Seasonal period.

    Returns
    -------
    Float[np.ndarray, "n_series n_samples horizon"]
        Forecast samples.
    """
    n_series, context = history.shape
    if context <= period:
        point = history[:, np.arange(horizon) % context]
        residuals = history - history.mean(axis=1, keepdims=True)
    else:
        point = history[:, -period:][:, np.arange(horizon) % period]
        residuals = history[:, period:] - history[:, :-period]
    idx = rng.integers(0, residuals.shape[1], size=(n_series, n_samples, horizon))
    sampled = np.take_along_axis(residuals[:, None, :], idx, axis=2)
    return np.maximum(point[:, None, :] + sampled, 0.0)


@typechecked
def mean_level_samples(
    history: Float[np.ndarray, " n_series context"],
    horizon: int,
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> Float[np.ndarray, " n_series n_samples horizon"]:
    """Flat forecast at the context mean with bootstrapped deviations from the mean."""
    mean = history.mean(axis=1, keepdims=True)
    residuals = history - mean
    idx = rng.integers(0, history.shape[1], size=(history.shape[0], n_samples, horizon))
    sampled = np.take_along_axis(residuals[:, None, :], idx, axis=2)
    return np.maximum(mean[:, None, :] + sampled, 0.0)


@typechecked
def availability_adjusted_seasonal_naive_samples(
    history: Float[np.ndarray, " n_series context"],
    availability_context: Float[np.ndarray, " n_series context"],
    availability_future: Float[np.ndarray, " n_series horizon"],
    *,
    n_samples: int,
    rng: np.random.Generator,
    severe: float = 0.5,
    period: int = 7,
) -> Float[np.ndarray, " n_series n_samples horizon"]:
    """Seasonal naive on availability-adjusted sales, re-censored by future availability.

    A structure-free way to use the availability feature, the way a
    practitioner would: context sales on partially available days are divided
    by the availability to approximate demand, days with a severe stockout
    (availability below ``severe``) are imputed with the mean adjusted demand
    of the other context days (so a near-zero sale is not copied into the
    forecast), the seasonal naive (with bootstrapped residuals) forecasts that
    demand, and the samples are multiplied by the realized future availability
    so they are comparable with sales forecasts conditional on availability.

    Parameters
    ----------
    history
        Observed context sales per series.
    availability_context
        Availability over the context.
    availability_future
        Availability over the horizon.
    n_samples
        Samples per series.
    rng
        NumPy generator.
    severe
        Availability below which a context day is imputed instead of adjusted.
    period
        Seasonal period.

    Returns
    -------
    Float[np.ndarray, "n_series n_samples horizon"]
        Forecast samples of sales.
    """
    adjusted = history / np.maximum(availability_context, severe)
    severe_day = availability_context < severe
    fallback = np.where(severe_day, np.nan, adjusted)
    with np.errstate(invalid="ignore"):
        fill = np.nanmean(fallback, axis=1, keepdims=True)
    fill = np.where(np.isnan(fill), history.mean(axis=1, keepdims=True), fill)
    demand = np.where(severe_day, fill, adjusted)
    horizon = availability_future.shape[1]
    samples = seasonal_naive_samples(demand, horizon, n_samples=n_samples, rng=rng, period=period)
    return samples * availability_future[:, None, :]


@typechecked
def store_sibling_samples(
    train_sales: Float[np.ndarray, " n_train t_train"],
    train_stores: Int[np.ndarray, " n_train"],
    dow0_train: int,
    store_id: Int[np.ndarray, " n_series"],
    dow0_test: Int[np.ndarray, " n_series"],
    horizon: int,
    *,
    n_samples: int,
    rng: np.random.Generator,
    period: int = 7,
) -> Float[np.ndarray, " n_series n_samples horizon"]:
    """Day-0 baseline: resample the store's panel series' training sales on the same weekday.

    It knows the store and the calendar and nothing about the product; a
    series whose store has no panel series (a new store) resamples every
    panel series.

    Parameters
    ----------
    train_sales
        Training-window sales of the panel series.
    train_stores
        Store label of each panel series.
    dow0_train
        Weekday of the first training day.
    store_id
        Store label of each cold series.
    dow0_test
        Weekday of each cold series' first horizon day.
    horizon
        Steps to forecast.
    n_samples
        Samples per series and day.
    rng
        NumPy generator.
    period
        Seasonal period.

    Returns
    -------
    Float[np.ndarray, "n_series n_samples horizon"]
        Forecast samples of sales.
    """
    weekday = (np.arange(train_sales.shape[1]) + dow0_train) % period
    out = np.empty((store_id.shape[0], n_samples, horizon))
    for i, store in enumerate(store_id):
        in_store = train_stores == store
        members = train_sales[in_store] if in_store.any() else train_sales
        for h in range(horizon):
            pool = members[:, weekday == (int(dow0_test[i]) + h) % period].ravel()
            out[i, :, h] = rng.choice(pool, size=n_samples, replace=True)
    return out
