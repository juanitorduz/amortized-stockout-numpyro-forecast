"""The single-series generative model: the simulator behind the amortizer.

The per-series slice of the panel model (`amortized_stockout.model.panel_model`):
a random-walk level with a damped AR(1) slope, a zero-sum weekly profile,
regression features and the observation model of
`amortized_stockout.model.observation`. Simulated sales are rectified,
``max(mu + sd * eps, 0)``, so they are non-negative like real sales; the
panel fit uses the Gaussian likelihood (needed for exact Kalman filtering),
which differs only on days whose expected sales are near zero.

`simulate_series` runs the dynamics from any state, optionally after a
burn-in of unobserved steps, so the same function produces

- training windows for the amortizer: ``state0 = (init_level, 0)`` at panel
  day 0, run through the burn-in to the window, so the window's state has the
  distribution it has in the panel at that point;
- forecasts: ``state0`` is the inferred state at the forecast origin and
  ``burn_in = 0``.

Parameters move between `SeriesParams` and the unconstrained vector the
amortizer infers (`params_to_unconstrained`, `unconstrained_to_params`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Int

from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.typing import Array, Key, typechecked

SEASON_PERIOD: int = 7


class SeriesParams(NamedTuple):
    """Static parameters of one series (on the scaled axis except ``log_scale``).

    Every field may carry leading batch dimensions (the tuple is a JAX pytree
    and vectorizes with ``jax.vmap``).
    """

    log_scale: Float[Array, ...]
    drift_scale: Float[Array, ...]
    phi_trend: Float[Array, ...]
    tau_trend: Float[Array, ...]
    b_avail: Float[Array, ...]
    floor: Float[Array, ...]
    sigma: Float[Array, ...]
    seasonal: Float[Array, "... 7"]
    b: Float[Array, "... n_cov"]


class SeriesState(NamedTuple):
    """The latent state ``(level, slope)`` of one series at a point in time."""

    level: Float[Array, ...]
    slope: Float[Array, ...]


class SeriesPath(NamedTuple):
    """One simulated window (after burn-in).

    Attributes
    ----------
    y_scaled
        Sales on the scaled axis (non-negative).
    y_raw
        Sales in sale units (``y_scaled * exp(log_scale)``).
    demand_raw
        Full-availability expected demand in sale units (no availability
        factor, no observation noise).
    level, slope
        The latent paths over the window.
    state_last
        The state at the last step, the seed of a forecast.
    """

    y_scaled: Float[Array, "... duration"]
    y_raw: Float[Array, "... duration"]
    demand_raw: Float[Array, "... duration"]
    level: Float[Array, "... duration"]
    slope: Float[Array, "... duration"]
    state_last: SeriesState


def _zero_sum_basis(period: int) -> Float[np.ndarray, " period period_minus_one"]:
    """Orthonormal basis of the zero-sum subspace of ``R^period``."""
    centered = np.eye(period)[:, : period - 1] - 1.0 / period
    q, _ = np.linalg.qr(centered)
    return q


ZERO_SUM_BASIS: Float[np.ndarray, " 7 6"] = _zero_sum_basis(SEASON_PERIOD)
"""Columns are orthonormal and each sums to zero: ``seasonal = basis @ free``."""


@typechecked
def seasonal_to_free(seasonal: Float[Array, "... 7"]) -> Float[Array, "... 6"]:
    """Coordinates of a zero-sum weekly profile in the orthonormal zero-sum basis."""
    return seasonal @ jnp.asarray(ZERO_SUM_BASIS, dtype=seasonal.dtype)


@typechecked
def free_to_seasonal(free: Float[Array, "... 6"]) -> Float[Array, "... 7"]:
    """Zero-sum weekly profile from its free coordinates."""
    return free @ jnp.asarray(ZERO_SUM_BASIS.T, dtype=free.dtype)


SCALAR_NAMES: tuple[str, ...] = (
    "log_scale",
    "log_drift_scale",
    "logit_phi_trend",
    "log_tau_trend",
    "log_b_avail",
    "logit_floor",
    "log_sigma",
)
"""Scalar entries of the unconstrained vector, followed by ``seasonal_free[6]`` and ``b``."""


def unconstrained_names(n_cov: int, feature_names: tuple[str, ...] | None = None) -> list[str]:
    """Names of the unconstrained static vector entries, in layout order.

    Parameters
    ----------
    n_cov
        Number of regression features.
    feature_names
        Optional names of the features (defaults to ``b_0, b_1, ...``).

    Returns
    -------
    list[str]
        ``7 + 6 + n_cov`` names.
    """
    b_names = (
        [f"b_{name}" for name in feature_names]
        if feature_names is not None
        else [f"b_{i}" for i in range(n_cov)]
    )
    return [*SCALAR_NAMES, *[f"seasonal_{i}" for i in range(SEASON_PERIOD - 1)], *b_names]


def n_unconstrained(n_cov: int) -> int:
    """Length of the unconstrained static vector."""
    return len(SCALAR_NAMES) + SEASON_PERIOD - 1 + n_cov


@typechecked
def params_to_unconstrained(params: SeriesParams) -> Float[Array, "... n_unconstrained"]:
    """Map `SeriesParams` to the unconstrained vector (log/logit transforms, zero-sum basis)."""
    scalars = jnp.stack(
        [
            params.log_scale,
            jnp.log(params.drift_scale),
            jax.scipy.special.logit(params.phi_trend),
            jnp.log(params.tau_trend),
            jnp.log(params.b_avail),
            jax.scipy.special.logit(params.floor),
            jnp.log(params.sigma),
        ],
        axis=-1,
    )
    return jnp.concatenate([scalars, seasonal_to_free(params.seasonal), params.b], axis=-1)


@typechecked
def unconstrained_to_params(theta: Float[Array, "... n_unconstrained"]) -> SeriesParams:
    """Inverse of `params_to_unconstrained`."""
    k = len(SCALAR_NAMES)
    return SeriesParams(
        log_scale=theta[..., 0],
        drift_scale=jnp.exp(theta[..., 1]),
        phi_trend=jax.nn.sigmoid(theta[..., 2]),
        tau_trend=jnp.exp(theta[..., 3]),
        b_avail=jnp.exp(theta[..., 4]),
        floor=jax.nn.sigmoid(theta[..., 5]),
        sigma=jnp.exp(theta[..., 6]),
        seasonal=free_to_seasonal(theta[..., k : k + SEASON_PERIOD - 1]),
        b=theta[..., k + SEASON_PERIOD - 1 :],
    )


@typechecked
def day_of_week(dow0: Int[Array, ""] | int, duration: int) -> Int[Array, " duration"]:
    """Weekday index of each step of a window starting on weekday ``dow0``."""
    return (jnp.asarray(dow0) + jnp.arange(duration)) % SEASON_PERIOD


@typechecked
def latent_paths(
    key: Key, params: SeriesParams, state0: SeriesState, duration: int
) -> tuple[Float[Array, " duration"], Float[Array, " duration"]]:
    """Run the level and slope dynamics for ``duration`` steps from ``state0``.

    ``slope_t = phi slope_{t-1} + eta_t`` and
    ``level_t = level_{t-1} + slope_t + drift_t``, the transition of
    `amortized_stockout.model.kalman`.

    Parameters
    ----------
    key
        PRNG key.
    params
        Static parameters (unbatched).
    state0
        Level and slope just before the first step.
    duration
        Number of steps.

    Returns
    -------
    tuple
        ``(level, slope)`` paths.
    """
    key_drift, key_slope = jax.random.split(key)
    drift = params.drift_scale * jax.random.normal(key_drift, (duration,))
    eta = params.tau_trend * jax.random.normal(key_slope, (duration,))

    def step(carry: Array, innovation: Array) -> tuple[Array, Array]:
        slope = params.phi_trend * carry + innovation
        return slope, slope

    _, slope = jax.lax.scan(step, state0.slope, eta)
    level = state0.level + jnp.cumsum(drift) + jnp.cumsum(slope)
    return level, slope


@typechecked
def simulate_series(
    key: Key,
    params: SeriesParams,
    state0: SeriesState,
    covariates: Float[Array, " duration n_inputs"],
    dow0: Int[Array, ""] | int,
    *,
    burn_in: int = 0,
) -> SeriesPath:
    """Simulate one window of the single-series model.

    Parameters
    ----------
    key
        PRNG key.
    params
        Static parameters (unbatched).
    state0
        Level and slope just before the first burn-in step (or the first
        window step when ``burn_in`` is ``0``).
    covariates
        Inputs over the window: availability first, then the regression
        features matching ``params.b``. Burn-in steps need no covariates
        because they are never observed.
    dow0
        Weekday of the first window step (Monday is ``0``).
    burn_in
        Unobserved dynamics steps run before the window.

    Returns
    -------
    SeriesPath
        The simulated window, including the terminal state.
    """
    duration = covariates.shape[0]
    key_latent, key_obs = jax.random.split(key)
    level_full, slope_full = latent_paths(key_latent, params, state0, burn_in + duration)
    level = level_full[burn_in:]
    slope = slope_full[burn_in:]
    seasonal_t = params.seasonal[day_of_week(dow0, duration)]
    mu_demand = level + seasonal_t + covariates[:, 1:] @ params.b
    factor = availability_factor(covariates[:, 0], params.b_avail, params.floor)
    noise = noise_sd(factor, params.sigma) * jax.random.normal(key_obs, (duration,))
    y_scaled = jnp.maximum(factor * mu_demand + noise, 0.0)
    scale = jnp.exp(params.log_scale)
    return SeriesPath(
        y_scaled=y_scaled,
        y_raw=y_scaled * scale,
        demand_raw=jnp.maximum(mu_demand, 0.0) * scale,
        level=level,
        slope=slope,
        state_last=SeriesState(level=level[-1], slope=slope[-1]),
    )


def simulate_series_batch(
    keys: Key,
    params: SeriesParams,
    state0: SeriesState,
    covariates: Float[Array, " batch duration n_inputs"],
    dow0: Int[Array, " batch"],
    *,
    burn_in: int = 0,
) -> SeriesPath:
    """`simulate_series` vectorized and jitted over a leading batch axis.

    Parameters
    ----------
    keys
        One PRNG key per window (leading batch axis).
    params, state0
        Batched parameters and initial states.
    covariates, dow0
        Batched covariate windows and start weekdays.
    burn_in
        As in `simulate_series` (static across the batch).

    Returns
    -------
    SeriesPath
        Batched paths.
    """
    return _batched_simulator(burn_in)(keys, params, state0, covariates, dow0)


@functools.lru_cache(maxsize=32)
def _batched_simulator(burn_in: int) -> Callable[..., SeriesPath]:
    """Build (and cache) the jitted, vmapped simulator for one burn-in length."""
    return jax.jit(jax.vmap(lambda k, p, s, c, d: simulate_series(k, p, s, c, d, burn_in=burn_in)))
