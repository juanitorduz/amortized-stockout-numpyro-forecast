"""dynestyx's filter and smoother re-run for posterior draws: states, daily updates, predictions.

A fit keeps the static parameters per posterior draw. Given those, the
level/slope path of every series is linear-Gaussian, so for each draw:

- `filter_states` runs dynestyx's Kalman filter (``p(x_t | y_{1:t})``) or RTS
  smoother (``p(x_t | y_{1:T})``) over a window and returns the state of
  every day;
- `update_states` continues a filter from its last state with new days only
  (the daily production update: no refit, no re-filtering of the history);
- `one_step_moments` gives the forecast of each day from the state of the
  day before (the predictive a daily-updated forecast uses);
- `simulate_horizon` rolls out a fixed-origin forecast under any
  availability scenario.

Everything is on the scaled axis (sales divided by the series' training
mean); multiply by the scale for sale units.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Bool, Float
from numpyro import handlers

from amortized_stockout.model.kalman import (
    KalmanBackend,
    kalman_filter,
    kalman_smoother,
    local_linear_dynamics,
    predict_state,
    propagated_covariance,
    sample_state,
    simulate_forward,
)
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.model.series import SEASON_PERIOD
from amortized_stockout.typing import Array, ArrayLike, Key

UNINFORMATIVE_NOISE: float = 1e3
"""Observation noise sd (scaled axis) that makes a day carry no information."""


@dataclass(frozen=True)
class DrawParams:
    """Static parameters of ``draws`` posterior draws for ``series`` series.

    Attributes
    ----------
    init_level, drift_scale, phi, tau, b_avail, floor, sigma
        ``(draws, series)``.
    seasonal
        Weekly profile indexed by panel day modulo 7 ``(draws, series, 7)``.
    b
        Regression coefficients ``(draws, series, n_cov)``.
    """

    init_level: Array
    drift_scale: Array
    phi: Array
    tau: Array
    b_avail: Array
    floor: Array
    sigma: Array
    seasonal: Array
    b: Array

    @classmethod
    def from_fit(cls, params: dict[str, np.ndarray], draws: int | None = None) -> DrawParams:
        """From a fit's parameter dict (`PanelFitResult.params`), keeping the first ``draws``."""
        keep = slice(None) if draws is None else slice(0, draws)

        def get(name: str) -> Array:
            return jnp.asarray(params[name][keep], dtype=jnp.float32)

        return cls(
            init_level=get("init_level"),
            drift_scale=get("drift_scale"),
            phi=get("phi_trend"),
            tau=get("tau_trend"),
            b_avail=get("b_avail"),
            floor=get("floor"),
            sigma=get("sigma"),
            seasonal=get("seasonal"),
            b=jnp.swapaxes(get("b"), -1, -2),
        )

    @property
    def n_draws(self) -> int:
        """Number of draws."""
        return int(self.init_level.shape[0])

    def series(self, index: np.ndarray) -> DrawParams:
        """The same draws for a subset of series."""
        idx = jnp.asarray(index)
        return replace(
            self,
            **{
                name: getattr(self, name)[:, idx]
                for name in ("init_level", "drift_scale", "phi", "tau", "b_avail", "floor", "sigma")
            },
            seasonal=self.seasonal[:, idx],
            b=self.b[:, idx],
        )


@dataclass(frozen=True)
class ObservationTerms:
    """Per draw, series and day: availability factor ``f``, offset ``c`` and noise sd ``s``."""

    factor: Float[Array, "draws series days"]
    offset: Float[Array, "draws series days"]
    noise: Float[Array, "draws series days"]


def observation_terms(
    params: DrawParams,
    covariates: Float[Array, "n_inputs days series"],
    *,
    day0: int,
    availability: float | Float[Array, "days series"] | None = None,
) -> ObservationTerms:
    """The observation ``y = f (level + c) + N(0, s^2)`` of every draw, series and day.

    Parameters
    ----------
    params
        Static parameter draws.
    covariates
        Model inputs (availability first) over the days.
    day0
        Panel day of the first day (the weekly profile is panel-day indexed).
    availability
        Replaces the availability input (a scenario): a constant (``1.0``:
        always in stock) or a ``(days, series)`` path.
    """
    days = covariates.shape[1]
    avail = covariates[0].T  # (series, days)
    if availability is not None:
        avail = jnp.broadcast_to(
            jnp.asarray(availability, dtype=jnp.float32), (days, avail.shape[0])
        ).T
    index = (day0 + jnp.arange(days)) % SEASON_PERIOD
    seasonal = params.seasonal[:, :, index]  # (draws, series, days)
    regression = jnp.einsum("ctn,dnc->dnt", covariates[1:], params.b)
    factor = availability_factor(avail[None], params.b_avail[..., None], params.floor[..., None])
    return ObservationTerms(
        factor=factor,
        offset=seasonal + regression,
        noise=noise_sd(factor, params.sigma[..., None]),
    )


@dataclass(frozen=True)
class StatePath:
    """Gaussian states of every draw, series and day.

    Attributes
    ----------
    mean
        ``(level, slope)`` means ``(draws, series, days, 2)``.
    cov
        Covariances ``(draws, series, days, 2, 2)``.
    loglik
        Log marginal likelihood of the observations per draw and series.
    """

    mean: Float[Array, "draws series days 2"]
    cov: Float[Array, "draws series days 2 2"]
    loglik: Float[Array, "draws series"]

    def last(self) -> tuple[Array, Array]:
        """Mean and covariance of the last day."""
        return self.mean[:, :, -1], self.cov[:, :, -1]

    def day(self, t: int) -> tuple[Array, Array]:
        """Mean and covariance of day ``t`` of the window."""
        return self.mean[:, :, t], self.cov[:, :, t]


@functools.partial(jax.jit, static_argnames=("smooth", "backend"))
def _filter_draws(
    inputs: tuple[Array, ...],
    y: Float[Array, "days series"],
    *,
    smooth: bool,
    backend: KalmanBackend,
) -> tuple[Array, Array, Array]:
    """Filter or smooth every draw: a jitted ``lax.map`` over draws, dynestyx inside."""
    n_series, days = y.shape[1], y.shape[0]

    def one(draw: tuple[Array, ...]) -> tuple[Array, Array, Array]:
        (init_level, drift, phi, tau, factor, offset, noise, m0, p0) = draw

        def model() -> dsx.ConditionedResult:
            handler = kalman_smoother(backend) if smooth else kalman_filter(backend)
            with handler, dsx.plate("series", n_series):
                dynamics = local_linear_dynamics(
                    init_level,
                    drift,
                    phi,
                    tau,
                    factor,
                    offset,
                    noise,
                    initial_cov=p0,
                    initial_mean=m0,
                    backend=backend,
                )
                return dsx.sample(
                    "f", dynamics, obs_times=jnp.arange(days, dtype=jnp.float32), obs_values=y.T
                )

        result = handlers.seed(model, 0)()
        states = result.states
        if smooth:
            mean, cov = states.smoothed_means, states.smoothed_covariances
        else:
            mean, cov = states.filtered_means, states.filtered_covariances
        return mean, cov, jnp.asarray(result.marginal_loglik)

    return jax.lax.map(one, inputs)


def _run(
    params: DrawParams,
    terms: ObservationTerms,
    y: Float[Array, "days series"],
    *,
    smooth: bool,
    backend: KalmanBackend,
    initial_mean: Array | None,
    initial_cov: Array | None,
) -> StatePath:
    """Filter or smooth every draw from the given (or the fitted) initial state."""
    if initial_mean is None:
        initial_mean = jnp.stack([params.init_level, jnp.zeros_like(params.init_level)], axis=-1)
    if initial_cov is None:
        initial_cov = jax.vmap(lambda p, d, t: propagated_covariance(p, d, t, 1))(
            params.phi, params.drift_scale, params.tau
        )
    inputs = (
        params.init_level,
        params.drift_scale,
        params.phi,
        params.tau,
        terms.factor,
        terms.offset,
        terms.noise,
        initial_mean,
        initial_cov,
    )
    mean, cov, loglik = _filter_draws(inputs, y, smooth=smooth, backend=backend)
    return StatePath(mean=mean, cov=cov, loglik=jnp.broadcast_to(loglik, mean.shape[:2]))


def filter_states(
    params: DrawParams,
    covariates: Float[Array, "n_inputs days series"],
    y: Float[Array, "days series"],
    *,
    day0: int = 0,
    smooth: bool = False,
    backend: KalmanBackend = "cd_dynamax",
) -> StatePath:
    """Filtered (or smoothed) states of every draw, series and day of a window from panel day 0.

    Parameters
    ----------
    params
        Static parameter draws.
    covariates
        Model inputs over the window, availability first.
    y
        Scaled sales over the window.
    day0
        Panel day of the window's first day (``0``: the path starts from the
        fitted initial level the day before).
    smooth
        RTS smoothing (every day conditioned on the whole window) instead of
        filtering (each day conditioned on the days up to it).
    backend
        dynestyx filter backend.
    """
    if day0 != 0:
        msg = "filter_states starts at panel day 0; continue a filter with update_states."
        raise ValueError(msg)
    terms = observation_terms(params, covariates, day0=day0)
    return _run(
        params, terms, y, smooth=smooth, backend=backend, initial_mean=None, initial_cov=None
    )


def update_states(
    params: DrawParams,
    last_mean: Float[Array, "draws series 2"],
    last_cov: Float[Array, "draws series 2 2"],
    covariates: Float[Array, "n_inputs days series"],
    y: Float[Array, "days series"],
    *,
    day0: int,
    skip: Bool[ArrayLike, "days series"] | None = None,
    backend: KalmanBackend = "cd_dynamax",
) -> StatePath:
    """Continue a filter with new days only: predict from the last state, then filter.

    This is the daily production update: the history is summarized by the
    last filtered state, so a new day costs one Kalman step per draw.

    Parameters
    ----------
    params
        Static parameter draws (unchanged between refits).
    last_mean, last_cov
        Filtered state on the day before ``day0``.
    covariates, y
        Inputs and scaled sales of the new days.
    day0
        Panel day of the first new day.
    skip
        Days not to learn from (e.g. flagged by an alert): their observation
        gets an uninformative noise, so the state is only predicted through
        them.
    backend
        dynestyx filter backend.
    """
    mean0, cov0 = predict_state(last_mean, last_cov, params.phi, params.drift_scale, params.tau)
    terms = observation_terms(params, covariates, day0=day0)
    if skip is not None:
        ignored = jnp.asarray(skip, dtype=bool).T[None]  # (1, series, days)
        terms = replace(terms, noise=jnp.where(ignored, UNINFORMATIVE_NOISE, terms.noise))
    return _run(
        params, terms, y, smooth=False, backend=backend, initial_mean=mean0, initial_cov=cov0
    )


@dataclass(frozen=True)
class Predictive:
    """Gaussian one-step-ahead forecasts per draw (a mixture over draws).

    Attributes
    ----------
    mean, var
        Per draw, series and forecast day ``(draws, series, days)``.
    """

    mean: Float[Array, "draws series days"]
    var: Float[Array, "draws series days"]

    def sample(self, key: Key, per_draw: int = 5) -> Float[Array, "samples series days"]:
        """Samples of the mixture, ``per_draw`` per draw."""
        z = jax.random.normal(key, (per_draw, *self.mean.shape))
        samples = self.mean[None] + jnp.sqrt(self.var)[None] * z
        return samples.reshape(-1, *self.mean.shape[1:])

    def cdf(self, value: Float[Array, "series days"]) -> Float[Array, "series days"]:
        """``P(Y <= value)`` under the mixture over draws."""
        z = (value[None] - self.mean) / jnp.sqrt(self.var)
        return jax.scipy.stats.norm.cdf(z).mean(axis=0)

    def scaled(self, scale: Float[ArrayLike, " series"]) -> Predictive:
        """The same forecast in sale units."""
        s = jnp.asarray(scale, dtype=jnp.float32)[None, :, None]
        return Predictive(mean=self.mean * s, var=self.var * s**2)


def one_step_moments(
    params: DrawParams,
    path: StatePath,
    covariates: Float[Array, "n_inputs days series"],
    *,
    day0: int,
    target: str = "sales",
    availability: float | Float[Array, "days series"] | None = None,
) -> Predictive:
    """Forecast of each day of a window from the filtered state of the day before.

    Parameters
    ----------
    params
        Static parameter draws.
    path
        Filtered states over the same window (``path.mean[:, :, t]`` is the
        state after observing day ``t``).
    covariates
        Model inputs over the window.
    day0
        Panel day of the window's first day.
    target
        ``"sales"`` (with the availability input and observation noise) or
        ``"demand"`` (expected demand at full availability, no noise).
    availability
        Replaces the availability input (sales only).

    Returns
    -------
    Predictive
        Forecasts of days ``1 .. days - 1`` of the window.
    """
    mean_prev, cov_prev = path.mean[:, :, :-1], path.cov[:, :, :-1]
    rep = mean_prev.shape[2]

    def per_day(x: Array) -> Array:
        return jnp.repeat(x[..., None], rep, axis=-1)

    mean_pred, cov_pred = predict_state(
        mean_prev, cov_prev, per_day(params.phi), per_day(params.drift_scale), per_day(params.tau)
    )
    terms = observation_terms(params, covariates, day0=day0, availability=availability)
    level_mean, level_var = mean_pred[..., 0], cov_pred[..., 0, 0]
    offset = terms.offset[:, :, 1:]
    if target == "demand":
        return Predictive(mean=level_mean + offset, var=level_var)
    factor, noise = terms.factor[:, :, 1:], terms.noise[:, :, 1:]
    return Predictive(mean=factor * (level_mean + offset), var=factor**2 * level_var + noise**2)


def predict_observation(
    params: DrawParams,
    last_mean: Float[Array, "draws series 2"],
    last_cov: Float[Array, "draws series 2 2"],
    covariates: Float[Array, "n_inputs 1 series"],
    *,
    day0: int,
) -> Predictive:
    """Tomorrow's sales forecast from today's filtered state (one day, scaled axis)."""
    mean, cov = predict_state(last_mean, last_cov, params.phi, params.drift_scale, params.tau)
    terms = observation_terms(params, covariates, day0=day0)
    level_mean, level_var = mean[..., 0][..., None], cov[..., 0, 0][..., None]
    return Predictive(
        mean=terms.factor * (level_mean + terms.offset),
        var=terms.factor**2 * level_var + terms.noise**2,
    )


def simulate_horizon(
    key: Key,
    params: DrawParams,
    origin_mean: Float[Array, "draws series 2"],
    origin_cov: Float[Array, "draws series 2 2"],
    covariates: Float[Array, "n_inputs horizon series"],
    *,
    day0: int,
    target: str = "sales",
    availability: float | Float[Array, "horizon series"] | None = None,
) -> Float[Array, "draws horizon series"]:
    """Fixed-origin forecast paths, one per draw, from the filtered state at the origin.

    ``target="sales"`` simulates sales under the availability input (or the
    ``availability`` scenario); ``"demand"`` the expected demand at full
    availability (factor one, no observation noise).
    """
    terms = observation_terms(params, covariates, day0=day0, availability=availability)
    factor, noise = terms.factor, terms.noise
    if target == "demand":
        factor, noise = jnp.ones_like(factor), jnp.zeros_like(noise)
    packed = jnp.stack(
        [
            origin_cov[..., 0, 0],
            0.5 * (origin_cov[..., 0, 1] + origin_cov[..., 1, 0]),
            origin_cov[..., 1, 1],
        ],
        axis=-1,
    )
    keys = jax.random.split(key, params.n_draws)

    def one(inputs: tuple[Array, ...]) -> Array:
        k, m, p, f, c, s, drift, phi, tau = inputs
        k_state, k_sim = jax.random.split(k)
        state = sample_state(k_state, m, p)
        return simulate_forward(k_sim, state, f.T, c.T, s.T, drift, phi, tau)

    return jax.lax.map(
        one,
        (
            keys,
            origin_mean,
            packed,
            factor,
            terms.offset,
            noise,
            params.drift_scale,
            params.phi,
            params.tau,
        ),
    )
