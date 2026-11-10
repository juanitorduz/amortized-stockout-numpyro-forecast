"""The damped local-linear trend as a dynestyx state space model, filtered exactly.

The panel model's latent path is linear-Gaussian once the availability factor
is known: the state ``x_t = (level_t, slope_t)`` follows

``slope_t = phi slope_{t-1} + eta_t``, ``level_t = level_{t-1} + slope_t + drift_t``,

i.e. ``x_t = A x_{t-1} + w_t`` with ``A = [[1, phi], [0, phi]]`` and
``Q = Cov(w_t) = [[q_d + q_e, q_e], [q_e, q_e]]`` (``q_d = drift_scale^2``,
``q_e = tau_trend^2``), and the observation is

``y_t = f_t (level_t + c_t) + eps_t``, ``eps_t ~ N(0, s_t^2)``

with a known availability factor ``f_t``, a known offset ``c_t`` (weekly
profile plus regression) and noise ``s_t``, all varying by day. The path
starts from ``(init_level, 0)`` the day before the first observation, so
``x_0 ~ N((init_level, 0), Q)``.

`local_linear_dynamics` writes this as a `dynestyx.DynamicalModel`
(`LinearGaussianStateEvolution` + `LinearGaussianObservation`, batched over
series by `dynestyx.plate`) and `kalman_filter` returns the `dynestyx.Filter`
handler that replaces the path by its exact marginal likelihood
``log p(y_{1:T} | theta)`` (a NumPyro factor) and the filtered state
distributions. A variational fit then only approximates the static
parameters.

Why it matters: a mean-field guide over the day-by-day innovations cannot
hold the strong negative correlations between consecutive innovations that
the data induce (only their running sums are identified), so it pays the KL
of narrowing every innovation and prefers to switch the random walk off
(Turner and Sahani, 2011). The filter removes the innovations from the ELBO
and the collapse with them; ``RESULTS.md`` (section 2) quantifies the difference.

The same machinery filters a cold series' context in the reference VI
(`amortized_stockout.model.reference_vi`), started from the state
distribution at the context's first day (`propagated_covariance`).

Two dynestyx backends are supported (`KalmanBackend`):

- ``"cd_dynamax"`` (default): dynamax's covariance-form filter. Its
  linear-Gaussian parameters accept a leading time axis (dynamax's
  time-varying ``ParamsLGSSM`` convention), which dynestyx passes through,
  so the daily ``H_t``, ``R_t`` and bias are plain arrays.
- ``"cuthbert"``: cuthbert's square-root filter, the documented dynestyx
  route for time-varying parameters (callables of ``t``, here `TimeIndexed`).
  It factorizes with a QR at every step: robust and parallel-in-time on
  accelerators, about 15x slower than ``"cd_dynamax"`` on a 2-core CPU.

Both give the same log-likelihood and filtered states (pinned by the tests
against a dense Gaussian marginal). The forecast rollout (`sample_state`,
`simulate_forward`) is a short forward simulation from the filtered
terminal state: dynestyx's own ``Simulator`` rollout needs callable
time-varying parameters, which only the slower backend accepts.
"""

from __future__ import annotations

from typing import Any, Literal

import dynestyx as dsx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from dynestyx.inference.filters import KFConfig
from dynestyx.inference.smoothers import KFSmootherConfig
from dynestyx.models import LinearGaussianObservation, LinearGaussianStateEvolution
from jaxtyping import Float

from amortized_stockout.typing import Array, Key, typechecked

KalmanBackend = Literal["cd_dynamax", "cuthbert"]
"""dynestyx Kalman-filter backends (see the module docstring)."""

INITIAL_JITTER: float = 1e-8
"""Added to the diagonal of the initial-state covariance before its Cholesky factor."""


class TimeIndexed(eqx.Module):
    """A time-varying parameter as a callable of the observation time ``t`` (day index).

    ``values`` holds ``(*plate, time, *event)``; dynestyx vmaps the plate axes
    of a module's array fields, so inside the filter each series sees its own
    ``(time, *event)`` slice.
    """

    values: Array
    event_ndim: int = eqx.field(static=True)

    def __call__(self, t: Array | float) -> Array:
        """The parameter at time ``t``."""
        index = jnp.asarray(t).astype(jnp.int32)
        return jnp.take(self.values, index, axis=self.values.ndim - self.event_ndim - 1)


@typechecked
def transition(
    phi: Float[Array, "*batch"],
    drift_scale: Float[Array, "*batch"],
    tau_trend: Float[Array, "*batch"],
) -> tuple[Float[Array, "*batch 2 2"], Float[Array, "*batch 2 2"]]:
    """Transition matrix ``A`` and process-noise covariance ``Q`` per series (any batch shape)."""
    ones, zeros = jnp.ones_like(phi), jnp.zeros_like(phi)
    a = jnp.stack([jnp.stack([ones, phi], -1), jnp.stack([zeros, phi], -1)], -2)
    q_d, q_e = drift_scale**2, tau_trend**2
    q = jnp.stack([jnp.stack([q_d + q_e, q_e], -1), jnp.stack([q_e, q_e], -1)], -2)
    return a, q


@typechecked
def propagated_covariance(
    phi: Float[Array, " n_series"],
    drift_scale: Float[Array, " n_series"],
    tau_trend: Float[Array, " n_series"],
    transitions: int,
) -> Float[Array, " n_series 2 2"]:
    """State covariance after ``transitions`` steps from a known state, with no observations.

    ``P_1 = Q`` and ``P_n = A P_{n-1} A^T + Q``. The mean of a state started at
    ``(level, 0)`` stays ``(level, 0)`` because ``A (level, 0) = (level, 0)``.
    """
    a, q = transition(phi, drift_scale, tau_trend)

    def step(cov: Array, _: None) -> tuple[Array, None]:
        return a @ cov @ jnp.swapaxes(a, -1, -2) + q, None

    cov, _ = jax.lax.scan(step, q, None, length=max(transitions - 1, 0))
    return cov


@typechecked
def local_linear_dynamics(
    init_level: Float[Array, " n_series"],
    drift_scale: Float[Array, " n_series"],
    phi: Float[Array, " n_series"],
    tau_trend: Float[Array, " n_series"],
    factor: Float[Array, " n_series t_obs"],
    offset: Float[Array, " n_series t_obs"],
    noise_sd: Float[Array, " n_series t_obs"],
    *,
    initial_cov: Float[Array, " n_series 2 2"] | None = None,
    initial_mean: Float[Array, " n_series 2"] | None = None,
    backend: KalmanBackend = "cd_dynamax",
) -> dsx.DynamicalModel:
    """The damped local-linear trend with a time-varying observation, series first.

    Parameters
    ----------
    init_level
        Level the day before the first observation (the panel's day 0), or
        the mean level at the first observation when ``initial_cov`` is given.
    drift_scale, phi, tau_trend
        Level innovation scale, slope damping and slope innovation scale.
    factor, offset, noise_sd
        Availability factor ``f_t``, offset ``c_t`` and noise sd ``s_t`` per
        series and day (the observation is ``f_t (level_t + c_t) + eps_t``).
    initial_cov
        Covariance of the state at the first observation; defaults to ``Q``
        (one transition from ``(init_level, 0)``). Use `propagated_covariance`
        for a first observation further from the known state.
    initial_mean
        Mean ``(level, slope)`` of the state at the first observation;
        defaults to ``(init_level, 0)``. With ``initial_cov`` it continues a
        filter from a predicted state (`predict_state`), e.g. a daily update.
    backend
        Encoding of the time-varying parameters: arrays with a time axis for
        ``"cd_dynamax"``, `TimeIndexed` callables for ``"cuthbert"``.

    Returns
    -------
    dynestyx.DynamicalModel
        Plate-batched over series. Build it, and call `dynestyx.sample`,
        inside ``dynestyx.plate("series", n_series)``: the plate tells dynestyx
        that the leading axis indexes series.
    """
    a, q = transition(phi, drift_scale, tau_trend)
    loc0 = (
        jnp.stack([init_level, jnp.zeros_like(init_level)], axis=-1)
        if initial_mean is None
        else initial_mean
    )
    cov0 = (q if initial_cov is None else initial_cov) + INITIAL_JITTER * jnp.eye(2)
    h = factor[..., None, None] * jnp.array([[1.0, 0.0]])  # (n, t, 1, 2)
    r = (noise_sd**2)[..., None, None]  # (n, t, 1, 1)
    bias = (factor * offset)[..., None]  # (n, t, 1)
    observation: Any
    if backend == "cuthbert":
        observation = LinearGaussianObservation(
            H=TimeIndexed(h, 2), R=TimeIndexed(r, 2), bias=TimeIndexed(bias, 1)
        )
    else:
        observation = LinearGaussianObservation(H=h, R=r, bias=bias)
    return dsx.DynamicalModel(
        initial_condition=dist.MultivariateNormal(loc0, covariance_matrix=cov0),
        state_evolution=LinearGaussianStateEvolution(A=a, cov=q),
        observation_model=observation,
    )


@typechecked
def predict_state(
    mean: Float[Array, "*batch 2"],
    cov: Float[Array, "*batch 2 2"],
    phi: Float[Array, "*batch"],
    drift_scale: Float[Array, "*batch"],
    tau_trend: Float[Array, "*batch"],
) -> tuple[Float[Array, "*batch 2"], Float[Array, "*batch 2 2"]]:
    """The state one day ahead with no new observation: ``(A m, A P A^T + Q)``."""
    a, q = transition(phi, drift_scale, tau_trend)
    return jnp.einsum("...ij,...j->...i", a, mean), a @ cov @ jnp.swapaxes(a, -1, -2) + q


def kalman_smoother(backend: KalmanBackend = "cd_dynamax") -> dsx.Smoother:
    """The dynestyx handler for the Rauch-Tung-Striebel smoother, ``p(x_t | y_{1:T})``.

    Used like `kalman_filter`; the result's states carry ``smoothed_means`` and
    ``smoothed_covariances`` (and the filtered ones) for every day.
    """
    associative = False if backend == "cuthbert" else None
    return dsx.Smoother(
        smoother_config=KFSmootherConfig(filter_source=backend, associative=associative)
    )


def kalman_filter(backend: KalmanBackend = "cd_dynamax") -> dsx.Filter:
    """The dynestyx handler that conditions `dynestyx.sample` by exact Kalman filtering.

    Use it around the plate and the `dynestyx.sample` call (dynestyx's
    nesting order puts ``Filter`` outside ``plate``); it adds the marginal
    log-likelihood of the observations as a NumPyro factor.
    """
    associative = False if backend == "cuthbert" else None  # sequential scan: faster on CPU
    return dsx.Filter(filter_config=KFConfig(filter_source=backend, associative=associative))


def terminal_state(states: Any) -> tuple[Array, Array]:
    """Filtered mean and covariance of the last observed state, from either backend.

    Parameters
    ----------
    states
        ``ConditionedResult.states`` of a filtered `dynestyx.sample`: dynamax's
        ``PosteriorGSSMFiltered`` (``filtered_means``, ``filtered_covariances``)
        or cuthbert's ``KalmanFilterState`` (``mean``, ``chol_cov``), with
        leading series axes.

    Returns
    -------
    tuple
        ``(mean, cov)`` with ``mean (..., 2)`` = ``(level, slope)`` and ``cov``
        packed as ``(..., 3)`` = ``(P_ll, P_ls, P_ss)``.
    """
    if hasattr(states, "filtered_means"):
        mean = states.filtered_means[..., -1, :]
        cov = states.filtered_covariances[..., -1, :, :]
    else:
        mean = states.mean[..., -1, :]
        chol = states.chol_cov[..., -1, :, :]
        cov = chol @ jnp.swapaxes(chol, -1, -2)
    packed = jnp.stack(
        [cov[..., 0, 0], 0.5 * (cov[..., 0, 1] + cov[..., 1, 0]), cov[..., 1, 1]], -1
    )
    return mean, packed


@typechecked
def sample_state(
    key: Key, state_mean: Float[Array, " n_series 2"], state_cov: Float[Array, " n_series 3"]
) -> Float[Array, " n_series 2"]:
    """Draw one state per series from ``N(state_mean, state_cov)`` (2x2 Cholesky)."""
    p_ll, p_ls, p_ss = state_cov[:, 0], state_cov[:, 1], state_cov[:, 2]
    l00 = jnp.sqrt(jnp.maximum(p_ll, 0.0))
    l10 = jnp.where(l00 > 0, p_ls / jnp.maximum(l00, 1e-12), 0.0)
    l11 = jnp.sqrt(jnp.maximum(p_ss - l10**2, 0.0))
    eps = jax.random.normal(key, state_mean.shape)
    level = state_mean[:, 0] + l00 * eps[:, 0]
    slope = state_mean[:, 1] + l10 * eps[:, 0] + l11 * eps[:, 1]
    return jnp.stack([level, slope], axis=-1)


@typechecked
def simulate_forward(
    key: Key,
    state: Float[Array, " n_series 2"],
    factor: Float[Array, " horizon n_series"],
    offset: Float[Array, " horizon n_series"],
    noise_sd: Float[Array, " horizon n_series"],
    drift_scale: Float[Array, " n_series"],
    phi: Float[Array, " n_series"],
    tau_trend: Float[Array, " n_series"],
) -> Float[Array, " horizon n_series"]:
    """Simulate observations over the horizon from a terminal state (one path per series).

    The same dynamics as `amortized_stockout.model.series.latent_paths`, with
    the Gaussian observation of the panel likelihood.
    """
    horizon = factor.shape[0]
    k_eta, k_drift, k_obs = jax.random.split(key, 3)
    eta = tau_trend * jax.random.normal(k_eta, (horizon, state.shape[0]))
    drift = drift_scale * jax.random.normal(k_drift, (horizon, state.shape[0]))
    eps = jax.random.normal(k_obs, (horizon, state.shape[0]))

    def step(
        carry: tuple[Array, Array], inputs: tuple[Array, ...]
    ) -> tuple[tuple[Array, Array], Array]:
        level, slope = carry
        eta_t, drift_t, f_t, c_t, sd_t, e_t = inputs
        slope = phi * slope + eta_t
        level = level + slope + drift_t
        y_t = f_t * (level + c_t) + sd_t * e_t
        return (level, slope), y_t

    _, y = jax.lax.scan(
        step, (state[:, 0], state[:, 1]), (eta, drift, factor, offset, noise_sd, eps)
    )
    return y
