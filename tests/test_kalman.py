"""The state space model: dynestyx's filter, the simulator and the forward rollout agree.

A dense Gaussian oracle writes the damped local-linear trend and its
observations as one joint Gaussian; dynestyx's filter (both backends), the
mid-panel start (`propagated_covariance`) and the single-series simulator
are all checked against it.
"""

from __future__ import annotations

from typing import NamedTuple

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro import handlers
from scipy.stats import multivariate_normal

from amortized_stockout.model.kalman import (
    kalman_filter,
    local_linear_dynamics,
    propagated_covariance,
    sample_state,
    simulate_forward,
    terminal_state,
    transition,
)
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.model.series import (
    SeriesParams,
    SeriesState,
    latent_paths,
    simulate_series_batch,
)

N_SERIES, T_OBS = 3, 9


@pytest.fixture(scope="module")
def problem() -> dict[str, jax.Array]:
    """A small panel with day-varying factor, offset and noise."""
    rng = np.random.default_rng(4)
    arrays = {
        "y": rng.normal(1.0, 0.3, (N_SERIES, T_OBS)),
        "factor": rng.uniform(0.2, 1.0, (N_SERIES, T_OBS)),
        "offset": rng.normal(0.0, 0.1, (N_SERIES, T_OBS)),
        "noise_sd": rng.uniform(0.1, 0.4, (N_SERIES, T_OBS)),
        "init_level": rng.normal(1.0, 0.2, N_SERIES),
        "drift_scale": rng.uniform(0.02, 0.06, N_SERIES),
        "phi": rng.uniform(0.3, 0.9, N_SERIES),
        "tau_trend": rng.uniform(0.005, 0.02, N_SERIES),
    }
    return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in arrays.items()}


class Oracle(NamedTuple):
    """The dense Gaussian's answers for one series."""

    y_mean: np.ndarray
    y_cov: np.ndarray
    loglik: float
    last_mean: np.ndarray
    last_cov: np.ndarray


def dense_gaussian(p: dict[str, jax.Array], s: int, first_day: int = 0) -> Oracle:
    """Joint Gaussian of the path from panel day 0 and the observations of series ``s``.

    The path starts at ``(init_level, 0)`` the day before day 0; the
    observations are on days ``first_day .. first_day + T - 1``. Returns the
    observations' mean and covariance, the log marginal likelihood and the
    mean and covariance of the last state given all observations.
    """
    a, q = (
        np.asarray(m[s], dtype=np.float64)
        for m in transition(p["phi"], p["drift_scale"], p["tau_trend"])
    )
    f, c, sd = (np.asarray(p[k][s], dtype=np.float64) for k in ("factor", "offset", "noise_sd"))
    y = np.asarray(p["y"][s], dtype=np.float64)
    n_obs = len(y)
    days = first_day + n_obs
    x_init = np.array([float(p["init_level"][s]), 0.0])
    mean = np.concatenate([np.linalg.matrix_power(a, t + 1) @ x_init for t in range(days)])
    cov = np.zeros((2 * days, 2 * days))
    for t in range(days):
        for u in range(days):
            cov[2 * t : 2 * t + 2, 2 * u : 2 * u + 2] = sum(
                np.linalg.matrix_power(a, t - j) @ q @ np.linalg.matrix_power(a, u - j).T
                for j in range(min(t, u) + 1)
            )
    h = np.zeros((n_obs, 2 * days))
    h[np.arange(n_obs), 2 * (first_day + np.arange(n_obs))] = f
    y_mean = h @ mean + f * c
    y_cov = h @ cov @ h.T + np.diag(sd**2)
    gain = cov[-2:, :] @ h.T @ np.linalg.inv(y_cov)
    return Oracle(
        y_mean=y_mean,
        y_cov=y_cov,
        loglik=float(multivariate_normal.logpdf(y, y_mean, y_cov)),
        last_mean=mean[-2:] + gain @ (y - y_mean),
        last_cov=cov[-2:, -2:] - gain @ h @ cov[:, -2:],
    )


def filtered(
    p: dict[str, jax.Array], backend: str, initial_cov: jax.Array | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the dynestyx filter the way the panel model and the reference VI do."""

    def model() -> dsx.ConditionedResult:
        with kalman_filter(backend), dsx.plate("series", N_SERIES):  # ty: ignore[invalid-argument-type]
            dynamics = local_linear_dynamics(
                p["init_level"],
                p["drift_scale"],
                p["phi"],
                p["tau_trend"],
                p["factor"],
                p["offset"],
                p["noise_sd"],
                initial_cov=initial_cov,
                backend=backend,  # ty: ignore[invalid-argument-type]
            )
            return dsx.sample(
                "f", dynamics, obs_times=jnp.arange(T_OBS, dtype=jnp.float32), obs_values=p["y"]
            )

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    result = handlers.seed(model, 0)()
    mean, cov = terminal_state(result.states)
    return np.asarray(trace["f_marginal_loglik"]["value"]), np.asarray(mean), np.asarray(cov)


def assert_matches_oracle(
    p: dict[str, jax.Array],
    loglik: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    first_day: int,
) -> None:
    for s in range(N_SERIES):
        ref = dense_gaussian(p, s, first_day)
        np.testing.assert_allclose(loglik[s], ref.loglik, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(mean[s], ref.last_mean, rtol=1e-4, atol=1e-5)
        ref_cov = ref.last_cov
        np.testing.assert_allclose(
            cov[s], [ref_cov[0, 0], ref_cov[0, 1], ref_cov[1, 1]], rtol=1e-3, atol=1e-7
        )


@pytest.mark.parametrize("backend", ["cd_dynamax", "cuthbert"])
def test_dynestyx_filter_matches_the_dense_gaussian(
    problem: dict[str, jax.Array], backend: str
) -> None:
    loglik, mean, cov = filtered(problem, backend)
    assert loglik.shape == (N_SERIES,)
    assert_matches_oracle(problem, loglik, mean, cov, first_day=0)


@pytest.mark.parametrize("first_day", [1, 5, 20])
def test_propagated_covariance_starts_the_filter_mid_panel(
    problem: dict[str, jax.Array], first_day: int
) -> None:
    """Observing days ``first_day..`` only: the unobserved days are integrated out exactly."""
    initial_cov = propagated_covariance(
        problem["phi"], problem["drift_scale"], problem["tau_trend"], first_day + 1
    )
    loglik, mean, cov = filtered(problem, "cd_dynamax", initial_cov)
    assert_matches_oracle(problem, loglik, mean, cov, first_day=first_day)


def test_propagated_covariance_recursion(problem: dict[str, jax.Array]) -> None:
    a, q = transition(problem["phi"], problem["drift_scale"], problem["tau_trend"])
    p1 = propagated_covariance(problem["phi"], problem["drift_scale"], problem["tau_trend"], 1)
    p3 = propagated_covariance(problem["phi"], problem["drift_scale"], problem["tau_trend"], 3)
    np.testing.assert_allclose(np.asarray(p1), np.asarray(q), rtol=1e-6)
    expected = q
    for _ in range(2):
        expected = a @ expected @ jnp.swapaxes(a, -1, -2) + q
    np.testing.assert_allclose(np.asarray(p3), np.asarray(expected), rtol=1e-5)


def test_filter_gradient_is_finite_and_backends_agree(problem: dict[str, jax.Array]) -> None:
    def total(log_drift: jax.Array, backend: str) -> jax.Array:
        p = {**problem, "drift_scale": jnp.exp(log_drift) * jnp.ones(N_SERIES)}

        def model() -> None:
            with kalman_filter(backend), dsx.plate("series", N_SERIES):  # ty: ignore[invalid-argument-type]
                dsx.sample(
                    "f",
                    local_linear_dynamics(
                        p["init_level"],
                        p["drift_scale"],
                        p["phi"],
                        p["tau_trend"],
                        p["factor"],
                        p["offset"],
                        p["noise_sd"],
                        backend=backend,  # ty: ignore[invalid-argument-type]
                    ),
                    obs_times=jnp.arange(T_OBS, dtype=jnp.float32),
                    obs_values=p["y"],
                )

        trace = handlers.trace(handlers.seed(model, 0)).get_trace()
        return trace["f_marginal_loglik"]["value"].sum()

    grads = [jax.grad(total)(jnp.log(0.04), b) for b in ("cd_dynamax", "cuthbert")]
    assert all(np.isfinite(float(g)) for g in grads)
    np.testing.assert_allclose(float(grads[0]), float(grads[1]), rtol=1e-3)


def test_simulator_is_the_filtered_model(key: jax.Array) -> None:
    """`simulate_series` after a burn-in draws from the Gaussian the filter scores.

    With a high level the rectification never binds, so the simulated
    window's mean and covariance must match the dense oracle's.
    """
    n, k, first_day = 40_000, 5, 6
    rng = np.random.default_rng(7)
    availability = jnp.asarray(rng.uniform(0.3, 1.0, k), dtype=jnp.float32)
    features = jnp.asarray(rng.uniform(0.0, 1.0, (k, 2)), dtype=jnp.float32)
    seasonal = jnp.asarray(np.arange(7.0) - 3.0, dtype=jnp.float32) * 0.05
    b = jnp.asarray([0.3, -0.2], dtype=jnp.float32)
    one = SeriesParams(
        log_scale=jnp.asarray(0.0),
        drift_scale=jnp.asarray(0.08),
        phi_trend=jnp.asarray(0.7),
        tau_trend=jnp.asarray(0.03),
        b_avail=jnp.asarray(2.0),
        floor=jnp.asarray(0.1),
        sigma=jnp.asarray(0.15),
        seasonal=seasonal,
        b=b,
    )
    params = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n, *x.shape)), one)
    state0 = SeriesState(level=jnp.full((n,), 5.0), slope=jnp.zeros((n,)))
    covariates = jnp.concatenate([availability[:, None], features], axis=1)
    dow0 = 2
    path = simulate_series_batch(
        jax.random.split(key, n),
        params,
        state0,
        jnp.broadcast_to(covariates, (n, k, 3)),
        jnp.full((n,), dow0),
        burn_in=first_day,
    )
    y = np.asarray(path.y_scaled, dtype=np.float64)
    factor = availability_factor(availability, one.b_avail, one.floor)
    offset = seasonal[(dow0 + jnp.arange(k)) % 7] + features @ b
    p = {
        "y": jnp.zeros((1, k)),
        "factor": factor[None],
        "offset": offset[None],
        "noise_sd": noise_sd(factor, one.sigma)[None],
        "init_level": jnp.asarray([5.0]),
        "drift_scale": one.drift_scale[None],
        "phi": one.phi_trend[None],
        "tau_trend": one.tau_trend[None],
    }
    ref = dense_gaussian(p, 0, first_day)
    sd = np.sqrt(np.diag(ref.y_cov))
    assert (y > 0).all()
    np.testing.assert_allclose(y.mean(0), ref.y_mean, atol=4 * sd.max() / np.sqrt(n))
    np.testing.assert_allclose(np.cov(y.T), ref.y_cov, atol=0.03 * ref.y_cov.max())


def test_forward_rollout_and_simulator_share_the_recursion(key: jax.Array) -> None:
    """Without innovations both are deterministic and must give the same level path."""
    n, horizon = 4, 6
    phi = jnp.full((n,), 0.7)
    zero = jnp.zeros((n,))
    level0, slope0 = jnp.linspace(0.8, 1.2, n), jnp.linspace(-0.1, 0.1, n)
    y = simulate_forward(
        key,
        jnp.stack([level0, slope0], axis=-1),
        jnp.ones((horizon, n)),
        jnp.zeros((horizon, n)),
        jnp.zeros((horizon, n)),
        zero,
        phi,
        zero,
    )
    for i in range(n):
        params = SeriesParams(
            log_scale=jnp.asarray(0.0),
            drift_scale=jnp.asarray(0.0),
            phi_trend=phi[i],
            tau_trend=jnp.asarray(0.0),
            b_avail=jnp.asarray(1.0),
            floor=jnp.asarray(0.1),
            sigma=jnp.asarray(0.0),
            seasonal=jnp.zeros(7),
            b=jnp.zeros(0),
        )
        level, _ = latent_paths(key, params, SeriesState(level0[i], slope0[i]), horizon)
        np.testing.assert_allclose(np.asarray(y[:, i]), np.asarray(level), atol=1e-6)


def test_sample_state_draws_the_packed_covariance(key: jax.Array) -> None:
    n = 50_000
    mean = jnp.tile(jnp.asarray([[1.0, -0.2]]), (n, 1))
    cov = jnp.tile(jnp.asarray([[0.04, -0.006, 0.0025]]), (n, 1))
    draws = np.asarray(sample_state(key, mean, cov))
    np.testing.assert_allclose(draws.mean(0), [1.0, -0.2], atol=0.005)
    np.testing.assert_allclose(
        np.cov(draws.T), [[0.04, -0.006], [-0.006, 0.0025]], rtol=0.05, atol=2e-4
    )
    degenerate = sample_state(key, mean[:3], jnp.zeros((3, 3)))
    np.testing.assert_allclose(np.asarray(degenerate), np.asarray(mean[:3]))
