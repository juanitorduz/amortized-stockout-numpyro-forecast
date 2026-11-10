"""The dynestyx Kalman filter on the panel's state space model, against a dense Gaussian oracle."""

from __future__ import annotations

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro import handlers
from scipy.stats import multivariate_normal

from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.model.kalman import (
    kalman_filter,
    local_linear_dynamics,
    sample_state,
    simulate_forward,
    terminal_state,
    transition,
)
from amortized_stockout.model.panel_model import make_hierarchical_panel_model
from amortized_stockout.model.series import SeriesParams, SeriesState, simulate_series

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


def dense_marginal(p: dict[str, jax.Array], s: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Brute force for series ``s``: the joint Gaussian of the path and the observations.

    Returns the log marginal likelihood and the mean and covariance of the
    last state given all observations (the filtered terminal state).
    """
    a, q = (
        np.asarray(m[s], dtype=np.float64)
        for m in transition(p["phi"], p["drift_scale"], p["tau_trend"])
    )
    f, c, sd = (np.asarray(p[k][s], dtype=np.float64) for k in ("factor", "offset", "noise_sd"))
    y = np.asarray(p["y"][s], dtype=np.float64)
    # Stack the states x_0..x_{T-1}: x_t = A^t x_init + sum_j A^(t-j) w_j with x_init = (l0, 0).
    x_init = np.array([float(p["init_level"][s]), 0.0])
    mean = np.concatenate([np.linalg.matrix_power(a, t + 1) @ x_init for t in range(T_OBS)])
    cov = np.zeros((2 * T_OBS, 2 * T_OBS))
    for t in range(T_OBS):
        for u in range(T_OBS):
            block = sum(
                np.linalg.matrix_power(a, t - j) @ q @ np.linalg.matrix_power(a, u - j).T
                for j in range(min(t, u) + 1)
            )
            cov[2 * t : 2 * t + 2, 2 * u : 2 * u + 2] = block
    h = np.zeros((T_OBS, 2 * T_OBS))
    h[np.arange(T_OBS), 2 * np.arange(T_OBS)] = f
    y_mean = h @ mean + f * c
    y_cov = h @ cov @ h.T + np.diag(sd**2)
    loglik = float(multivariate_normal.logpdf(y, y_mean, y_cov))
    gain = cov[-2:, :] @ h.T @ np.linalg.inv(y_cov)
    last_mean = mean[-2:] + gain @ (y - y_mean)
    last_cov = cov[-2:, -2:] - gain @ h @ cov[:, -2:]
    return loglik, last_mean, last_cov


def filtered(p: dict[str, jax.Array], backend: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the dynestyx filter the way the panel model does."""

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
                backend=backend,  # ty: ignore[invalid-argument-type]
            )
            return dsx.sample(
                "f", dynamics, obs_times=jnp.arange(T_OBS, dtype=jnp.float32), obs_values=p["y"]
            )

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    result = handlers.seed(model, 0)()
    mean, cov = terminal_state(result.states)
    return np.asarray(trace["f_marginal_loglik"]["value"]), np.asarray(mean), np.asarray(cov)


@pytest.mark.parametrize("backend", ["cd_dynamax", "cuthbert"])
def test_dynestyx_filter_matches_the_dense_gaussian(
    problem: dict[str, jax.Array], backend: str
) -> None:
    loglik, mean, cov = filtered(problem, backend)
    assert loglik.shape == (N_SERIES,)
    for s in range(N_SERIES):
        ref_ll, ref_mean, ref_cov = dense_marginal(problem, s)
        np.testing.assert_allclose(loglik[s], ref_ll, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(mean[s], ref_mean, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(
            cov[s], [ref_cov[0, 0], ref_cov[0, 1], ref_cov[1, 1]], rtol=1e-3, atol=1e-7
        )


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


def test_forward_simulation_matches_the_single_series_simulator(key: jax.Array) -> None:
    n, horizon = 4, 6
    phi = jnp.full((n,), 0.7)
    drift_scale, tau_trend = jnp.full((n,), 0.03), jnp.full((n,), 0.01)
    state = jnp.stack([jnp.linspace(0.8, 1.2, n), jnp.zeros(n)], axis=-1)
    factor, offset = jnp.ones((horizon, n)), jnp.zeros((horizon, n))
    noise_sd = jnp.full((horizon, n), 1e-6)  # read the level off the observation
    k_eta, k_drift, _ = jax.random.split(key, 3)
    y = simulate_forward(key, state, factor, offset, noise_sd, drift_scale, phi, tau_trend)
    eta = tau_trend * jax.random.normal(k_eta, (horizon, n))
    drift = drift_scale * jax.random.normal(k_drift, (horizon, n))

    def step(carry: tuple[jax.Array, jax.Array], inputs: tuple[jax.Array, jax.Array]) -> tuple:
        level, slope = carry
        slope = phi * slope + inputs[0]
        level = level + slope + inputs[1]
        return (level, slope), level

    _, level = jax.lax.scan(step, (state[:, 0], state[:, 1]), (eta, drift))
    np.testing.assert_allclose(np.asarray(y), np.asarray(level), atol=1e-4)
    # The same recursion as the single-series simulator's latent path.
    params = SeriesParams(
        log_scale=jnp.zeros(()),
        drift_scale=jnp.asarray(0.0),
        phi_trend=jnp.asarray(0.5),
        tau_trend=jnp.asarray(0.0),
        b_avail=jnp.asarray(1.0),
        floor=jnp.asarray(0.1),
        sigma=jnp.asarray(1e-6),
        noise_loading=jnp.asarray(0.0),
        seasonal=jnp.zeros(7),
        b=jnp.zeros(3),
        logit_stockout=jnp.zeros(()),
    )
    path = simulate_series(
        key,
        params,
        SeriesState(level=jnp.asarray(1.0), slope=jnp.asarray(0.2)),
        jnp.ones((3, 4)),
        0,
    )
    np.testing.assert_allclose(np.asarray(path.level), [1.1, 1.15, 1.175], atol=1e-5)
    assert sample_state(key, state, jnp.zeros((n, 3))).shape == (n, 2)


@pytest.mark.parametrize("path", ["kalman", "latent"])
def test_hierarchical_panel_model_paths(tiny_panel: Panel, key: jax.Array, path: str) -> None:
    n_cov = len(schema.PANEL_FEATURE_NAMES)
    model = make_hierarchical_panel_model(
        jnp.asarray(tiny_panel.store_index),
        tiny_panel.n_stores,
        tiny_panel.n_series,
        n_cov,
        path=path,  # ty: ignore[invalid-argument-type]
    )
    covariates = jnp.asarray(tiny_panel.inputs(schema.PANEL_FEATURE_NAMES))[:, : tiny_panel.t_train]
    y = jnp.asarray(
        tiny_panel.values(schema.COL_SALES)[: tiny_panel.t_train] / tiny_panel.scale(),
        dtype=jnp.float32,
    )
    trace = handlers.trace(handlers.seed(model, key)).get_trace(covariates, y)
    latent = {n for n, s in trace.items() if s["type"] == "sample" and not s.get("is_observed")}
    if path == "kalman":
        assert "f_marginal_log_likelihood" in trace
        assert trace["state_last_mean"]["value"].shape == (tiny_panel.n_series, 2)
        assert not any(name.startswith(("drift", "slope")) for name in latent)
    else:
        assert "obs" in trace
        assert any(name.startswith("drift") for name in latent)
    assert trace["drift_scale"]["value"].shape == (tiny_panel.n_series,)
