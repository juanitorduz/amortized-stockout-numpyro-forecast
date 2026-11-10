"""The hierarchical panel model, its SVI fit and its forecasts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike
from numpyro import handlers

from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.model.panel_fit import (
    SVIConfig,
    draw_panel_posterior,
    fit_panel,
    forecast_panel,
    hyperposterior,
    seasonal_naive,
    series_posterior,
    terminal_states,
)
from amortized_stockout.model.panel_model import (
    HYPER_SITES,
    POPULATION_SITES,
    PRIORS,
    SCALAR_SITES,
    SERIES_SITES,
    SHARED_SITES,
    constrain,
    make_panel_model,
)
from amortized_stockout.model.series import SeriesState, day_of_week, simulate_series
from helpers import one_series

N_COV = len(schema.PANEL_FEATURE_NAMES)


def panel_inputs(panel: Panel) -> tuple[jax.Array, jax.Array]:
    """Full-window covariates and scaled training sales."""
    covariates = jnp.asarray(panel.inputs(schema.PANEL_FEATURE_NAMES), dtype=jnp.float32)
    y = jnp.asarray(
        panel.values(schema.COL_SALES)[: panel.t_train] / panel.scale(), dtype=jnp.float32
    )
    return covariates, y


def test_site_groups_partition_the_scalar_parameters() -> None:
    assert set(SCALAR_SITES) == set(POPULATION_SITES) | set(SHARED_SITES) | set(SERIES_SITES)
    assert set(PRIORS) == set(SCALAR_SITES)
    assert float(constrain("floor", jnp.asarray(0.0))) == pytest.approx(0.5)
    assert float(constrain("sigma", jnp.asarray(0.0))) == pytest.approx(1.0)
    assert float(constrain("init_level", jnp.asarray(0.3))) == pytest.approx(0.3)


@pytest.mark.parametrize("path", ["kalman", "latent"])
def test_panel_model_paths(tiny_panel: Panel, key: jax.Array, path: str) -> None:
    model = make_panel_model(
        jnp.asarray(tiny_panel.store_index),
        tiny_panel.n_stores,
        tiny_panel.n_series,
        N_COV,
        path=path,  # ty: ignore[invalid-argument-type]
    )
    covariates, y = panel_inputs(tiny_panel)
    trace = handlers.trace(handlers.seed(model, key)).get_trace(
        covariates[:, : tiny_panel.t_train], y
    )
    latent = {n for n, s in trace.items() if s["type"] == "sample" and not s.get("is_observed")}
    for name in SCALAR_SITES:
        assert trace[name]["value"].shape == (tiny_panel.n_series,), name
    for name in SHARED_SITES:
        assert np.unique(np.asarray(trace[name]["value"])).size == 1, name
    assert set(HYPER_SITES) <= set(trace)
    if path == "kalman":
        assert trace["f_marginal_loglik"]["value"].shape == (tiny_panel.n_series,)
        assert trace["state_last_mean"]["value"].shape == (tiny_panel.n_series, 2)
        assert trace["state_last_cov"]["value"].shape == (tiny_panel.n_series, 3)
        assert not any(name.startswith(("drift", "slope")) for name in latent)
    else:
        assert "obs" in trace
        assert any(name.startswith("drift") for name in latent)


def test_panel_profile_is_panel_day_indexed_and_the_simulator_weekday_indexed(
    key: jax.Array,
) -> None:
    """The panel reads ``seasonal[t % 7]``, the simulator ``seasonal[weekday]``."""
    n_series, duration, dow0 = 2, 14, 3
    profile = jnp.asarray(np.arange(7.0) - 3.0)
    model = make_panel_model(jnp.zeros(n_series, dtype=jnp.int32), 1, n_series, 1, path="latent")
    covariates = jnp.concatenate(
        [jnp.ones((1, duration, n_series)), jnp.zeros((1, duration, n_series))]
    )
    # Centring 1 makes each reparametrized site equal to its ``_decentered`` value.
    values: dict[str, ArrayLike] = {
        "centered_init_level": jnp.asarray(1.0),
        "centered_sigma": jnp.asarray(1.0),
        "centered_b": jnp.asarray(1.0),
        "u_init_level_decentered": jnp.full((n_series,), 10.0),
        "u_sigma_decentered": jnp.full((n_series,), -6.0),
        "b_decentered": jnp.zeros((1, n_series)),
        "seasonal": jnp.broadcast_to(profile, (n_series, 7)),
        "u_drift_scale": jnp.asarray(-12.0),
        "u_tau_trend": jnp.asarray(-12.0),
    }
    with handlers.seed(rng_seed=0), handlers.condition(data=values):
        trace = handlers.trace(model).get_trace(covariates, None)
    panel_mu = np.asarray(trace["obs"]["fn"].mean)[:, 0]
    np.testing.assert_allclose(panel_mu - 10.0, profile[np.arange(duration) % 7], atol=0.05)
    # The simulator agrees once the panel's profile is rotated to weekday order.
    rotated = np.roll(np.asarray(profile), dow0)
    params = one_series(drift_scale=1e-6, tau_trend=1e-6, sigma=1e-4, log_scale=0.0)
    params = params._replace(seasonal=jnp.asarray(rotated), b=jnp.zeros(1))
    cov = jnp.concatenate([jnp.ones((duration, 1)), jnp.zeros((duration, 1))], axis=1)
    sim = simulate_series(
        key, params, SeriesState(level=jnp.asarray(10.0), slope=jnp.asarray(0.0)), cov, dow0
    )
    np.testing.assert_allclose(np.asarray(sim.demand_raw) - 10.0, panel_mu - 10.0, atol=0.05)
    np.testing.assert_allclose(rotated[day_of_week(dow0, 7)], profile)


@pytest.mark.parametrize("path", ["kalman", "latent"])
def test_fit_draw_and_forecast(tiny_panel: Panel, key: jax.Array, path: str) -> None:
    cfg = SVIConfig(num_steps=40, num_draws=6, batch_size=3)
    model = make_panel_model(
        jnp.asarray(tiny_panel.store_index),
        tiny_panel.n_stores,
        tiny_panel.n_series,
        N_COV,
        path=path,  # ty: ignore[invalid-argument-type]
    )
    covariates, y = panel_inputs(tiny_panel)
    fit = fit_panel(key, model, covariates[:, : tiny_panel.t_train], y, cfg)
    assert fit.losses.shape == (40,)
    posterior = draw_panel_posterior(key, fit, cfg)
    series = series_posterior(posterior)
    assert series["floor"].shape == (6, tiny_panel.n_series)
    assert series["seasonal"].shape == (6, tiny_panel.n_series, 7)
    assert series["b"].shape == (6, N_COV, tiny_panel.n_series)
    assert set(hyperposterior(posterior)) == set(HYPER_SITES)
    level, slope = terminal_states(key, posterior)
    assert level.shape == slope.shape == (6, tiny_panel.n_series)
    forecast = forecast_panel(key, model, posterior, y, covariates, batch_size=cfg.batch_size)
    assert forecast.shape == (6, tiny_panel.horizon, tiny_panel.n_series)
    assert np.isfinite(forecast).all()


def test_terminal_states_of_the_sampled_path(key: jax.Array) -> None:
    rng = np.random.default_rng(0)
    posterior = {
        "init_level": rng.normal(size=(4, 3)),
        "drift": rng.normal(size=(4, 10, 3)),
        "slope": rng.normal(size=(4, 10, 3)),
    }
    level, slope = terminal_states(key, {k: jnp.asarray(v) for k, v in posterior.items()})
    expected = posterior["init_level"] + posterior["drift"].sum(1) + posterior["slope"].sum(1)
    np.testing.assert_allclose(level, expected, rtol=1e-5)
    np.testing.assert_allclose(slope, posterior["slope"][:, -1, :])


def test_seasonal_naive_point_forecast() -> None:
    history = np.tile(np.arange(7.0), 3)[:, None]
    np.testing.assert_allclose(seasonal_naive(history, 9)[:, 0], np.arange(9) % 7)
    with pytest.raises(ValueError, match="at least"):
        seasonal_naive(history[:3], 2)
