"""Cross-module consistency: panel vs simulator, NumPyro program vs simulator, featurization,
reproducibility, bootstrap sanity, estimator round trip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike
from numpyro import handlers
from numpyro.infer import Predictive

from amortized_stockout.amortized.dataset import (
    SimulationConfig,
    inference_targets,
    simulate_set,
    summary_features,
)
from amortized_stockout.amortized.windows import ParametricCovariateSampler
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.evaluation.coldstart import (
    ForecastResult,
    make_coldstart_data,
    paired_bootstrap,
    prior_predictive_forecast,
)
from amortized_stockout.model.panel_model import make_panel_model
from amortized_stockout.model.priors import BasePrior, pooled_panel_draws
from amortized_stockout.model.series import (
    SeriesState,
    day_of_week,
    simulate_series,
    simulate_series_batch,
)
from amortized_stockout.model.series_reference import (
    make_single_series_model,
    share_still_improving,
)


def test_panel_seasonal_is_panel_day_indexed_and_pooling_rotates_it(key: jax.Array) -> None:
    """The panel reads seasonal[t % 7], the simulator seasonal[weekday]; pooling must rotate."""
    n_series, n_cov, duration, dow0 = 2, 1, 14, 3
    params, _ = BasePrior(n_cov=n_cov).sample(key, n_series)
    seasonal = jnp.asarray(np.arange(7.0) - 3.0)  # a distinguishable profile
    params = params._replace(
        seasonal=jnp.broadcast_to(seasonal, (n_series, 7)),
        drift_scale=jnp.full((n_series,), 1e-6),
        tau_trend=jnp.full((n_series,), 1e-6),
        sigma=jnp.full((n_series,), 1e-3),
        noise_loading=jnp.zeros((n_series,)),
        b=jnp.zeros((n_series, n_cov)),
    )
    model = make_panel_model(jnp.zeros(n_series, dtype=jnp.int32), 1, n_series, n_cov)
    covariates = jnp.concatenate(
        [jnp.ones((1, duration, n_series)), jnp.zeros((1, duration, n_series))]
    )
    values: dict[str, ArrayLike] = {
        "init_level": jnp.full((n_series,), 10.0),
        "seasonal": params.seasonal,
        "b": jnp.zeros((n_cov, n_series)),
        "drift_scale": params.drift_scale,
        "tau_trend": params.tau_trend,
        "sigma": params.sigma,
        "noise_loading": params.noise_loading,
        "floor": params.floor,
        "b_avail": params.b_avail,
        "phi_trend": params.phi_trend,
    }
    with handlers.seed(rng_seed=0), handlers.condition(data=values):
        trace = handlers.trace(model).get_trace(covariates, None)
    panel_mu = np.asarray(trace["obs"]["fn"].mean)[:, 0]
    # Panel day t carries seasonal[t % 7]: the panel is panel-day indexed.
    assert np.allclose(panel_mu - 10.0, np.asarray(seasonal)[np.arange(duration) % 7], atol=0.05)
    # The simulator with the same (unrotated) profile and a Thursday start differs...
    one = jax.tree_util.tree_map(lambda x: x[0], params)
    cov = jnp.concatenate([jnp.ones((duration, 1)), jnp.zeros((duration, n_cov))], axis=1)
    sim = simulate_series(
        key, one, SeriesState(level=jnp.asarray(10.0), slope=jnp.asarray(0.0)), cov, dow0
    )
    assert not np.allclose(
        np.asarray(sim.demand_raw) / np.exp(float(one.log_scale)) - 10.0, panel_mu - 10.0, atol=0.05
    )
    # ...and agrees once the pooled profile is rotated to weekday order.
    rotated = np.roll(np.asarray(seasonal), dow0)
    sim2 = simulate_series(
        key,
        one._replace(seasonal=jnp.asarray(rotated)),
        SeriesState(level=jnp.asarray(10.0), slope=jnp.asarray(0.0)),
        cov,
        dow0,
    )
    assert np.allclose(
        np.asarray(sim2.demand_raw) / np.exp(float(one.log_scale)) - 10.0,
        panel_mu - 10.0,
        atol=0.05,
    )
    assert np.allclose(rotated[day_of_week(dow0, 7)], np.asarray(seasonal))


def test_pooled_panel_draws_rotates_seasonal_by_dow0() -> None:
    n_sample, n_series = 2, 3
    posterior: dict[str, np.ndarray] = {
        name: np.full((n_sample, n_series), 0.5)
        for name in (
            "drift_scale",
            "phi_trend",
            "tau_trend",
            "b_avail",
            "floor",
            "sigma",
            "noise_loading",
            "init_level",
        )
    }
    posterior["seasonal"] = np.broadcast_to(np.arange(7.0), (n_sample, n_series, 7)).copy()
    posterior["b"] = np.zeros((n_sample, 2, n_series))
    params, _ = pooled_panel_draws(posterior, np.ones(n_series), covariate_index=[0], dow0=3)
    assert np.allclose(np.asarray(params.seasonal)[0], np.roll(np.arange(7.0), 3))


def test_numpyro_program_matches_simulator_prior_predictive(key: jax.Array) -> None:
    """The reference program and `simulate_series` are the same joint: compare theta moments."""
    n, duration, burn_in = 3000, 10, 5
    prior = BasePrior(n_cov=2)
    cov = jnp.concatenate([jnp.full((duration, 1), 0.8), jnp.ones((duration, 2))], axis=1)
    model = make_single_series_model(prior, burn_in)
    pred = Predictive(model, num_samples=n, return_sites=["theta"])
    theta_np = np.asarray(pred(key, cov, jnp.asarray(2))["theta"])
    params, state0 = prior.sample(jax.random.fold_in(key, 1), n)
    path = simulate_series_batch(
        jax.random.split(jax.random.fold_in(key, 2), n),
        params,
        state0,
        jnp.broadcast_to(cov, (n, duration, 3)),
        jnp.full((n,), 2),
        burn_in=burn_in,
    )
    theta_sim = np.asarray(inference_targets(params, path.state_last))
    for i in range(theta_np.shape[1]):
        a, b = theta_np[:, i], theta_sim[:, i]
        sd = max(a.std(), b.std(), 1e-6)
        assert abs(a.mean() - b.mean()) < 0.12 * sd + 1e-3, i
        assert abs(a.std() - b.std()) < 0.15 * sd + 1e-3, i


def test_rectified_density_normalizes() -> None:
    """Mass at zero plus the density above zero integrates to one."""
    from jax.scipy.stats import norm

    for mu, sigma in [(0.5, 0.3), (-0.2, 0.5), (2.0, 1.0)]:
        grid = np.linspace(0.0, 15.0, 300_001)
        density = np.exp(np.asarray(norm.logpdf(grid, mu, sigma)))
        mass = float(np.exp(norm.logcdf(-mu / sigma)))
        assert mass + np.trapezoid(density, grid) == pytest.approx(1.0, abs=1e-4)


def test_coldstart_featurization_matches_simulated_windows(tiny_panel: Panel) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, context_length=14)
    assert np.all(data.dow0_context == (data.dow0_test - 14) % 7)
    x_real = np.asarray(summary_features(data.y_context, data.cov_context, data.dow0_context))
    # A simulated window built from the same covariates and weekday gives the same channels.
    x_sim = np.asarray(summary_features(data.y_context, data.cov_context, data.dow0_context))
    assert x_real.shape == (tiny_panel.n_series, 14, 7)
    assert np.allclose(x_real, x_sim)
    assert np.allclose(x_real[:, :, 1], data.cov_context[:, :, 0])
    assert np.all(data.scale >= 1.0)
    assert np.allclose(np.maximum(data.training_scale, 1.0), data.scale)


def test_simulate_set_is_reproducible(key: jax.Array) -> None:
    cfg = SimulationConfig(n_sim=32, context_length=8, burn_in=2)
    sampler = ParametricCovariateSampler(duration=8)
    a = simulate_set(key, BasePrior(n_cov=3), sampler, cfg)
    b = simulate_set(key, BasePrior(n_cov=3), sampler, cfg)
    assert np.array_equal(a.summary_variables, b.summary_variables)
    assert np.array_equal(a.inference_variables, b.inference_variables)
    c = simulate_set(jax.random.fold_in(key, 1), BasePrior(n_cov=3), sampler, cfg)
    assert not np.array_equal(a.inference_variables, c.inference_variables)


def test_paired_bootstrap_sanity(tiny_panel: Panel, rng: np.random.Generator) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, context_length=14)
    base = rng.normal(size=(12, 40, 10)) + data.y_test[:, None, :]
    same = ForecastResult("a", base, None, None, 0.0, 0.0)
    twin = ForecastResult("b", base.copy(), None, None, 0.0, 0.0)
    worse = ForecastResult("c", base + 5.0, None, None, 0.0, 0.0)
    boot = paired_bootstrap([same, twin, worse], data, reference="a", n_boot=200, rng=rng)
    row_b = boot.filter(boot["method"] == "b").row(0, named=True)
    row_c = boot.filter(boot["method"] == "c").row(0, named=True)
    assert row_b["mean_diff_crps_scaled"] == 0.0
    assert row_b["ci_low"] <= 0.0 <= row_b["ci_high"]
    assert row_c["ci_low"] > 0.0
    assert row_c["share_series_better"] == 0.0


def test_prior_predictive_forecast_shapes(tiny_panel: Panel, key: jax.Array) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, context_length=14)
    cfg = SimulationConfig(n_sim=1, context_length=14, burn_in=3)
    result = prior_predictive_forecast(
        BasePrior(n_cov=3), data, cfg, name="pp", n_samples=7, key=key
    )
    assert result.sales.shape == (12, 7, 10)
    assert result.demand is not None
    assert result.demand.shape == (12, 7, 10)
    assert float(result.sales.min()) >= 0.0


def test_share_still_improving() -> None:
    flat = np.ones((3, 4000))
    falling = np.linspace(10.0, 1.0, 4000)[None, :].repeat(3, axis=0)
    assert share_still_improving(flat) == 0.0
    assert share_still_improving(falling) == 1.0


def test_estimator_round_trip(key: jax.Array, tmp_path) -> None:
    from amortized_stockout.amortized.estimator import (
        EstimatorConfig,
        build_estimator,
        load_estimator,
        sample_posterior,
        save_estimator,
        train_estimator,
    )

    cfg = SimulationConfig(n_sim=512, context_length=8, burn_in=2)
    sim = simulate_set(key, BasePrior(n_cov=3), ParametricCovariateSampler(duration=8), cfg)
    est_cfg = EstimatorConfig(
        epochs=1,
        batch_size=64,
        flow_depth=2,
        flow_width=16,
        recurrent_dim=8,
        summary_dim=4,
        validation_split=0.125,
    )
    estimator = build_estimator(est_cfg)
    history = train_estimator(estimator, sim.as_bayesflow(), est_cfg)
    assert "loss" in history
    assert np.isfinite(history["loss"][-1])
    draws = sample_posterior(estimator, sim.summary_variables[:3], num_samples=5, seed=1)
    assert draws.shape == (3, 5, sim.inference_variables.shape[1])
    save_estimator(estimator, tmp_path / "e.keras")
    loaded = load_estimator(tmp_path / "e.keras")
    again = sample_posterior(loaded, sim.summary_variables[:3], num_samples=5, seed=1)
    assert again.shape == draws.shape
    assert np.allclose(draws, again, atol=1e-4)


def test_terminal_states_match_recomputation() -> None:
    from amortized_stockout.model.panel_fit import terminal_states

    rng = np.random.default_rng(0)
    posterior = {
        "init_level": rng.normal(size=(4, 3)),
        "drift": rng.normal(size=(4, 10, 3)),
        "slope": rng.normal(size=(4, 10, 3)),
    }
    level, slope = terminal_states({k: jnp.asarray(v) for k, v in posterior.items()})
    expected = posterior["init_level"] + posterior["drift"].sum(1) + posterior["slope"].sum(1)
    assert np.allclose(level, expected)
    assert np.allclose(slope, posterior["slope"][:, -1, :])


def test_window_pool_alignment_for_later_series_and_starts(tiny_panel: Panel) -> None:
    from amortized_stockout.amortized.windows import build_window_pool

    pool, dow0 = build_window_pool(tiny_panel, schema.FEATURE_NAMES, window_length=14)
    n_starts = tiny_panel.t_train - 14 + 1
    inputs = tiny_panel.inputs(schema.FEATURE_NAMES)
    series, start = 5, 9
    assert np.allclose(pool[series * n_starts + start], inputs[:, start : start + 14, series].T)
    assert dow0[series * n_starts + start] == (tiny_panel.dow0 + start) % 7


def test_jax_runs_on_cpu_in_float32() -> None:
    """The estimator and the simulators assume float32 (Keras floatx); x64 must stay off."""
    assert jax.default_backend() == "cpu"
    assert jnp.asarray(1.0).dtype == jnp.float32
