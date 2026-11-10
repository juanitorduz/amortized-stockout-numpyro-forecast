"""Dataset building, windows, inference plumbing, metrics, baselines and the cold-start data."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from amortized_stockout.amortized.dataset import (
    STATE_NAMES,
    SimulatedSet,
    SimulationConfig,
    inference_targets,
    inference_variable_names,
    n_inference_variables,
    simulate_set,
    split_targets,
    summary_channel_names,
    summary_features,
)
from amortized_stockout.amortized.inference import draws_to_posterior, forecast_posterior
from amortized_stockout.amortized.windows import (
    CovariateWindowSampler,
    ParametricCovariateSampler,
    build_window_pool,
)
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.evaluation import baselines, metrics
from amortized_stockout.evaluation.coldstart import (
    ForecastResult,
    make_coldstart_data,
    paired_bootstrap,
    score_results,
)
from amortized_stockout.evaluation.sbc import add_derived
from amortized_stockout.model.priors import BasePrior
from amortized_stockout.model.series import SeriesState


def test_window_pool_from_panel(tiny_panel: Panel) -> None:
    pool, dow0 = build_window_pool(tiny_panel, schema.FEATURE_NAMES, window_length=14)
    n_starts = tiny_panel.t_train - 14 + 1
    assert pool.shape == (tiny_panel.n_series * n_starts, 14, 4)
    assert dow0.shape == (pool.shape[0],)
    # The first window of the first series is the first 14 training days.
    inputs = tiny_panel.inputs(schema.FEATURE_NAMES)
    assert np.allclose(pool[0], inputs[:, :14, 0].T)
    assert dow0[0] == tiny_panel.dow0
    with pytest.raises(ValueError, match="exceeds"):
        build_window_pool(tiny_panel, schema.FEATURE_NAMES, window_length=100)


def test_covariate_samplers(key: jax.Array, tiny_panel: Panel) -> None:
    sampler = CovariateWindowSampler.from_panel(tiny_panel, schema.FEATURE_NAMES, 14)
    windows = sampler.sample(key, 5)
    assert windows.windows.shape == (5, 14, 4)
    assert windows.dow0.shape == (5,)
    parametric = ParametricCovariateSampler(duration=10, n_features=3)
    windows = parametric.sample(key, 6)
    assert windows.windows.shape == (6, 10, 4)
    avail = np.asarray(windows.windows[:, :, 0])
    assert np.all((avail >= 0) & (avail <= 1))


def test_summary_features_layout() -> None:
    y = np.array([[0.0, 1.0, 3.0]])
    cov = np.ones((1, 3, 4))
    out = np.asarray(summary_features(y, cov, np.array([6])))
    assert out.shape == (1, 3, 7)
    assert np.allclose(out[0, :, 0], np.log1p(y[0]))
    assert np.allclose(out[0, :, 1:5], 1.0)
    # Weekday 6 then wraps to 0: sin(2*pi*6/7) then 0.
    assert out[0, 1, 5] == pytest.approx(0.0, abs=1e-6)
    assert out[0, 1, 6] == pytest.approx(1.0, abs=1e-6)
    assert summary_channel_names(("a", "b"))[-2:] == ["dow_sin", "dow_cos"]


def test_targets_split_round_trip(key: jax.Array) -> None:
    params, _state0 = BasePrior(n_cov=3).sample(key, 4)
    theta = inference_targets(params, SeriesState(level=jnp.arange(4.0), slope=jnp.ones(4)))
    assert theta.shape == (4, n_inference_variables(3))
    static, state = split_targets(theta)
    assert static.shape == (4, n_inference_variables(3) - 2)
    assert np.allclose(np.asarray(state.level), np.arange(4.0))
    assert inference_variable_names(3)[-2:] == list(STATE_NAMES)


def test_simulate_set_and_roundtrip(key: jax.Array, tmp_path) -> None:
    cfg = SimulationConfig(n_sim=16, context_length=10, burn_in=3)
    sampler = ParametricCovariateSampler(duration=10, n_features=3)
    sim = simulate_set(key, BasePrior(n_cov=3), sampler, cfg)
    assert sim.summary_variables.shape == (16, 10, 7)
    assert sim.inference_variables.shape == (16, n_inference_variables(3))
    assert sim.covariates.shape == (16, 10, 4)
    assert np.isfinite(sim.summary_variables).all()
    assert np.isfinite(sim.inference_variables).all()
    assert set(sim.as_bayesflow()) == {"summary_variables", "inference_variables"}
    sim.save(str(tmp_path / "s.npz"))
    loaded = SimulatedSet.load(str(tmp_path / "s.npz"))
    assert np.array_equal(loaded.y_raw, sim.y_raw)
    assert loaded.take(np.arange(4)).n == 4
    with pytest.raises(ValueError, match="windows of length"):
        simulate_set(key, BasePrior(n_cov=3), ParametricCovariateSampler(duration=5), cfg)


def test_endogenous_set_overwrites_availability(key: jax.Array) -> None:
    cfg = SimulationConfig(n_sim=64, context_length=10, burn_in=0, availability="endogenous")
    sim = simulate_set(key, BasePrior(n_cov=3), ParametricCovariateSampler(duration=10), cfg)
    assert np.allclose(sim.summary_variables[:, :, 1], sim.covariates[:, :, 0])
    assert (sim.covariates[:, :, 0] < 1.0).any()


def test_forecast_from_draws_is_sane(key: jax.Array) -> None:
    params, _state0 = BasePrior(n_cov=3).sample(key, 3)
    theta = np.asarray(
        inference_targets(params, SeriesState(level=jnp.ones(3), slope=jnp.zeros(3)))
    )
    draws = np.repeat(theta[:, None, :], 20, axis=1)
    posterior = draws_to_posterior(draws)
    cov = np.ones((3, 14, 4), dtype=np.float32)
    cov[:, :, 1:] = 0.0
    sales, _demand = forecast_posterior(key, posterior, cov, np.zeros(3, dtype=np.int64))
    assert sales.shape == (3, 20, 14)
    assert float(sales.min()) >= 0
    cov[:, :, 0] = 0.0
    censored, _ = forecast_posterior(key, posterior, cov, np.zeros(3, dtype=np.int64))
    pinned, _ = forecast_posterior(
        key, posterior, cov, np.zeros(3, dtype=np.int64), pin_availability=True
    )
    assert float(pinned.mean()) > float(censored.mean())
    assert np.allclose(np.asarray(pinned), np.asarray(sales))


def test_metrics_crps_and_coverage() -> None:
    truth = np.zeros((2, 3))
    samples = np.zeros((2, 50, 3))
    assert np.allclose(metrics.crps(samples, truth), 0.0)
    assert np.allclose(metrics.coverage(samples, truth), 1.0)
    # A point mass at distance d scores CRPS = d (the MAE limit).
    assert np.allclose(metrics.crps(samples + 2.0, truth), 2.0)
    assert np.allclose(metrics.coverage(samples + 2.0, truth), 0.0)
    assert np.allclose(metrics.absolute_error_of_median(samples + 2.0, truth), 2.0)
    assert metrics.summarize(samples, truth)["width"] == 0.0
    with pytest.raises(ValueError, match="alpha"):
        metrics.coverage(samples, truth, alpha=1.5)


def test_crps_prefers_the_calibrated_forecast(rng: np.random.Generator) -> None:
    truth = rng.normal(size=(50, 4))
    calibrated = rng.normal(size=(50, 400, 4))
    overconfident = 0.1 * rng.normal(size=(50, 400, 4))
    assert metrics.crps(calibrated, truth).mean() < metrics.crps(overconfident, truth).mean()


def test_seasonal_naive_baselines(rng: np.random.Generator) -> None:
    history = np.tile(np.arange(7.0), 2)[None, :] + 1.0  # (1, 14), exact weekly pattern
    samples = baselines.seasonal_naive_samples(history, 7, n_samples=5, rng=rng)
    assert samples.shape == (1, 5, 7)
    assert np.allclose(samples[0, 0], np.arange(7.0) + 1.0)  # zero residuals -> point forecast
    short = baselines.seasonal_naive_samples(history[:, :7], 9, n_samples=2, rng=rng)
    assert short.shape == (1, 2, 9)  # one week of context: cycles through it, mean deviations
    assert short.min() >= 0.0
    avail_ctx = np.ones((1, 14))
    avail_fut = np.full((1, 7), 0.5)
    adjusted = baselines.availability_adjusted_seasonal_naive_samples(
        history, avail_ctx, avail_fut, n_samples=3, rng=rng
    )
    assert np.allclose(adjusted[0, 0], 0.5 * (np.arange(7.0) + 1.0))
    flat = baselines.mean_level_samples(history, 3, n_samples=4, rng=rng)
    assert flat.shape == (1, 4, 3)


def test_coldstart_data_and_scoring(tiny_panel: Panel, rng: np.random.Generator) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, context_length=14)
    assert data.n_series == 12
    assert data.horizon == 10
    assert data.y_context.shape == (12, 14)
    assert data.cov_test.shape == (12, 10, 4)
    assert data.demand_test is not None
    sales = tiny_panel.values(schema.COL_SALES).T
    assert np.allclose(data.y_context, sales[:, 16:30])
    assert np.allclose(data.y_test, sales[:, 30:])
    assert np.all(data.dow0_context == (tiny_panel.dow0 + 16) % 7)
    with pytest.raises(ValueError, match="context_length"):
        make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, context_length=99)
    a = ForecastResult(
        "a", rng.normal(size=(12, 30, 10)) + 3, rng.normal(size=(12, 30, 10)) + 3, None, 1.0, 0.5
    )
    b = ForecastResult("b", rng.normal(size=(12, 30, 10)) + 3, None, None, 0.1, 0.1)
    scores = score_results([a, b], data)
    assert set(scores["method"]) == {"a", "b"}
    assert scores.filter(pl_eq(scores, "stratum", "all")).height == 2
    assert np.isnan(scores.filter(pl_eq(scores, "method", "b"))["demand_crps_scaled"][0])
    boot = paired_bootstrap([a, b], data, reference="a", n_boot=50, rng=rng)
    assert boot.height == 1
    assert boot["method"][0] == "b"
    assert boot["ci_low"][0] <= boot["mean_diff_crps_scaled"][0] <= boot["ci_high"][0]
    demand_boot = paired_bootstrap([a, b], data, reference="a", n_boot=50, rng=rng, on_demand=True)
    assert demand_boot.height == 0  # b has no demand forecasts


def pl_eq(frame, column: str, value: str):
    import polars as pl

    return pl.col(column) == value


def test_add_derived_quantity() -> None:
    names = ["log_scale", "x", "level_last"]
    draws = np.array([[[1.0, 0.0, np.e]]])
    targets = np.array([[0.0, 0.0, 1.0]])
    d, t, n = add_derived(draws, targets, names)
    assert n[-1] == "log_demand_last"
    assert d[0, 0, -1] == pytest.approx(2.0)
    assert t[0, -1] == pytest.approx(0.0)
