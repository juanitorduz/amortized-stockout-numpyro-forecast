"""Tests for the simulated windows, the network inputs and the amortized posterior."""

import bayesflow as bf
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from src.amortizer import (
    build_workflow,
    demand_level,
    draw_warm_inputs,
    forecast_from_draws,
    lay_out_windows,
    network_inputs,
    sample_posterior,
    simulate_training_set,
    simulate_windows,
    summary_distances,
    train_workflow,
)
from src.model import base_prior
from src.names import INPUTS, TARGETS
from src.types import MultivariateNormalPrior

K_MAX = 6


def _inputs(duration: int, num_series: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    inputs = np.zeros((len(INPUTS), duration, num_series), dtype=np.float32)
    inputs[0] = rng.uniform(0.3, 1.0, size=(duration, num_series))
    inputs[1] = rng.uniform(0.0, 0.3, size=(duration, num_series))
    inputs[4] = 1.0
    for day in range(duration):
        inputs[5 + day % 7, day] = 1.0
    return inputs


def _steady_prior(daily_rise: float) -> MultivariateNormalPrior:
    """A prior of series whose level starts at one and rises by a fixed amount a day.

    The sales carry almost no noise besides the constant part of the noise scale.
    """
    loc = base_prior(log_scale=(2.0, 0.3)).loc.copy()
    steady = {
        "level": 1.0,
        "slope": daily_rise,
        "log_drift_scale": -8.0,
        "logit_slope_damping": 12.0,
        "log_slope_scale": -8.0,
        "log_sigma": -6.0,
        "log_noise_loading": -8.0,
    }
    for name, value in steady.items():
        loc[TARGETS.index(name)] = value
    return MultivariateNormalPrior(loc=loc, scale_tril=1e-3 * np.eye(loc.size, dtype=np.float32))


@pytest.fixture(scope="module")
def simulated() -> dict[str, np.ndarray]:
    priors = {k: base_prior(log_scale=(0.5 * k, 0.05)) for k in range(1, K_MAX + 1)}
    return simulate_training_set(random.PRNGKey(0), _inputs(20, 9), priors, num_per_k=64)


def test_lay_out_puts_the_sales_first_and_the_days_in_the_last_rows() -> None:
    asinh_sales = jnp.array([[1.0, 10.0], [2.0, 20.0]])
    inputs = jnp.array([[[3.0, 30.0], [4.0, 40.0]], [[5.0, 50.0], [6.0, 60.0]]])
    context, observed = lay_out_windows(asinh_sales, inputs, k_max=3)

    first_series = [[0.0, 0.0, 0.0], [1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    second_series = [[0.0, 0.0, 0.0], [10.0, 30.0, 50.0], [20.0, 40.0, 60.0]]
    assert context.tolist() == [first_series, second_series]
    assert observed.tolist() == [[False, True, True]] * 2


def test_draw_inputs_returns_whole_warm_series_drawn_with_replacement() -> None:
    """The first input of the first day holds the position of the warm series."""
    warm = jnp.arange(24.0).reshape(2, 3, 4)
    rng_key = random.PRNGKey(0)
    key_simulate, drawn = draw_warm_inputs(rng_key, warm, num_series=50)
    series = drawn[0, 0].astype(int)

    assert set(series.tolist()) == {0, 1, 2, 3}
    np.testing.assert_array_equal(drawn, warm[:, :, series])
    assert not np.array_equal(key_simulate, rng_key)


def test_network_inputs_pad_at_the_start_and_mask_the_padding() -> None:
    sales = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
    inputs = _inputs(3, 2)
    context, observed = network_inputs(sales, inputs, k_max=5)

    assert context.shape == (2, 5, 1 + len(INPUTS))
    assert observed.tolist() == [[False, False, True, True, True]] * 2
    assert not context[:, :2].any()
    np.testing.assert_allclose(context[1, 2:, 0], np.arcsinh([10.0, 20.0, 30.0]), rtol=1e-6)
    np.testing.assert_allclose(context[0, 2:, 1:], inputs[:, :, 0].T)


@pytest.mark.parametrize("k", [0, 6])
def test_network_inputs_reject_an_empty_or_too_long_window(k: int) -> None:
    sales = np.zeros((k, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="between 1 and 5 days"):
        network_inputs(sales, _inputs(k, 2), k_max=5)


@pytest.mark.parametrize("k", [1, 4])
def test_simulated_targets_hold_the_state_of_the_last_context_day(k: int) -> None:
    """A level that rises by 0.3 a day from one is at ``1 + 0.3 k`` on the last context day."""
    duration, inputs = 7, _inputs(7, 5)
    inputs[0] = 1.0
    windows = simulate_windows(random.PRNGKey(1), inputs, prior=_steady_prior(0.3), k=k)
    scale = np.exp(windows.theta[:, TARGETS.index("log_scale")])
    scaled_sales = np.concatenate([windows.sales, windows.future]) / scale
    level_of_each_day = 1.0 + 0.3 * np.arange(1, duration + 1)

    np.testing.assert_allclose(windows.theta[:, TARGETS.index("level")], 1.0 + 0.3 * k, atol=0.01)
    np.testing.assert_allclose(windows.theta[:, TARGETS.index("slope")], 0.3, atol=0.01)
    np.testing.assert_allclose(scale, np.exp(2.0), rtol=0.01)
    assert windows.sales.shape == (k, 5)
    np.testing.assert_allclose(scaled_sales, np.tile(level_of_each_day, (5, 1)).T, atol=0.1)


def test_a_simulated_series_continues_from_its_own_targets() -> None:
    """A forecast from the targets is one day of rise away from one that starts a day off."""
    k, inputs = 3, _inputs(8, 4)
    windows = simulate_windows(random.PRNGKey(2), inputs, prior=_steady_prior(0.3), k=k)
    forecast = forecast_from_draws(
        random.PRNGKey(3), np.repeat(windows.theta[:, None], 100, axis=1), inputs[:, k:]
    )
    scale = np.exp(windows.theta[:, TARGETS.index("log_scale")])
    np.testing.assert_allclose(forecast.mean(axis=0) / scale, windows.future / scale, atol=0.1)


def test_training_set_draws_each_context_length_from_its_own_prior(
    simulated: dict[str, np.ndarray],
) -> None:
    log_scale = simulated["theta"][:, TARGETS.index("log_scale")]
    np.testing.assert_allclose(log_scale, 0.5 * simulated["k"], atol=0.25)


def test_training_set_uses_the_inputs_of_the_last_k_days_of_a_warm_series(
    simulated: dict[str, np.ndarray],
) -> None:
    warm = _inputs(20, 9)
    row = int(np.flatnonzero(simulated["k"] == 4)[0])
    window = simulated["context"][row, K_MAX - 4 :, 1:]
    last_days = warm[:, -4:, :].transpose(2, 1, 0)
    assert any(np.allclose(window, candidate) for candidate in last_days)


@pytest.fixture(scope="module")
def estimator(simulated: dict[str, np.ndarray]) -> bf.BasicEstimator:
    workflow = build_workflow(seed=0, summary_dim=8, hidden_dim=16, flow_depth=2)
    held_out = {name: values[:64] for name, values in simulated.items()}
    train_workflow(workflow, simulated, held_out, epochs=2, batch_size=64)
    return workflow.estimator


def test_padded_rows_do_not_change_the_posterior_draws(
    estimator: bf.BasicEstimator, simulated: dict[str, np.ndarray]
) -> None:
    short = simulated["k"] < K_MAX
    context, observed = simulated["context"][short][:16], simulated["observed"][short][:16]
    scribbled = context.copy()
    scribbled[~observed] = 99.0

    reference = sample_posterior(estimator, context, observed, num_draws=5, seed=1)
    masked = sample_posterior(estimator, scribbled, observed, num_draws=5, seed=1)
    unmasked = sample_posterior(estimator, scribbled, np.ones_like(observed), num_draws=5, seed=1)

    assert reference.shape == (16, 5, len(TARGETS))
    np.testing.assert_array_equal(masked, reference)
    assert np.abs(unmasked - reference).max() > 1e-3


def test_summary_distances_are_mahalanobis_distances_to_the_reference_set(
    estimator: bf.BasicEstimator, simulated: dict[str, np.ndarray]
) -> None:
    """The squared distances of a set to itself sum to its size minus one, per summary dimension.

    Windows whose sales are a hundred times larger are mostly farther than every window of the set.
    """
    full = simulated["k"] == K_MAX
    reference = {name: simulated[name][full] for name in ("context", "observed")}
    own = summary_distances(estimator, reference, reference)
    assert own.shape == (full.sum(),)
    assert np.sum(own**2) == pytest.approx((full.sum() - 1) * 8, rel=1e-3)

    shifted = reference | {"context": reference["context"].copy()}
    shifted["context"][..., 0] += np.arcsinh(100.0)
    assert np.median(summary_distances(estimator, shifted, reference)) > own.max()


def test_forecast_from_draws_keeps_the_series_and_draw_axes() -> None:
    """Each draw has its own level and each series its own scale; sales are their product."""
    num_series, num_draws, horizon = 3, 5, 4
    scale, level = np.array([1.0, 10.0, 100.0]), np.arange(1.0, num_draws + 1)
    theta = np.tile(_steady_prior(0.0).loc, (num_series, num_draws, 1))
    theta[:, :, TARGETS.index("log_scale")] = np.log(scale)[:, None]
    theta[:, :, TARGETS.index("level")] = level[None, :]
    inputs = _inputs(horizon, num_series)
    inputs[:5] = 0.0
    inputs[0] = 1.0
    forecast = forecast_from_draws(random.PRNGKey(4), theta, inputs)

    assert forecast.shape == (num_draws, horizon, num_series)
    np.testing.assert_allclose(forecast.mean(axis=1), np.outer(level, scale), rtol=0.05)


def test_demand_level_is_the_scale_times_level_plus_launch_effect() -> None:
    theta = np.zeros(len(TARGETS), dtype=np.float32)
    theta[TARGETS.index("log_scale")] = np.log(2.0)
    theta[TARGETS.index("level")] = 1.5
    theta[TARGETS.index("effect_post_launch")] = 0.5
    theta[TARGETS.index("effect_holiday_flag")] = 7.0
    assert demand_level(theta) == pytest.approx(4.0)
