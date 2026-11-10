"""Tests for the simulated windows, the network inputs and the amortized posterior."""

import bayesflow as bf
import numpy as np
import pytest
from jax import random

from src.amortizer import (
    TARGETS,
    build_workflow,
    demand_level,
    forecast_from_draws,
    network_inputs,
    sample_posterior,
    simulate_training_set,
    simulate_windows,
    train,
)
from src.data import INPUTS
from src.model import base_prior, simulate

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


@pytest.fixture(scope="module")
def simulated() -> dict[str, np.ndarray]:
    priors = {k: base_prior(log_scale=(2.0, 0.3)) for k in range(1, K_MAX + 1)}
    return simulate_training_set(random.PRNGKey(0), _inputs(20, 9), priors, num_per_k=64)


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


def test_simulated_targets_hold_the_state_of_the_last_context_day() -> None:
    k, inputs, prior = 4, _inputs(7, 5), base_prior(log_scale=(2.0, 0.3))
    key = random.PRNGKey(1)
    windows = simulate_windows(key, inputs, prior=prior, k=k)
    draw = simulate(key, inputs, prior=prior)

    np.testing.assert_allclose(windows.theta[:, 0], draw["u"][0, :, 0])
    np.testing.assert_allclose(windows.theta[:, 1], draw["level"][0, k - 1])
    np.testing.assert_allclose(windows.theta[:, 2], draw["slope"][0, k - 1])
    np.testing.assert_allclose(windows.theta[:, 3:], draw["u"][0, :, 3:])
    np.testing.assert_allclose(windows.sales, draw["obs"][0, :k])
    np.testing.assert_allclose(windows.future, draw["obs"][0, k:])


def test_a_simulated_series_continues_from_its_own_targets() -> None:
    """The targets are in the layout that `forecast_from_draws` reads."""
    k, inputs = 3, _inputs(8, 4)
    prior = base_prior(log_scale=(2.0, 0.3))
    quiet = prior._replace(scale_tril=prior.scale_tril * 1e-3)
    windows = simulate_windows(random.PRNGKey(2), inputs, prior=quiet, k=k)
    forecast = forecast_from_draws(
        random.PRNGKey(3), np.repeat(windows.theta[:, None], 200, axis=1), inputs[:, k:]
    )
    noise = np.abs(windows.future).mean() * 0.5
    assert np.abs(forecast.mean(axis=0) - windows.future).mean() < noise


def test_training_set_holds_every_context_length_in_one_layout(
    simulated: dict[str, np.ndarray],
) -> None:
    assert simulated["theta"].shape == (64 * K_MAX, len(TARGETS))
    assert simulated["context"].shape == (64 * K_MAX, K_MAX, 1 + len(INPUTS))
    assert sorted(np.unique(simulated["k"]).tolist()) == list(range(1, K_MAX + 1))
    assert np.array_equal(simulated["observed"].sum(axis=1), simulated["k"])
    assert not simulated["context"][~simulated["observed"]].any()
    assert len(set(simulated["k"][:64].tolist())) > 1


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
    history = train(workflow, simulated, held_out, epochs=2, batch_size=64)
    assert len(history["loss"]) == len(history["val_loss"]) == 2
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


def test_forecast_from_draws_keeps_the_series_and_draw_axes() -> None:
    num_series, num_draws, horizon = 3, 5, 4
    theta = np.tile(base_prior(log_scale=(0.0, 0.1)).loc, (num_series, num_draws, 1))
    theta[2, :, 0] = np.log(1_000.0)
    forecast = forecast_from_draws(random.PRNGKey(4), theta, _inputs(horizon, num_series))

    assert forecast.shape == (num_draws, horizon, num_series)
    assert forecast[:, :, 2].mean() / forecast[:, :, 0].mean() > 300


def test_demand_level_is_the_scale_times_level_plus_launch_effect() -> None:
    theta = np.zeros(len(TARGETS), dtype=np.float32)
    theta[TARGETS.index("log_scale")] = np.log(2.0)
    theta[TARGETS.index("level")] = 1.5
    theta[TARGETS.index("effect_post_launch")] = 0.5
    theta[TARGETS.index("effect_holiday_flag")] = 7.0
    assert demand_level(theta) == pytest.approx(4.0)
