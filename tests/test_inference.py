"""Tests for the SVI fit and the population prior."""

from functools import partial

import numpy as np
import pytest
from jax import random

from src.inference import fit_panel, pooled_parameters, population_draws, population_prior
from src.model import base_prior, panel_model, simulate_panel
from src.names import COORDINATES, DYNAMICS, INPUTS
from src.types import MultivariateNormalPrior

NUM_DRAWS, NUM_DAYS, NUM_SERIES = 40, 12, 30


@pytest.fixture
def posterior() -> dict[str, np.ndarray]:
    """A posterior whose level is ``100 + day`` and whose slope is ``200 + day``."""
    rng = np.random.default_rng(0)
    days = np.arange(NUM_DAYS, dtype=np.float32)[None, :, None]
    noise = rng.normal(0.0, 0.01, size=(NUM_DRAWS, NUM_DAYS, NUM_SERIES)).astype(np.float32)
    return {
        "u": rng.normal(size=(NUM_DRAWS, NUM_SERIES, len(COORDINATES))).astype(np.float32),
        "level": 100.0 + days + noise,
        "slope": 200.0 + days + noise,
    }


@pytest.fixture
def log_scale() -> np.ndarray:
    return np.linspace(1.0, 3.0, NUM_SERIES).astype(np.float32)


@pytest.mark.parametrize("k", [0, 1, 5, NUM_DAYS - 1])
def test_population_prior_reads_the_state_of_the_day_before_the_window(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray, k: int
) -> None:
    prior = population_prior(posterior, log_scale, k=k)
    day_before = NUM_DAYS - k - 1
    assert prior.loc[1] == pytest.approx(100.0 + day_before, abs=0.01)
    assert prior.loc[2] == pytest.approx(200.0 + day_before, abs=0.01)


def test_population_prior_of_the_full_window_reads_the_initial_state(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    prior = population_prior(posterior, log_scale, k=NUM_DAYS)
    np.testing.assert_allclose(
        prior.loc[1:3], posterior["u"][..., :2].mean(axis=(0, 1)), atol=1e-5
    )


def test_population_prior_keeps_the_scale_first_and_the_statics_in_order(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    prior = population_prior(posterior, log_scale, k=3)
    assert prior.loc.shape == (len(COORDINATES) + 1,)
    assert prior.loc[0] == pytest.approx(log_scale.mean(), abs=1e-5)
    np.testing.assert_allclose(prior.loc[3:], posterior["u"][..., 2:].mean(axis=(0, 1)), atol=1e-5)


def test_population_prior_carries_the_correlation_between_scale_and_level(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    tied = posterior | {"level": posterior["level"] + 5.0 * log_scale[None, None, :]}
    prior = population_prior(tied, log_scale, k=2)
    covariance = prior.scale_tril @ prior.scale_tril.T
    correlation = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    assert covariance[0, 0] == pytest.approx(log_scale.var(), rel=0.05)
    assert correlation > 0.99


def test_population_prior_with_base_dynamics_resets_only_the_dynamics(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    fitted = population_prior(posterior, log_scale, k=4)
    reset = population_prior(posterior, log_scale, k=4, dynamics="base")
    base = base_prior()
    dynamics = [1 + COORDINATES.index(name) for name in DYNAMICS]
    others = [i for i in range(fitted.loc.size) if i not in dynamics]
    covariance = reset.scale_tril @ reset.scale_tril.T
    fitted_covariance = fitted.scale_tril @ fitted.scale_tril.T

    np.testing.assert_allclose(reset.loc[dynamics], base.loc[[i - 1 for i in dynamics]])
    np.testing.assert_allclose(
        np.diag(covariance)[dynamics],
        np.diag(base.scale_tril)[[i - 1 for i in dynamics]] ** 2,
        rtol=1e-4,
    )
    np.testing.assert_allclose(covariance[np.ix_(dynamics, others)], 0.0, atol=1e-6)
    np.testing.assert_allclose(reset.loc[others], fitted.loc[others])
    np.testing.assert_allclose(
        covariance[np.ix_(others, others)], fitted_covariance[np.ix_(others, others)], atol=1e-4
    )


def test_population_draws_are_rows_of_the_pooled_vectors(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    pooled = pooled_parameters(posterior, log_scale, k=4)
    draws = population_draws(
        random.PRNGKey(0), posterior, log_scale, k=4, num_draws=50, num_series=3
    )
    assert draws.shape == (50, 3, len(COORDINATES) + 1)
    rows = {row.tobytes() for row in pooled}
    assert all(draw.tobytes() in rows for draw in draws.reshape(-1, draws.shape[-1]))
    assert len({draw.tobytes() for draw in draws.reshape(-1, draws.shape[-1])}) > 100


def test_population_draws_with_base_dynamics_draw_them_from_the_base_prior(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray
) -> None:
    key = random.PRNGKey(1)
    fitted = population_draws(key, posterior, log_scale, k=4, num_draws=4_000, num_series=2)
    reset = population_draws(
        key, posterior, log_scale, k=4, dynamics="base", num_draws=4_000, num_series=2
    )
    base = base_prior()
    base_index = [COORDINATES.index(name) for name in DYNAMICS]
    dynamics = [1 + i for i in base_index]
    others = [i for i in range(fitted.shape[-1]) if i not in dynamics]

    np.testing.assert_array_equal(reset[..., others], fitted[..., others])
    np.testing.assert_allclose(
        reset[..., dynamics].mean(axis=(0, 1)), base.loc[base_index], atol=0.05
    )
    np.testing.assert_allclose(
        reset[..., dynamics].std(axis=(0, 1)), np.diag(base.scale_tril)[base_index], rtol=0.05
    )


@pytest.mark.parametrize("k", [-1, NUM_DAYS + 1])
def test_population_prior_rejects_a_window_outside_the_fit(
    posterior: dict[str, np.ndarray], log_scale: np.ndarray, k: int
) -> None:
    with pytest.raises(ValueError, match="fitted days"):
        population_prior(posterior, log_scale, k=k)


def _weekday_inputs(duration: int, num_series: int) -> np.ndarray:
    inputs = np.zeros((len(INPUTS), duration, num_series), dtype=np.float32)
    inputs[0] = 1.0
    for day in range(duration):
        inputs[5 + day % 7, day] = 1.0
    return inputs


def _quiet_series_prior() -> MultivariateNormalPrior:
    """A prior of series whose levels differ and whose sales carry little noise."""
    prior = base_prior(log_scale=(2.0, 0.5))
    loc, scale = prior.loc.copy(), np.diag(prior.scale_tril) * 0.3
    loc[1 + COORDINATES.index("log_sigma")] = np.log(0.05)
    loc[1 + COORDINATES.index("log_noise_loading")] = np.log(0.01)
    scale[1 + COORDINATES.index("level")] = 0.4
    return MultivariateNormalPrior(loc=loc, scale_tril=np.diag(scale))


def test_fit_panel_recovers_the_level_of_each_simulated_series() -> None:
    duration, num_series = 28, 6
    inputs = _weekday_inputs(duration, num_series)
    draw = simulate_panel(random.PRNGKey(0), inputs, prior=_quiet_series_prior())
    sales = np.asarray(draw["obs"][0])
    scale = np.exp(np.asarray(draw["u"][0, :, 0]))

    model = partial(panel_model, prior=base_prior(), scale=scale)
    fit = fit_panel(random.PRNGKey(1), model, inputs, sales, num_steps=3_000, num_draws=100)

    true_level = np.asarray(draw["level"][0])
    error = np.abs(fit.posterior["level"].mean(axis=0) - true_level).mean()
    error_of_the_prior_mean = np.abs(1.0 - true_level).mean()
    assert fit.posterior["u"].shape == (100, num_series, len(COORDINATES))
    assert fit.losses[-100:].mean() < fit.losses[:100].mean()
    assert error < 0.25 * error_of_the_prior_mean


def test_fit_panel_raises_when_the_loss_is_not_finite() -> None:
    inputs = _weekday_inputs(8, 2)
    sales = np.ones((8, 2), dtype=np.float32)
    model = partial(panel_model, prior=base_prior(), scale=np.ones(2, dtype=np.float32))
    with pytest.raises(FloatingPointError, match="not finite"):
        fit_panel(
            random.PRNGKey(0),
            model,
            inputs,
            sales,
            num_steps=50,
            num_draws=2,
            peak_learning_rate=1e12,
        )
