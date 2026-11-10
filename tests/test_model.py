"""Tests for the prior, the parameter map and the panel model."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from numpyro import handlers
from numpyro.infer import Predictive
from numpyro.infer.util import log_likelihood
from scipy import stats

from src.data import INPUTS
from src.model import (
    COORDINATES,
    Prior,
    availability_factor,
    base_prior,
    panel_model,
    simulate,
    unpack,
)


def _inputs(duration: int, num_series: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    inputs = np.zeros((len(INPUTS), duration, num_series), dtype=np.float32)
    inputs[0] = rng.uniform(0.3, 1.0, size=(duration, num_series))
    inputs[1] = rng.uniform(0.0, 0.3, size=(duration, num_series))
    inputs[2] = rng.integers(0, 2, size=(duration, num_series))
    inputs[4] = 1.0
    for day in range(duration):
        inputs[5 + day % 7, day] = 1.0
    return inputs


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def test_base_prior_is_exact_for_the_normal_and_lognormal_priors() -> None:
    prior = base_prior()
    scale = np.diag(prior.scale_tril)
    expected = {
        "level": (1.0, 0.5),
        "log_drift_scale": (-3.0, 1.0),
        "log_slope_scale": (-4.0, 1.0),
        "log_availability_curvature": (1.0, 0.5),
    }
    for name, (loc, sd) in expected.items():
        index = COORDINATES.index(name)
        assert (prior.loc[index], scale[index]) == pytest.approx((loc, sd), abs=1e-5)


@pytest.mark.parametrize(
    ("name", "reference"),
    [("logit_slope_damping", stats.beta(8.0, 2.0)), ("logit_floor", stats.beta(2.0, 18.0))],
)
def test_base_prior_keeps_the_median_of_the_beta_priors(
    name: str, reference: stats.distributions.rv_frozen
) -> None:
    index = COORDINATES.index(name)
    assert _sigmoid(base_prior().loc[index]) == pytest.approx(reference.median(), abs=1e-5)


def test_base_prior_with_a_scale_puts_the_log_scale_first() -> None:
    known, unknown = base_prior(), base_prior(log_scale=(1.7, 0.4))
    assert known.loc.shape == (len(COORDINATES),)
    assert unknown.loc.shape == (len(COORDINATES) + 1,)
    assert (unknown.loc[0], unknown.scale_tril[0, 0]) == pytest.approx((1.7, 0.4))
    np.testing.assert_allclose(unknown.loc[1:], known.loc)


def test_unpack_constrains_the_parameters() -> None:
    u = random.normal(random.PRNGKey(0), (50, len(COORDINATES))) * 3.0
    theta = unpack(u, scale=jnp.ones(50))
    for positive in (theta.drift_scale, theta.slope_scale, theta.sigma, theta.noise_loading):
        assert bool(jnp.all(positive > 0))
    for share in (theta.slope_damping, theta.floor):
        assert bool(jnp.all((share > 0) & (share < 1)))
    assert theta.weekly.shape == (50, 7)
    np.testing.assert_allclose(theta.weekly.sum(axis=-1), 0.0, atol=1e-5)
    np.testing.assert_allclose(theta.effects, u[:, -4:])


def test_unpack_reads_the_scale_from_the_first_coordinate_when_it_is_unknown() -> None:
    u = random.normal(random.PRNGKey(1), (5, len(COORDINATES)))
    log_scale = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0])
    with_scale = unpack(jnp.concatenate([log_scale[:, None], u], axis=-1))
    np.testing.assert_allclose(with_scale.scale, jnp.exp(log_scale), rtol=1e-6)
    np.testing.assert_allclose(with_scale.level, unpack(u, scale=jnp.ones(5)).level)


@pytest.mark.parametrize(("curvature", "floor"), [(0.5, 0.05), (3.0, 0.2), (12.0, 0.0)])
def test_availability_factor_goes_from_the_floor_to_one(curvature: float, floor: float) -> None:
    availability = jnp.linspace(0.0, 1.0, 21)
    factor = availability_factor(availability, jnp.full(21, curvature), jnp.full(21, floor))
    assert float(factor[0]) == pytest.approx(floor, abs=1e-6)
    assert float(factor[-1]) == pytest.approx(1.0, abs=1e-6)
    assert bool(jnp.all(jnp.diff(factor) > 0))


def test_a_known_scale_and_a_sampled_scale_give_the_same_likelihood() -> None:
    inputs = jnp.asarray(_inputs(duration=9, num_series=3))
    scale = jnp.array([2.0, 5.0, 11.0])
    known = partial(panel_model, prior=base_prior(), scale=scale)
    draw = Predictive(known, num_samples=1)(random.PRNGKey(2), inputs)
    data = draw["obs"][0]
    sites = {name: draw[name] for name in ("centered_drift", "u", "drift_decentered", "slope")}
    with_log_scale = jnp.concatenate([jnp.log(scale)[None, :, None], sites["u"]], axis=-1)
    sampled = partial(panel_model, prior=base_prior(log_scale=(1.0, 1.0)))

    expected = log_likelihood(known, sites, inputs, data)["obs"]
    result = log_likelihood(sampled, sites | {"u": with_log_scale}, inputs, data)["obs"]
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)


def test_a_call_on_the_forecast_window_continues_the_full_window() -> None:
    """The state at the end of the context is all the forecast window needs."""
    context_days, num_series = 8, 3
    inputs = jnp.asarray(_inputs(duration=13, num_series=num_series))
    model = partial(panel_model, prior=base_prior(log_scale=(1.5, 0.3)))
    full = handlers.trace(handlers.seed(model, random.PRNGKey(3))).get_trace(inputs)
    u, level, slope = (full[name]["value"] for name in ("u", "level", "slope"))
    end_state = jnp.stack([level[context_days - 1], slope[context_days - 1]], axis=-1)
    continued_u = jnp.concatenate([u[:, :1], end_state, u[:, 3:]], axis=-1)
    later_days = {
        "centered_drift": full["centered_drift"]["value"],
        "u": continued_u,
        "drift_decentered": full["drift_decentered"]["value"][context_days:],
        "slope": slope[context_days:],
        "obs": full["obs"]["value"][context_days:],
    }
    continued = handlers.trace(handlers.substitute(model, later_days)).get_trace(
        inputs[:, context_days:]
    )

    np.testing.assert_allclose(continued["level"]["value"], level[context_days:], rtol=1e-5)
    np.testing.assert_allclose(
        continued["obs"]["fn"].log_prob(later_days["obs"]),
        full["obs"]["fn"].log_prob(full["obs"]["value"])[context_days:],
        rtol=1e-4,
        atol=1e-4,
    )


def test_simulate_keeps_the_draw_and_series_axes_of_a_given_u() -> None:
    num_draws, num_series, horizon = 4, 2, 6
    prior = base_prior(log_scale=(0.0, 0.1))
    u = np.tile(prior.loc, (num_draws, num_series, 1))
    u[:, 1, 0] = np.log(1_000.0)
    u[:, :, 1] = np.array([1.0, 2.0, 3.0, 4.0])[:, None]
    draws = simulate(random.PRNGKey(4), _inputs(horizon, num_series), u=u)

    assert draws["obs"].shape == (num_draws, horizon, num_series)
    assert float(draws["obs"][:, :, 1].mean() / draws["obs"][:, :, 0].mean()) > 300
    by_draw = np.asarray(draws["level"][:, :, 0].mean(axis=1))
    assert np.all(np.diff(by_draw) > 0.5)


def test_simulate_takes_either_a_prior_or_u() -> None:
    prior = base_prior(log_scale=(0.0, 0.1))
    u = np.tile(prior.loc, (2, 2, 1))
    with pytest.raises(ValueError, match="either the prior"):
        simulate(random.PRNGKey(4), _inputs(3, 2), prior=prior, u=u)
    with pytest.raises(ValueError, match="either the prior"):
        simulate(random.PRNGKey(4), _inputs(3, 2))


def test_simulate_without_u_draws_it_from_the_prior() -> None:
    loc = np.zeros(len(COORDINATES) + 1, dtype=np.float32)
    loc[0], loc[1] = 2.0, 1.0
    prior = Prior(loc=loc, scale_tril=1e-3 * np.eye(loc.size, dtype=np.float32))
    draws = simulate(random.PRNGKey(5), _inputs(5, 3), prior=prior, num_draws=7)
    assert draws["u"].shape == (7, 3, loc.size)
    np.testing.assert_allclose(draws["u"][..., 0], 2.0, atol=0.01)
