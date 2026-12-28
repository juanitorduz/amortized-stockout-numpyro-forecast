"""Tests for the prior, the parameter map and the panel model."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from numpyro import handlers
from numpyro_forecast import Horizon
from scipy import special, stats

from src.model import (
    availability_factor,
    base_prior,
    linear_effect,
    local_level,
    move_state_to_window_end,
    noise_scale,
    panel_model,
    simulate_panel,
    slope_transition,
    unpack_series_parameters,
)
from src.names import COORDINATES, FEATURES, INPUTS
from src.types import MultivariateNormalPrior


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


def _logit_beta(a: float, b: float) -> tuple[float, float]:
    """Median and half the width of the central 90% interval of a Beta, as a Normal on logits."""
    low, median, high = special.logit(stats.beta.ppf([0.05, 0.5, 0.95], a, b))
    return float(median), float((high - low) / (2 * stats.norm.ppf(0.95)))


def _log_half_normal(scale: float) -> tuple[float, float]:
    """Median and 95% quantile of a HalfNormal, as a Normal on logarithms."""
    median, upper = scale * stats.norm.ppf([0.75, 0.975])
    return float(np.log(median)), float(np.log(upper / median) / stats.norm.ppf(0.95))


BASE_MARGINALS = {
    "level": (1.0, 0.5),
    "slope": (0.0, 0.05),
    "log_drift_scale": (-3.0, 1.0),
    "logit_slope_damping": _logit_beta(8.0, 2.0),
    "log_slope_scale": (-4.0, 1.0),
    "log_availability_curvature": (1.0, 0.5),
    "logit_floor": _logit_beta(2.0, 18.0),
    "log_sigma": _log_half_normal(0.5),
    "log_noise_loading": _log_half_normal(0.2),
    **{f"weekly_{d}": (0.0, 0.2) for d in range(6)},
    **{f"effect_{name}": (0.0, 0.5) for name in FEATURES},
}


def test_base_prior_gives_each_coordinate_the_marginal_of_the_example() -> None:
    prior = base_prior()
    loc, scale = np.array([BASE_MARGINALS[name] for name in COORDINATES]).T
    np.testing.assert_allclose(prior.loc, loc, atol=1e-5)
    np.testing.assert_allclose(prior.scale_tril, np.diag(scale), atol=1e-5)


def test_base_prior_with_a_scale_puts_the_log_scale_first() -> None:
    known, unknown = base_prior(), base_prior(log_scale=(1.7, 0.4))
    assert known.loc.shape == (len(COORDINATES),)
    assert unknown.loc.shape == (len(COORDINATES) + 1,)
    assert (unknown.loc[0], unknown.scale_tril[0, 0]) == pytest.approx((1.7, 0.4))
    np.testing.assert_allclose(unknown.loc[1:], known.loc)
    np.testing.assert_array_equal(unknown.scale_tril[1:, 1:], known.scale_tril)
    np.testing.assert_array_equal(unknown.scale_tril, np.diag(np.diag(unknown.scale_tril)))


@pytest.mark.parametrize("scale_is_known", [True, False])
def test_unpack_maps_each_coordinate_to_its_own_parameter(scale_is_known: bool) -> None:
    rng = np.random.default_rng(0)
    values = {name: rng.uniform(-2.0, 2.0, size=3).astype(np.float32) for name in COORDINATES}
    u = np.stack([values[name] for name in COORDINATES], axis=-1)
    scale = np.array([2.0, 5.0, 11.0], dtype=np.float32)
    if scale_is_known:
        theta = unpack_series_parameters(jnp.asarray(u), scale=scale)
    else:
        theta = unpack_series_parameters(jnp.asarray(np.column_stack([np.log(scale), u])))

    expected = {
        "scale": scale,
        "level": values["level"],
        "slope": values["slope"],
        "drift_scale": np.exp(values["log_drift_scale"]),
        "slope_damping": special.expit(values["logit_slope_damping"]),
        "slope_scale": np.exp(values["log_slope_scale"]),
        "availability_curvature": np.exp(values["log_availability_curvature"]),
        "floor": special.expit(values["logit_floor"]),
        "sigma": np.exp(values["log_sigma"]),
        "noise_loading": np.exp(values["log_noise_loading"]),
        "effects": np.stack([values[f"effect_{name}"] for name in FEATURES], axis=-1),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(getattr(theta, name), value, rtol=1e-5, err_msg=name)
    free_weekly = np.stack([values[f"weekly_{d}"] for d in range(6)], axis=-1)
    assert theta.weekly.shape == (3, 7)
    np.testing.assert_allclose(theta.weekly.sum(axis=-1), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        np.diff(theta.weekly[:, :6], axis=-1), np.diff(free_weekly, axis=-1), atol=1e-5
    )


def test_end_of_window_replaces_the_state_by_the_last_day_of_the_paths() -> None:
    num_draws, num_days, num_series, dim = 2, 4, 3, len(COORDINATES) + 1
    u = np.arange(num_draws * num_series * dim, dtype=np.float32).reshape(
        num_draws, num_series, dim
    )
    path = np.arange(num_draws * num_days * num_series, dtype=np.float32).reshape(
        num_draws, num_days, num_series
    )
    level, slope = 1_000.0 + path, 2_000.0 + path
    moved = move_state_to_window_end(u, level, slope)

    np.testing.assert_array_equal(moved[..., 1], level[:, -1])
    np.testing.assert_array_equal(moved[..., 2], slope[:, -1])
    np.testing.assert_array_equal(moved[..., 0], u[..., 0])
    np.testing.assert_array_equal(moved[..., 3:], u[..., 3:])


@pytest.mark.parametrize(("curvature", "floor"), [(0.5, 0.05), (3.0, 0.2), (12.0, 0.0)])
def test_availability_factor_goes_from_the_floor_to_one(curvature: float, floor: float) -> None:
    availability = jnp.linspace(0.0, 1.0, 21)
    factor = availability_factor(availability, jnp.full(21, curvature), jnp.full(21, floor))
    assert float(factor[0]) == pytest.approx(floor, abs=1e-6)
    assert float(factor[-1]) == pytest.approx(1.0, abs=1e-6)
    assert bool(jnp.all(jnp.diff(factor) > 0))


def test_linear_effect_sums_over_the_inputs_with_the_coefficients_of_each_series() -> None:
    inputs = jnp.array([[[1.0, 1.0], [0.0, 2.0]], [[0.5, 0.0], [1.0, 1.0]]])
    coefficients = jnp.array([[2.0, 4.0], [-1.0, 3.0]])
    effect = linear_effect(inputs, coefficients)
    np.testing.assert_allclose(effect, [[4.0, -1.0], [4.0, 1.0]], rtol=1e-6)


def test_noise_scale_is_the_basal_noise_at_a_factor_of_zero() -> None:
    level = jnp.array([0.0, 0.0, -50.0, 10.0])
    factor = jnp.array([0.0, 1.0, 1.0, 0.5])
    noise = noise_scale(level, factor, jnp.asarray(0.3), jnp.asarray(0.1))
    softplus_of_ten = 10.0 + np.log1p(np.exp(-10.0))
    expected = [0.02, 0.32 + 0.1 * np.log(2.0), 0.32, 0.17 + 0.05 * softplus_of_ten]
    np.testing.assert_allclose(noise, expected, rtol=1e-5)


@pytest.mark.parametrize("centered", [0.0, 0.7])
def test_local_level_adds_the_drift_and_the_slope_of_each_day_to_the_state(
    centered: float,
) -> None:
    """The same drift, written in two parameterizations, gives the same level."""
    drift_scale = jnp.array([0.1, 0.2])
    base = unpack_series_parameters(
        jnp.tile(base_prior().loc, (2, 1)), scale=np.ones(2, dtype=np.float32)
    )
    theta = base._replace(level=jnp.array([1.0, 0.5]), drift_scale=drift_scale)
    decentered = jnp.array([[1.0, -1.0], [0.5, 2.0], [-2.0, 0.0]])
    sites = {
        "drift_decentered": decentered * drift_scale**centered,
        "slope": jnp.array([[0.1, -0.05], [0.05, 0.0], [0.2, 0.1]]),
    }
    seeded = handlers.seed(handlers.substitute(local_level, sites), random.PRNGKey(0))
    level = seeded(Horizon.from_data(jnp.zeros((1, 3, 2)), None), theta, jnp.asarray(centered))
    np.testing.assert_allclose(level, [[1.2, 0.25], [1.3, 0.65], [1.3, 0.75]], rtol=1e-5)


def test_the_sales_distribution_follows_the_documented_mean_and_noise() -> None:
    """Location and scale of ``obs`` against the equations of the module docstring."""
    scale = np.array([2.0, 5.0])
    level_before = np.array([1.0, 0.5])
    drift_scale = np.array([0.1, 0.2])
    curvature, floor = np.array([3.0, 1.5]), np.array([0.1, 0.3])
    sigma, loading = np.array([0.3, 0.2]), np.array([0.1, 0.05])
    weekly = np.array(
        [[0.3, -0.1, 0.2, -0.5, 0.4, -0.3, 0.0], [-0.2, 0.1, 0.4, -0.4, -0.1, 0.2, 0.0]]
    )
    effects = np.array([[0.5, -0.2, 0.1, 0.3], [-0.4, 0.6, 0.2, -0.1]])
    availability = np.array([[1.0, 0.5], [0.0, 0.8], [0.6, 1.0]])
    features = np.array(
        [
            [[0.2, 0.0], [0.0, 0.3], [0.1, 0.1]],
            [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        ]
    )
    weekday = np.array([5, 6, 0])
    decentered = np.array([[1.0, -1.0], [0.5, 2.0], [-2.0, 0.0]])
    slope = np.array([[0.1, -0.05], [0.05, 0.0], [0.2, 0.1]])

    inputs = np.zeros((len(INPUTS), 3, 2), dtype=np.float32)
    inputs[0], inputs[1:5] = availability, features
    inputs[5 + weekday, np.arange(3)] = 1.0
    u = np.column_stack(
        [
            np.log(scale),
            level_before,
            np.zeros(2),
            np.log(drift_scale),
            np.zeros(2),
            np.zeros(2),
            np.log(curvature),
            special.logit(floor),
            np.log(sigma),
            np.log(loading),
            weekly[:, :6],
            effects,
        ]
    )
    sites = {
        "centered_drift": jnp.asarray(0.0),
        "u": jnp.asarray(u, dtype=jnp.float32),
        "drift_decentered": jnp.asarray(decentered, dtype=jnp.float32),
        "slope": jnp.asarray(slope, dtype=jnp.float32),
    }
    model = partial(panel_model, prior=base_prior(log_scale=(0.0, 1.0)))
    seeded = handlers.seed(handlers.substitute(model, sites), random.PRNGKey(0))
    sales = handlers.trace(seeded).get_trace(jnp.asarray(inputs))["obs"]["fn"]

    level = level_before + np.cumsum(drift_scale * decentered, axis=0) + np.cumsum(slope, axis=0)
    regression = sum(effects[:, c] * features[c] for c in range(4))
    factor = floor + (1 - floor) * (1 - np.exp(-curvature * availability)) / (
        1 - np.exp(-curvature)
    )
    mean = scale * factor * (level + weekly.T[weekday] + regression)
    noise = scale * (factor * (sigma + loading * np.log1p(np.exp(level))) + 0.02)
    np.testing.assert_allclose(sales.loc, mean, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(sales.scale, noise, rtol=1e-4)


def test_slope_transition_damps_the_slope_of_each_series() -> None:
    step = slope_transition(
        jnp.array([1.0, -2.0]), None, damping=jnp.array([0.5, 0.9]), scale=jnp.array([0.1, 0.2])
    )
    np.testing.assert_allclose(step.mean, [0.5, -1.8], rtol=1e-6)
    np.testing.assert_allclose(step.variance, [0.01, 0.04], rtol=1e-6)


def test_the_slope_decays_by_its_damping_every_day() -> None:
    """Damping 0.5, a slope of 1 before the window and a slope noise near zero."""
    names = ("log_scale", *COORDINATES)
    u = np.zeros((1, 2, len(names)), dtype=np.float32)
    u[..., names.index("slope")] = 1.0
    u[..., names.index("logit_slope_damping")] = 0.0
    u[..., names.index("log_slope_scale")] = -30.0
    u[..., names.index("log_drift_scale")] = -30.0
    draw = simulate_panel(random.PRNGKey(0), _inputs(duration=6, num_series=2), u=u)

    halved = 0.5 ** np.arange(1, 7)
    np.testing.assert_allclose(draw["slope"][0], np.tile(halved[:, None], (1, 2)), rtol=1e-5)
    np.testing.assert_allclose(
        draw["level"][0], np.tile(np.cumsum(halved)[:, None], (1, 2)), rtol=1e-5
    )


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


def test_simulate_takes_either_a_prior_or_u() -> None:
    prior = base_prior(log_scale=(0.0, 0.1))
    u = np.tile(prior.loc, (2, 2, 1))
    with pytest.raises(ValueError, match="either the prior"):
        simulate_panel(random.PRNGKey(4), _inputs(3, 2), prior=prior, u=u)
    with pytest.raises(ValueError, match="either the prior"):
        simulate_panel(random.PRNGKey(4), _inputs(3, 2))


def test_simulate_without_u_draws_it_from_the_prior() -> None:
    loc = np.zeros(len(COORDINATES) + 1, dtype=np.float32)
    loc[0], loc[1] = 2.0, 1.0
    prior = MultivariateNormalPrior(loc=loc, scale_tril=1e-3 * np.eye(loc.size, dtype=np.float32))
    draws = simulate_panel(random.PRNGKey(5), _inputs(5, 3), prior=prior, num_draws=7)
    assert draws["u"].shape == (7, 3, loc.size)
    np.testing.assert_allclose(draws["u"][..., 0], 2.0, atol=0.01)
