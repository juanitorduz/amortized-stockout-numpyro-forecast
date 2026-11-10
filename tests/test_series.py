"""The observation model, the parameter vector and the single-series simulator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from amortized_stockout.model.observation import BASAL_NOISE, availability_factor, noise_sd
from amortized_stockout.model.series import (
    SCALAR_NAMES,
    ZERO_SUM_BASIS,
    SeriesParams,
    SeriesState,
    day_of_week,
    free_to_seasonal,
    n_unconstrained,
    params_to_unconstrained,
    seasonal_to_free,
    simulate_series,
    unconstrained_names,
    unconstrained_to_params,
)
from helpers import one_series


def test_availability_factor_endpoints_and_monotonicity() -> None:
    grid = jnp.linspace(0.0, 1.0, 51)
    factor = availability_factor(grid, 3.0, 0.05)
    assert float(factor[0]) == pytest.approx(0.05)
    assert float(factor[-1]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(np.asarray(factor)) > 0)
    # Small b_avail is numerically stable and close to linear.
    np.testing.assert_allclose(np.asarray(availability_factor(grid, 1e-4, 0.0)), grid, atol=1e-3)
    batched = availability_factor(
        grid[None, :], jnp.array([1.0, 5.0])[:, None], jnp.array([0.0, 0.1])[:, None]
    )
    assert batched.shape == (2, 51)


def test_noise_is_proportional_to_the_factor_plus_a_floor() -> None:
    assert float(noise_sd(jnp.asarray(0.0), 0.3)) == pytest.approx(BASAL_NOISE)
    assert float(noise_sd(jnp.asarray(1.0), 0.3)) == pytest.approx(0.3 + BASAL_NOISE)


def test_zero_sum_basis_is_orthonormal_and_zero_sum() -> None:
    np.testing.assert_allclose(ZERO_SUM_BASIS.T @ ZERO_SUM_BASIS, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(ZERO_SUM_BASIS.sum(axis=0), 0.0, atol=1e-12)
    free = jnp.asarray(np.random.default_rng(0).normal(size=(5, 6)), dtype=jnp.float32)
    seasonal = free_to_seasonal(free)
    np.testing.assert_allclose(np.asarray(seasonal.sum(-1)), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(seasonal_to_free(seasonal)), free, atol=1e-5)


def test_unconstrained_round_trip() -> None:
    params = jax.tree_util.tree_map(lambda x: jnp.stack([x, 1.1 * x]), one_series())
    params = params._replace(seasonal=params.seasonal - params.seasonal.mean(-1, keepdims=True))
    theta = params_to_unconstrained(params)
    assert theta.shape == (2, n_unconstrained(3))
    names = unconstrained_names(3, ("discount", "activity", "holiday"))
    assert len(names) == n_unconstrained(3)
    assert names[: len(SCALAR_NAMES)] == list(SCALAR_NAMES)
    assert names[-3:] == ["b_discount", "b_activity", "b_holiday"]
    back = unconstrained_to_params(theta)
    for name in SeriesParams._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(back, name)), np.asarray(getattr(params, name)), rtol=1e-5, atol=1e-6
        )


def test_day_of_week_wraps() -> None:
    assert day_of_week(5, 4).tolist() == [5, 6, 0, 1]


def test_simulate_series_shapes_units_and_state(key: jax.Array) -> None:
    params = one_series()
    state0 = SeriesState(level=jnp.asarray(1.0), slope=jnp.asarray(0.0))
    covariates = jnp.concatenate([jnp.ones((20, 1)), jnp.zeros((20, 3))], axis=1)
    path = simulate_series(key, params, state0, covariates, 2)
    assert path.y_raw.shape == path.demand_raw.shape == (20,)
    assert float(path.y_scaled.min()) >= 0.0
    np.testing.assert_allclose(np.asarray(path.y_raw), np.asarray(path.y_scaled) * 4.0, rtol=1e-5)
    assert float(path.state_last.level) == pytest.approx(float(path.level[-1]))
    assert float(path.state_last.slope) == pytest.approx(float(path.slope[-1]))
    # Expected demand is the level plus the weekday profile, in sale units.
    expected = (path.level + params.seasonal[day_of_week(2, 20)]) * 4.0
    np.testing.assert_allclose(np.asarray(path.demand_raw), np.asarray(expected), rtol=1e-5)


def test_burn_in_moves_the_state_but_not_the_window(key: jax.Array) -> None:
    params = one_series(drift_scale=0.2)
    state0 = SeriesState(level=jnp.asarray(1.0), slope=jnp.asarray(0.0))
    covariates = jnp.ones((10, 4))
    without = simulate_series(key, params, state0, covariates, 0, burn_in=0)
    with_burn = simulate_series(key, params, state0, covariates, 0, burn_in=15)
    assert with_burn.y_raw.shape == without.y_raw.shape == (10,)
    assert not np.allclose(np.asarray(with_burn.level), np.asarray(without.level))


def test_availability_censors_sales_but_not_demand(key: jax.Array) -> None:
    params = one_series(sigma=1e-3, drift_scale=1e-4, tau_trend=1e-4, floor=0.05)
    state0 = SeriesState(level=jnp.asarray(2.0), slope=jnp.asarray(0.0))
    in_stock = jnp.concatenate([jnp.ones((14, 1)), jnp.zeros((14, 3))], axis=1)
    sold_out = jnp.zeros((14, 4))
    full = simulate_series(key, params, state0, in_stock, 0)
    out = simulate_series(key, params, state0, sold_out, 0)
    ratio = np.asarray(out.y_scaled).mean() / np.asarray(full.y_scaled).mean()
    assert ratio == pytest.approx(0.05, abs=0.02)
    np.testing.assert_allclose(np.asarray(full.demand_raw), np.asarray(out.demand_raw), rtol=1e-4)
