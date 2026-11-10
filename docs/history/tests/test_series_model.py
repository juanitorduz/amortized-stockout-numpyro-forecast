"""The availability factor, parameter transforms, the simulator and the priors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from amortized_stockout.model.availability import availability_factor
from amortized_stockout.model.priors import BasePrior, PopulationPrior, SeriesPrior
from amortized_stockout.model.series import (
    ZERO_SUM_BASIS,
    EndogenousAvailability,
    SeriesState,
    day_of_week,
    free_to_seasonal,
    n_unconstrained,
    params_to_unconstrained,
    seasonal_to_free,
    simulate_series,
    simulate_series_batch,
    unconstrained_names,
    unconstrained_to_params,
)


def test_availability_factor_endpoints_and_monotonicity() -> None:
    grid = jnp.linspace(0.0, 1.0, 51)
    factor = availability_factor(grid, 3.0, 0.05)
    assert float(factor[0]) == pytest.approx(0.05)
    assert float(factor[-1]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(np.asarray(factor)) > 0)
    # Small b_avail is numerically stable and close to linear.
    linear = availability_factor(grid, 1e-4, 0.0)
    assert np.allclose(np.asarray(linear), np.asarray(grid), atol=1e-3)
    # Broadcasting over parameter batches.
    batched = availability_factor(
        grid[None, :], jnp.array([1.0, 5.0])[:, None], jnp.array([0.0, 0.1])[:, None]
    )
    assert batched.shape == (2, 51)


def test_zero_sum_basis_is_orthonormal_and_zero_sum() -> None:
    assert np.allclose(ZERO_SUM_BASIS.T @ ZERO_SUM_BASIS, np.eye(6), atol=1e-12)
    assert np.allclose(ZERO_SUM_BASIS.sum(axis=0), 0.0, atol=1e-12)
    free = jnp.asarray(np.random.default_rng(0).normal(size=(5, 6)), dtype=jnp.float32)
    seasonal = free_to_seasonal(free)
    assert np.allclose(np.asarray(seasonal.sum(-1)), 0.0, atol=1e-5)
    assert np.allclose(np.asarray(seasonal_to_free(seasonal)), np.asarray(free), atol=1e-5)


def test_unconstrained_round_trip(key: jax.Array) -> None:
    params, _ = BasePrior(n_cov=3).sample(key, 7)
    theta = params_to_unconstrained(params)
    assert theta.shape == (7, n_unconstrained(3))
    assert len(unconstrained_names(3)) == n_unconstrained(3)
    assert unconstrained_names(2, ("discount", "holiday"))[-2:] == ["b_discount", "b_holiday"]
    back = unconstrained_to_params(theta)
    for name in params._fields:
        if name == "logit_stockout":
            continue  # nuisance, not part of the vector
        assert np.allclose(
            np.asarray(getattr(params, name)), np.asarray(getattr(back, name)), atol=1e-5
        ), name
    assert np.all(np.asarray(back.floor) > 0)
    assert np.all(np.asarray(back.floor) < 1)


def test_day_of_week_wraps() -> None:
    assert day_of_week(5, 4).tolist() == [5, 6, 0, 1]


@pytest.fixture
def one_series(key: jax.Array):
    params, state0 = BasePrior(n_cov=3).sample(key, 1)
    params = jax.tree_util.tree_map(lambda x: x[0], params)
    state0 = SeriesState(level=state0.level[0], slope=state0.slope[0])
    return params, state0


def test_simulate_series_shapes_and_nonnegativity(key: jax.Array, one_series) -> None:
    params, state0 = one_series
    cov = jnp.ones((20, 4))
    path = simulate_series(key, params, state0, cov, 2)
    assert path.y_raw.shape == (20,)
    assert float(path.y_scaled.min()) >= 0.0
    assert np.allclose(
        np.asarray(path.y_raw), np.asarray(path.y_scaled) * np.exp(float(params.log_scale))
    )
    assert float(path.state_last.level) == pytest.approx(float(path.level[-1]))
    assert float(path.state_last.slope) == pytest.approx(float(path.slope[-1]))
    assert np.allclose(np.asarray(path.availability), 1.0)


def test_simulate_series_burn_in_shifts_state_but_keeps_window_length(
    key: jax.Array, one_series
) -> None:
    params, state0 = one_series
    cov = jnp.ones((10, 4))
    without = simulate_series(key, params, state0, cov, 0, burn_in=0)
    with_burn = simulate_series(key, params, state0, cov, 0, burn_in=15)
    assert with_burn.y_raw.shape == without.y_raw.shape == (10,)
    # The window states differ once the dynamics ran through the burn-in.
    assert not np.allclose(np.asarray(with_burn.level), np.asarray(without.level))


def test_availability_censors_sales(key: jax.Array, one_series) -> None:
    params, state0 = one_series
    params = params._replace(
        sigma=jnp.asarray(1e-3),
        noise_loading=jnp.asarray(0.0),
        drift_scale=jnp.asarray(1e-4),
        tau_trend=jnp.asarray(1e-4),
        floor=jnp.asarray(0.05),
    )
    state0 = SeriesState(level=jnp.asarray(2.0), slope=jnp.asarray(0.0))
    full = simulate_series(
        key, params, state0, jnp.concatenate([jnp.ones((14, 1)), jnp.zeros((14, 3))], 1), 0
    )
    out = simulate_series(
        key, params, state0, jnp.concatenate([jnp.zeros((14, 1)), jnp.zeros((14, 3))], 1), 0
    )
    ratio = np.asarray(out.y_scaled).mean() / np.asarray(full.y_scaled).mean()
    assert ratio == pytest.approx(0.05, abs=0.03)
    # Full-availability demand is unaffected by the availability input.
    assert np.allclose(np.asarray(full.demand_raw), np.asarray(out.demand_raw), rtol=1e-4)


def test_endogenous_availability_depends_on_demand(key: jax.Array) -> None:
    params, state0 = BasePrior(n_cov=3).sample(key, 512)
    params = params._replace(logit_stockout=jnp.full((512,), 0.0))
    cov = jnp.ones((512, 14, 4))
    keys = jax.random.split(key, 512)
    path = simulate_series_batch(
        keys,
        params,
        state0,
        cov,
        jnp.zeros(512, dtype=jnp.int32),
        endogenous=EndogenousAvailability(sensitivity=3.0, zero_prob=0.5),
    )
    avail = np.asarray(path.availability)
    assert avail.shape == (512, 14)
    stockout = avail < 0.9  # in-stock days sit just below one (label-noise mimic)
    assert 0.2 < stockout.mean() < 0.9
    assert (avail == 0.0).mean() > 0.05
    assert (avail[~stockout] > 0.9).all()
    # Stockouts cluster on above-average demand days.
    demand = np.asarray(path.demand_raw)
    ratio = demand / np.maximum(demand.mean(axis=1, keepdims=True), 1e-6)
    assert ratio[stockout].mean() > ratio[~stockout].mean()


def test_base_prior_samples_are_valid(key: jax.Array) -> None:
    prior = BasePrior(n_cov=2)
    assert isinstance(prior, SeriesPrior)
    params, state0 = prior.sample(key, 1000)
    assert params.b.shape == (1000, 2)
    assert params.seasonal.shape == (1000, 7)
    assert np.allclose(np.asarray(params.seasonal.sum(-1)), 0.0, atol=1e-5)
    assert np.all(np.asarray(params.floor) > 0)
    assert np.all(np.asarray(params.floor) < 1)
    assert np.all(np.asarray(params.phi_trend) < 1)
    assert np.asarray(state0.slope).max() == 0.0
    assert abs(float(np.asarray(state0.level).mean()) - 1.0) < 0.1


def test_population_prior_fit_sample_save_load(key: jax.Array, tmp_path) -> None:
    params, state0 = BasePrior(n_cov=3).sample(key, 4000)
    prior = PopulationPrior.fit(params, state0, n_components=2)
    assert prior.dim == n_unconstrained(3) + 1
    assert prior.n_components == 2
    draws, states = prior.sample(key, 3000)
    assert draws.b.shape == (3000, 3)
    # The fitted population reproduces the pooled draws' marginals roughly.
    assert float(np.asarray(draws.floor).mean()) == pytest.approx(
        float(np.asarray(params.floor).mean()), abs=0.03
    )
    assert float(np.asarray(states.level).std()) == pytest.approx(0.5, abs=0.1)
    path = tmp_path / "prior.npz"
    prior.save(str(path))
    loaded = PopulationPrior.load(str(path))
    assert np.allclose(loaded.means, prior.means)
    assert loaded.n_cov == 3
    with pytest.raises(ValueError, match="Too few draws"):
        PopulationPrior.fit(
            jax.tree_util.tree_map(lambda x: x[:10], params),
            SeriesState(state0.level[:10], state0.slope[:10]),
            n_components=2,
        )


def test_pooled_panel_draws_layout_and_level_offset() -> None:
    from amortized_stockout.model.priors import pooled_panel_draws

    n_sample, n_series, n_cov = 3, 2, 4
    rng = np.random.default_rng(0)
    posterior = {
        name: rng.uniform(0.1, 0.9, size=(n_sample, n_series))
        for name in (
            "drift_scale",
            "phi_trend",
            "tau_trend",
            "b_avail",
            "floor",
            "sigma",
            "noise_loading",
        )
    }
    posterior["init_level"] = np.ones((n_sample, n_series))
    posterior["seasonal"] = np.zeros((n_sample, n_series, 7))
    posterior["b"] = np.arange(n_sample * n_cov * n_series, dtype=float).reshape(
        n_sample, n_cov, n_series
    )
    scale = np.array([2.0, 4.0])
    params, state0 = pooled_panel_draws(
        posterior, scale, covariate_index=[0, 2], level_offset_index=[3]
    )
    assert params.b.shape == (n_sample * n_series, 2)
    # Draw s, series j lands at row s * n_series + j; b keeps covariates 0 and 2.
    assert np.allclose(np.asarray(params.b)[1 * n_series + 1], posterior["b"][1, [0, 2], 1])
    assert np.allclose(
        np.asarray(params.log_scale).reshape(n_sample, n_series), np.log(scale)[None, :]
    )
    assert np.allclose(
        np.asarray(state0.level).reshape(n_sample, n_series), 1.0 + posterior["b"][:, 3, :]
    )
