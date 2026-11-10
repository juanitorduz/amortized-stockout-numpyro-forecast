"""The new-series priors: the hierarchical predictive, the mixture ablation, pooling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from amortized_stockout.data import schema
from amortized_stockout.model.hier_prior import STATIC_SITES, HierarchicalPrior
from amortized_stockout.model.panel_model import PRIORS
from amortized_stockout.model.priors import (
    MixturePrior,
    load_prior,
    pooled_panel_draws,
)
from amortized_stockout.model.series import (
    SeriesState,
    n_unconstrained,
    params_to_unconstrained,
)

N_COV = len(schema.FEATURE_NAMES)


def unconstrained_draws(
    prior: HierarchicalPrior | MixturePrior, key: jax.Array, n: int
) -> np.ndarray:
    """``[unconstrained statics, initial level]`` draws of a prior."""
    params, state0 = prior.sample(key, n)
    assert np.allclose(np.asarray(state0.slope), 0.0)
    return np.concatenate(
        [np.asarray(params_to_unconstrained(params)), np.asarray(state0.level)[:, None]], axis=1
    )


def test_hierarchical_prior_reads_the_hyperposterior(
    toy_prior: HierarchicalPrior, toy_hyper: dict[str, np.ndarray]
) -> None:
    assert toy_prior.n_cov == N_COV
    assert toy_prior.n_draws == 200
    # Shared sites: the drawn value, no spread; per-series availability sites: the prior.
    np.testing.assert_allclose(toy_prior.loc["phi_trend"], toy_hyper["u_phi_trend"])
    assert np.all(toy_prior.spread["phi_trend"] == 0.0)
    assert np.all(toy_prior.loc["floor"] == PRIORS["floor"][0])
    assert np.all(toy_prior.spread["b_avail"] == PRIORS["b_avail"][1])
    # A new series in a new store: between- and within-store spreads combined.
    within = np.sqrt((toy_hyper["b_scale_store"] ** 2).mean(-1))
    np.testing.assert_allclose(
        toy_prior.b_spread, np.sqrt(toy_hyper["b_tau"] ** 2 + within**2), rtol=1e-6
    )
    assert set(STATIC_SITES) | {"init_level"} == set(toy_prior.loc)


def test_hierarchical_prior_draws_match_its_normal_summary(
    toy_prior: HierarchicalPrior, key: jax.Array
) -> None:
    """``as_normal`` (the reference VI's prior) has the predictive's first two moments."""
    theta = unconstrained_draws(toy_prior, key, 60_000)
    loc, scale = toy_prior.as_normal()
    assert loc.shape == scale.shape == (n_unconstrained(N_COV) + 1,)
    np.testing.assert_allclose(theta.mean(0), loc, atol=0.03 * scale.max())
    np.testing.assert_allclose(theta.std(0), scale, rtol=0.05, atol=1e-3)
    # The launch step is folded into the initial level.
    launch = schema.PANEL_FEATURE_NAMES.index(schema.COL_POST_RAMP)
    expected_level = toy_prior.loc["init_level"].mean() + toy_prior.b_loc[:, launch].mean()
    assert theta[:, -1].mean() == pytest.approx(expected_level, abs=0.02)


def test_hierarchical_prior_save_load(
    toy_prior: HierarchicalPrior, key: jax.Array, tmp_path
) -> None:
    path = tmp_path / "prior.npz"
    toy_prior.save(path)
    loaded = load_prior("hierarchical", path)
    assert isinstance(loaded, HierarchicalPrior)
    np.testing.assert_allclose(
        unconstrained_draws(loaded, key, 50), unconstrained_draws(toy_prior, key, 50), rtol=1e-6
    )


def test_mixture_prior_fit_sample_save_load(
    toy_prior: HierarchicalPrior, key: jax.Array, tmp_path
) -> None:
    params, state0 = toy_prior.sample(key, 6000)
    prior = MixturePrior.fit(params, state0, n_components=2)
    assert prior.dim == n_unconstrained(N_COV) + 1
    source = unconstrained_draws(toy_prior, jax.random.fold_in(key, 1), 6000)
    fitted = unconstrained_draws(prior, jax.random.fold_in(key, 2), 6000)
    np.testing.assert_allclose(fitted.mean(0), source.mean(0), atol=0.1 * source.std(0).max())
    path = tmp_path / "mixture.npz"
    prior.save(path)
    loaded = load_prior("mixture", path)
    assert isinstance(loaded, MixturePrior)
    np.testing.assert_allclose(loaded.means, prior.means)
    with pytest.raises(ValueError, match="Too few draws"):
        MixturePrior.fit(
            jax.tree_util.tree_map(lambda x: x[:10], params),
            SeriesState(state0.level[:10], state0.slope[:10]),
            n_components=2,
        )


def test_pooled_panel_draws_layout_rotation_and_level_offset() -> None:
    n_sample, n_series, n_cov = 3, 2, 4
    rng = np.random.default_rng(0)
    posterior = {
        name: rng.uniform(0.1, 0.9, size=(n_sample, n_series))
        for name in ("drift_scale", "phi_trend", "tau_trend", "b_avail", "floor", "sigma")
    }
    posterior["init_level"] = np.ones((n_sample, n_series))
    posterior["seasonal"] = np.broadcast_to(np.arange(7.0), (n_sample, n_series, 7)).copy()
    posterior["b"] = np.arange(n_sample * n_cov * n_series, dtype=float).reshape(
        n_sample, n_cov, n_series
    )
    scale = np.array([2.0, 4.0])
    params, state0 = pooled_panel_draws(
        posterior, scale, covariate_index=[0, 2], level_offset_index=[3], dow0=3
    )
    assert params.b.shape == (n_sample * n_series, 2)
    # Draw s, series j lands at row s * n_series + j; b keeps covariates 0 and 2.
    np.testing.assert_allclose(np.asarray(params.b)[1 * n_series + 1], posterior["b"][1, [0, 2], 1])
    np.testing.assert_allclose(
        np.asarray(params.log_scale).reshape(n_sample, n_series),
        np.broadcast_to(np.log(scale), (n_sample, n_series)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(state0.level).reshape(n_sample, n_series), 1.0 + posterior["b"][:, 3, :]
    )
    # The panel's profile is panel-day indexed: weekday w is panel entry (w - dow0) % 7.
    np.testing.assert_allclose(np.asarray(params.seasonal)[0], np.roll(np.arange(7.0), 3))
    assert jnp.asarray(params.floor).shape == (n_sample * n_series,)
