"""Unit tests of the v2 (cold-start system) pieces."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import polars as pl
import pytest
from numpyro.infer import Predictive

from amortized_stockout.amortized.dataset_v2 import (
    SimulationConfigV2,
    left_pad_features,
    simulate_set_v2,
    summary_channel_names_v2,
    summary_features_v2,
)
from amortized_stockout.amortized.windows import ParametricCovariateSampler
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, split_series_keep_siblings
from amortized_stockout.evaluation.coldstart import make_coldstart_data
from amortized_stockout.evaluation.coldstart_v2 import (
    per_series_scores,
    sibling_counts,
    store_sibling_forecast,
)
from amortized_stockout.evaluation.recovery import recovery_summary
from amortized_stockout.model.hier_prior import NEW_STORE, HierarchicalPrior
from amortized_stockout.model.panel_fit import hyperposterior
from amortized_stockout.model.panel_model import (
    GLOBAL_SITES,
    HIER_HYPER_SITES,
    HIER_SERIES_SITES,
    make_hierarchical_panel_model,
)
from amortized_stockout.model.series import SEASON_PERIOD, params_to_unconstrained
from amortized_stockout.model.series_reference import (
    ReferenceConfig,
    fit_single_series_svi,
    store_normals,
)

N_COV_PANEL = len(schema.PANEL_FEATURE_NAMES)
N_COV = len(schema.FEATURE_NAMES)
COVARIATE_INDEX = [schema.PANEL_FEATURE_NAMES.index(n) for n in schema.FEATURE_NAMES]
LEVEL_OFFSET_INDEX = [schema.PANEL_FEATURE_NAMES.index(schema.COL_POST_RAMP)]


@pytest.fixture(scope="module")
def toy_prior() -> HierarchicalPrior:
    """A hand-built hyperposterior (3 stores, 200 draws) wrapped as a prior."""
    rng = np.random.default_rng(3)
    s, n_stores = 200, 3
    hyper: dict[str, np.ndarray] = {
        "mu_init_level": rng.normal(1.0, 0.02, s),
        "tau_init_level": np.abs(rng.normal(0.3, 0.01, s)),
        "mu_sigma": rng.normal(-1.4, 0.02, s),
        "tau_sigma": np.abs(rng.normal(0.2, 0.01, s)),
        "u_drift_scale": rng.normal(-3.3, 0.05, s),
        "u_phi_trend": rng.normal(1.4, 0.1, s),
        "u_tau_trend": rng.normal(-4.2, 0.05, s),
        "u_b_avail": rng.normal(0.9, 0.05, s),
        "u_floor": rng.normal(-2.5, 0.05, s),
        "u_noise_loading": rng.normal(-3.0, 0.05, s),
        "seasonal_scale": np.abs(rng.normal(0.1, 0.005, s)),
        "b_mu": rng.normal([1.0, 0.2, 0.25, 0.6], 0.02, (s, N_COV_PANEL)),
        "b_tau": np.abs(rng.normal(0.3, 0.01, (s, N_COV_PANEL))),
        "b_loc_store": rng.normal(0.5, 0.05, (s, N_COV_PANEL, n_stores))
        + np.arange(n_stores)[None, None, :] * 0.4,
        "b_scale_store": np.abs(rng.normal(0.15, 0.01, (s, N_COV_PANEL, n_stores))),
    }
    return HierarchicalPrior.from_hyperposterior(
        hyper,
        store_ids=[11, 22, 33],
        scale=np.exp(rng.normal(np.log(5.0), 0.5, 40)),
        covariate_index=COVARIATE_INDEX,
        level_offset_index=LEVEL_OFFSET_INDEX,
    )


def test_split_keeps_a_sibling_per_cold_store(tiny_panel: Panel) -> None:
    train, cold = split_series_keep_siblings(tiny_panel, cold_share=0.5, seed=0)
    assert train.n_series + cold.n_series == tiny_panel.n_series
    assert not set(train.series_ids) & set(cold.series_ids)
    train_stores = {train.store_ids[i] for i in train.store_index}
    assert all(cold.store_ids[i] in train_stores for i in cold.store_index)
    assert cold.n_series > 0


def test_hier_prior_sample_matches_its_density(toy_prior: HierarchicalPrior) -> None:
    key = jax.random.PRNGKey(0)
    n = 20_000
    for store in (NEW_STORE, 0, 2):
        params, state = toy_prior.sample(key, n, np.full(n, store))
        draws = np.concatenate(
            [np.asarray(params_to_unconstrained(params)), np.asarray(state.level)[:, None]], axis=1
        )
        loc, scale = toy_prior.as_normal(store)
        assert loc.shape == (draws.shape[1],)
        np.testing.assert_allclose(draws.mean(0), loc, atol=0.03)
        np.testing.assert_allclose(draws.std(0), scale, atol=0.03)
    # Global sites: zero spread, the posterior draws' spread survives in the density.
    i_drift = 1  # log_drift_scale follows log_scale in the unconstrained layout
    _, scale_new = toy_prior.as_normal(NEW_STORE)
    assert 0.03 < scale_new[i_drift] < 0.08


def test_hier_prior_store_context_and_lookup(toy_prior: HierarchicalPrior) -> None:
    assert toy_prior.store_index_of(22) == 1
    assert toy_prior.store_index_of(99) == NEW_STORE
    assert toy_prior.store_index_of(None) == NEW_STORE
    ctx = toy_prior.contexts(np.array([0, 2, NEW_STORE]))
    assert ctx.shape == (3, 2 * N_COV)
    # Store 2's locations sit 0.8 above store 0's by construction.
    assert np.all(ctx[1, :N_COV] - ctx[0, :N_COV] > 0.5)
    # The new store's spread is the between-store spread, wider than a known store's.
    assert np.all(ctx[2, N_COV:] > ctx[0, N_COV:])


def test_hier_prior_round_trip(toy_prior: HierarchicalPrior, tmp_path) -> None:
    path = tmp_path / "prior.npz"
    toy_prior.save(path)
    loaded = HierarchicalPrior.load(path)
    assert loaded.store_ids == toy_prior.store_ids
    for name in (*HIER_SERIES_SITES, *GLOBAL_SITES):
        np.testing.assert_array_equal(loaded.mu[name], toy_prior.mu[name])
        np.testing.assert_array_equal(loaded.tau[name], toy_prior.tau[name])
    np.testing.assert_allclose(loaded.as_normal(1)[0], toy_prior.as_normal(1)[0])


def test_left_padding_matches_real_window_featurization() -> None:
    rng = np.random.default_rng(0)
    n, k_max, k = 5, 14, 9
    y = rng.gamma(4.0, 1.0, (n, k_max)).astype(np.float32)
    cov = rng.random((n, k_max, 1 + N_COV)).astype(np.float32)
    dow0 = rng.integers(0, 7, n)
    simulated = np.asarray(left_pad_features(y, cov, dow0, np.full(n, k)))
    real = np.asarray(
        summary_features_v2(
            y[:, -k:], cov[:, -k:], (dow0 + (k_max - k)) % SEASON_PERIOD, k_max=k_max
        )
    )
    np.testing.assert_allclose(simulated, real, atol=1e-6)
    names = summary_channel_names_v2(schema.FEATURE_NAMES)
    assert simulated.shape == (n, k_max, len(names))
    observed = simulated[:, :, names.index("observed")]
    assert np.all(observed[:, : k_max - k] == 0)
    assert np.all(observed[:, k_max - k :] == 1)
    assert np.all(simulated[:, : k_max - k, :] == 0)  # every other channel zero when unobserved
    with pytest.raises(ValueError, match="exceeds k_max"):
        summary_features_v2(y, cov, dow0, k_max=k_max - 1)


def test_simulate_set_v2_shapes_and_store_mix(toy_prior: HierarchicalPrior, key: jax.Array) -> None:
    cfg = SimulationConfigV2(n_sim=256, k_min=1, k_max=10, burn_in=5, new_store_share=0.3)
    sampler = ParametricCovariateSampler(duration=10, n_features=N_COV)
    simulated = simulate_set_v2(key, toy_prior, sampler, cfg)
    assert simulated.summary_variables.shape == (256, 10, 3 + N_COV + 2)
    assert simulated.inference_conditions.shape == (256, 2 * N_COV)
    assert simulated.context_lengths.min() >= 1
    assert simulated.context_lengths.max() <= 10
    share_new = (simulated.store_index == NEW_STORE).mean()
    assert 0.15 < share_new < 0.45
    assert np.isfinite(simulated.inference_variables).all()
    bf = simulated.as_bayesflow(with_conditions=False)
    assert "inference_conditions" not in bf


def test_hierarchical_panel_model_prior_predictive(tiny_panel: Panel, key: jax.Array) -> None:
    inputs = jnp.asarray(tiny_panel.inputs(schema.PANEL_FEATURE_NAMES))
    model = make_hierarchical_panel_model(
        jnp.asarray(tiny_panel.store_index), tiny_panel.n_stores, tiny_panel.n_series, N_COV_PANEL
    )
    draws = Predictive(model, num_samples=3)(key, inputs)
    for name in HIER_HYPER_SITES:
        assert name in draws
    assert draws["init_level"].shape == (3, tiny_panel.n_series)
    assert draws["drift_scale"].shape == (3, tiny_panel.n_series)
    np.testing.assert_allclose(draws["drift_scale"][:, 0], draws["drift_scale"][:, -1])  # shared
    assert draws["b"].shape == (3, N_COV_PANEL, tiny_panel.n_series)
    hyper = hyperposterior(draws)
    assert hyper["b_loc_store"].shape == (3, N_COV_PANEL, tiny_panel.n_stores)
    numpyro.enable_x64(False)


def test_reference_fit_under_hierarchical_prior(
    toy_prior: HierarchicalPrior, key: jax.Array
) -> None:
    n, k = 3, 7
    rng = np.random.default_rng(1)
    cov = np.ones((n, k, 1 + N_COV), np.float32)
    cov[:, :, 1:] = rng.random((n, k, N_COV)) < 0.3
    y = rng.gamma(5.0, 1.0, (n, k)).astype(np.float32)
    theta, losses = fit_single_series_svi(
        key,
        toy_prior,
        jnp.asarray(cov),
        jnp.zeros(n, jnp.int32),
        jnp.asarray(y),
        ReferenceConfig(burn_in=4, svi_steps=60, num_draws=20),
        store_index=np.array([0, NEW_STORE, 2]),
    )
    assert theta.shape == (n, 20, len(params_to_unconstrained(toy_prior.sample(key, 1)[0])[0]) + 2)
    assert np.isfinite(np.asarray(theta)).all()
    assert losses.shape == (n, 60)
    normals = store_normals(toy_prior, np.array([0, 2]), 2)
    assert normals is not None
    assert normals[0].shape[0] == 2


def test_recovery_summary_perfect_and_shrunk() -> None:
    rng = np.random.default_rng(0)
    truth = rng.normal(0.0, 1.0, 100)
    perfect = recovery_summary(truth, truth.copy(), np.full(100, 1.0), "x")
    assert perfect.slope == pytest.approx(1.0)
    assert perfect.rank_correlation == pytest.approx(1.0)
    assert perfect.coverage_90 == 1.0
    assert perfect.z_mean == 0.0
    shrunk = recovery_summary(truth, 0.5 * truth, np.full(100, 0.01), "x")
    assert shrunk.slope == pytest.approx(0.5)
    assert shrunk.coverage_90 < 0.2
    flat = recovery_summary(truth, np.full(100, 0.3), np.full(100, 0.1), "x")
    assert np.isnan(flat.slope)
    assert np.isnan(flat.rank_correlation)


def test_store_sibling_baseline_and_per_series_scores(
    tiny_panel: Panel, rng: np.random.Generator
) -> None:
    train, cold = split_series_keep_siblings(tiny_panel, cold_share=0.5, seed=0)
    data = make_coldstart_data(cold, schema.FEATURE_NAMES, 7)
    siblings = sibling_counts(train, data)
    assert siblings.shape == (cold.n_series,)
    assert siblings.min() >= 1
    result = store_sibling_forecast(train, data, name="sib", n_samples=30, rng=rng)
    assert result.sales.shape == (cold.n_series, 30, data.horizon)
    train_sales = train.values(schema.COL_SALES)[: train.t_train].astype(np.float32)
    assert np.isin(result.sales, train_sales).all()
    scores = per_series_scores([result], data, siblings=siblings)
    assert scores.shape[0] == cold.n_series
    assert set(scores["method"].to_list()) == {"sib"}
    assert (scores["crps"] >= 0).all()
    assert scores["demand_crps_scaled"].is_nan().all()
    assert isinstance(scores, pl.DataFrame)
