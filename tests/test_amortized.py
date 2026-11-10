"""The amortizer's simulated sets, featurization, estimator and forecasts."""

from __future__ import annotations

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
    left_pad_features,
    n_inference_variables,
    simulate_set,
    split_targets,
    summary_channel_names,
    summary_features,
)
from amortized_stockout.amortized.estimator import (
    EstimatorConfig,
    build_estimator,
    load_estimator,
    sample_ensemble,
    sample_posterior,
    save_estimator,
    train_estimator,
)
from amortized_stockout.amortized.inference import draws_to_posterior, forecast_posterior
from amortized_stockout.amortized.windows import (
    CovariateWindowSampler,
    ParametricCovariateSampler,
    build_window_pool,
)
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.series import SeriesState

N_COV = len(schema.FEATURE_NAMES)
K_MAX = 10


@pytest.fixture(scope="module")
def simulated(toy_prior: HierarchicalPrior) -> SimulatedSet:
    cfg = SimulationConfig(n_sim=512, k_min=1, k_max=K_MAX, burn_in=4)
    return simulate_set(
        jax.random.PRNGKey(5), toy_prior, ParametricCovariateSampler(duration=K_MAX), cfg
    )


def test_left_padding_masks_everything_before_the_context() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(1, 5, (2, 5))
    cov = rng.uniform(0.5, 1, (2, 5, 1 + N_COV))
    out = np.asarray(left_pad_features(y, cov, np.array([0, 4]), np.array([2, 5])))
    assert out.shape == (2, 5, len(summary_channel_names(schema.FEATURE_NAMES)))
    assert np.all(out[0, :3] == 0.0)  # unobserved: every channel zero, the mask too
    np.testing.assert_allclose(out[0, 3:, 1], 1.0)
    np.testing.assert_allclose(out[1, :, 0], np.log1p(y[1]), rtol=1e-6)
    np.testing.assert_allclose(out[1, :, 2 : 3 + N_COV], cov[1], rtol=1e-6)
    # Weekday channels: sin/cos of 2 pi dow / 7, starting from weekday 4.
    angle = 2 * np.pi * ((4 + np.arange(5)) % 7) / 7
    np.testing.assert_allclose(out[1, :, -2], np.sin(angle), atol=1e-6)


def test_real_contexts_are_featurized_exactly_like_simulated_ones(
    simulated: SimulatedSet,
) -> None:
    """A context of k days cut out of a simulated window reproduces its summary input."""
    for k in (1, 4, K_MAX):
        rows = np.flatnonzero(simulated.context_lengths == k)[:20]
        assert rows.size > 0
        dow_first = (simulated.dow0[rows] + K_MAX - k) % 7
        x = np.asarray(
            summary_features(
                simulated.y_raw[rows, -k:],
                simulated.covariates[rows, -k:],
                dow_first,
                k_max=K_MAX,
            )
        )
        np.testing.assert_allclose(x, simulated.summary_variables[rows], atol=1e-5)
    with pytest.raises(ValueError, match="exceeds"):
        summary_features(
            np.ones((1, K_MAX + 1)), np.ones((1, K_MAX + 1, 4)), np.zeros(1, int), k_max=K_MAX
        )


def test_simulated_set_layout_reproducibility_and_round_trip(
    simulated: SimulatedSet, toy_prior: HierarchicalPrior, tmp_path
) -> None:
    assert simulated.inference_variables.shape == (512, n_inference_variables(N_COV))
    assert simulated.context_lengths.min() >= 1
    assert simulated.context_lengths.max() <= K_MAX
    assert len(np.unique(simulated.context_lengths)) == K_MAX
    assert np.isfinite(simulated.summary_variables).all()
    assert set(simulated.as_bayesflow()) == {"summary_variables", "inference_variables"}
    cfg = SimulationConfig(n_sim=512, k_min=1, k_max=K_MAX, burn_in=4)
    again = simulate_set(
        jax.random.PRNGKey(5), toy_prior, ParametricCovariateSampler(duration=K_MAX), cfg
    )
    np.testing.assert_array_equal(again.inference_variables, simulated.inference_variables)
    fixed = simulate_set(
        jax.random.PRNGKey(6),
        toy_prior,
        ParametricCovariateSampler(duration=K_MAX),
        cfg.with_context(3, 16),
    )
    assert fixed.n == 16
    assert np.all(fixed.context_lengths == 3)
    simulated.save(tmp_path / "s.npz")
    np.testing.assert_array_equal(SimulatedSet.load(tmp_path / "s.npz").y_raw, simulated.y_raw)
    with pytest.raises(ValueError, match="windows of length"):
        simulate_set(
            jax.random.PRNGKey(0), toy_prior, ParametricCovariateSampler(duration=K_MAX - 1), cfg
        )


def test_targets_split_round_trip(toy_prior: HierarchicalPrior, key: jax.Array) -> None:
    params, _ = toy_prior.sample(key, 4)
    theta = inference_targets(params, SeriesState(level=jnp.arange(4.0), slope=jnp.ones(4)))
    assert theta.shape == (4, n_inference_variables(N_COV))
    static, state = split_targets(theta)
    assert static.shape == (4, n_inference_variables(N_COV) - 2)
    np.testing.assert_allclose(np.asarray(state.level), np.arange(4.0))
    assert inference_variable_names(N_COV)[-2:] == list(STATE_NAMES)


def test_window_pool_alignment(tiny_panel: Panel, key: jax.Array) -> None:
    pool, dow0 = build_window_pool(tiny_panel, schema.FEATURE_NAMES, window_length=14)
    n_starts = tiny_panel.t_train - 14 + 1
    inputs = tiny_panel.inputs(schema.FEATURE_NAMES)
    series, start = 5, 9
    np.testing.assert_allclose(
        pool[series * n_starts + start], inputs[:, start : start + 14, series].T
    )
    assert dow0[series * n_starts + start] == (tiny_panel.dow0 + start) % 7
    windows = CovariateWindowSampler.from_panel(tiny_panel, schema.FEATURE_NAMES, 14).sample(key, 5)
    assert windows.windows.shape == (5, 14, 1 + N_COV)


def test_forecasts_from_posterior_draws(toy_prior: HierarchicalPrior, key: jax.Array) -> None:
    params, _ = toy_prior.sample(key, 3)
    theta = np.asarray(inference_targets(params, SeriesState(jnp.ones(3), jnp.zeros(3))))
    posterior = draws_to_posterior(np.repeat(theta[:, None, :], 50, axis=1))
    cov = np.zeros((3, 14, 1 + N_COV), dtype=np.float32)
    dow0 = np.zeros(3, dtype=np.int64)
    sold_out, demand = forecast_posterior(key, posterior, cov, dow0)
    pinned, demand_pinned = forecast_posterior(key, posterior, cov, dow0, pin_availability=True)
    assert sold_out.shape == demand.shape == (3, 50, 14)
    assert float(sold_out.min()) >= 0.0
    assert float(pinned.mean()) > float(sold_out.mean())
    # Expected demand does not depend on availability.
    np.testing.assert_allclose(np.asarray(demand), np.asarray(demand_pinned), rtol=1e-5)


def test_estimator_train_save_load_and_ensemble(simulated: SimulatedSet, tmp_path) -> None:
    cfg = EstimatorConfig(
        epochs=1,
        batch_size=64,
        flow_depth=2,
        flow_width=16,
        recurrent_dim=8,
        summary_dim=4,
        filters=8,
        validation_split=0.125,
    )
    estimator = build_estimator(cfg)
    history = train_estimator(estimator, simulated.as_bayesflow(), cfg)
    assert np.isfinite(history["loss"][-1])
    x = simulated.summary_variables[:3]
    draws = sample_posterior(estimator, x, num_samples=5, seed=1)
    assert draws.shape == (3, 5, simulated.inference_variables.shape[1])
    save_estimator(estimator, tmp_path / "e.keras")
    loaded = load_estimator(tmp_path / "e.keras")
    np.testing.assert_allclose(sample_posterior(loaded, x, num_samples=5, seed=1), draws, atol=1e-4)
    pooled = sample_ensemble([estimator, loaded], x, num_samples=7, seed=1)
    assert pooled.shape == (3, 7, draws.shape[-1])
    # The first replicate contributes the first ceil(7 / 2) draws, with seed ``seed + 0``.
    np.testing.assert_allclose(pooled[:, :4], sample_posterior(estimator, x, num_samples=4, seed=1))
