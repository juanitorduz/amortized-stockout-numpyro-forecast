"""Scores, baselines, the cold-start data and methods, recovery, and the configuration."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from amortized_stockout.amortized.dataset import SimulationConfig, n_inference_variables
from amortized_stockout.config import FINAL, PRESETS, SMOKE, Config
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.data.synthetic import SyntheticConfig, generate_synthetic
from amortized_stockout.evaluation import baselines, metrics, scoring
from amortized_stockout.evaluation.coldstart import (
    Forecast,
    baseline_forecasts,
    day0_forecast,
    forecasts_from_theta,
    make_coldstart_data,
    reference_forecast,
    sibling_counts,
    sibling_forecast,
)
from amortized_stockout.evaluation.recovery import amortizer_recovery, recovery_summary
from amortized_stockout.evaluation.sbc import add_derived
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.observation import BASAL_NOISE
from amortized_stockout.model.reference_vi import ReferenceConfig
from amortized_stockout.model.series import seasonal_to_free

# --- metrics and baselines ---


def test_metrics_crps_and_coverage() -> None:
    truth = np.zeros((2, 3))
    samples = np.zeros((2, 50, 3))
    np.testing.assert_allclose(metrics.crps(samples, truth), 0.0)
    np.testing.assert_allclose(metrics.coverage(samples, truth), 1.0)
    # A point mass at distance d scores CRPS = d.
    np.testing.assert_allclose(metrics.crps(samples + 2.0, truth), 2.0)
    np.testing.assert_allclose(metrics.coverage(samples + 2.0, truth), 0.0)
    with pytest.raises(ValueError, match="alpha"):
        metrics.coverage(samples, truth, alpha=1.5)


def test_crps_prefers_the_calibrated_forecast(rng: np.random.Generator) -> None:
    truth = rng.normal(size=(50, 4))
    calibrated = rng.normal(size=(50, 400, 4))
    overconfident = 0.1 * rng.normal(size=(50, 400, 4))
    assert metrics.crps(calibrated, truth).mean() < metrics.crps(overconfident, truth).mean()


def test_seasonal_naive_baselines(rng: np.random.Generator) -> None:
    history = np.tile(np.arange(7.0), 2)[None, :] + 1.0  # an exact weekly pattern
    samples = baselines.seasonal_naive_samples(history, 7, n_samples=5, rng=rng)
    np.testing.assert_allclose(samples[0, 0], np.arange(7.0) + 1.0)  # zero residuals
    short = baselines.seasonal_naive_samples(history[:, :3], 9, n_samples=2, rng=rng)
    assert short.shape == (1, 2, 9)
    adjusted = baselines.availability_adjusted_seasonal_naive_samples(
        history, np.ones((1, 14)), np.full((1, 7), 0.5), n_samples=3, rng=rng
    )
    np.testing.assert_allclose(adjusted[0, 0], 0.5 * (np.arange(7.0) + 1.0))


def test_store_sibling_samples_use_the_store_and_the_weekday(rng: np.random.Generator) -> None:
    weekday = np.arange(14) % 7
    train_sales = np.stack([weekday + 0.0, weekday + 100.0, weekday + 1000.0])
    train_stores = np.array([1, 1, 2])
    out = baselines.store_sibling_samples(
        train_sales,
        train_stores,
        0,
        np.array([1, 9]),
        np.array([3, 3]),
        2,
        n_samples=200,
        rng=rng,
    )
    assert out.shape == (2, 200, 2)
    assert set(np.unique(out[0, :, 0])) == {3.0, 103.0}  # store 1, Thursday
    assert set(np.unique(out[0, :, 1])) == {4.0, 104.0}  # store 1, Friday
    assert set(np.unique(out[1, :, 0])) == {3.0, 103.0, 1003.0}  # a new store: every series


# --- daily scores ---


def make_scores(
    name: str, shift: float, y: np.ndarray, rng: np.random.Generator
) -> scoring.DailyScores:
    samples = y[:, None, :] + shift + 0.1 * rng.normal(size=(y.shape[0], 200, y.shape[1]))
    return scoring.DailyScores.from_samples(
        name, [f"s{i}" for i in range(y.shape[0])], samples, y, demand=samples, demand_test=y
    )


def test_daily_scores_aggregate_consistently(rng: np.random.Generator) -> None:
    y = rng.uniform(2, 6, (6, 5))
    scale = np.array([0.5, 2.0, 2.0, 3.0, 4.0, 5.0])
    good = make_scores("good", 0.0, y, rng)
    bad = make_scores("bad", 1.0, y, rng)
    rows = scoring.per_series(bad, y, scale)
    np.testing.assert_allclose(rows["crps_scaled"], bad.crps.mean(1) / np.maximum(scale, 1.0))
    assert rows["coverage"].max() == 0.0
    strata = {"all": np.ones(6, bool), "first": np.arange(6) < 2, "none": np.zeros(6, bool)}
    table = scoring.summarize(good, y, scale, strata)
    assert table["stratum"].to_list() == ["all", "first"]
    assert table["n_series"].to_list() == [6, 2]
    assert table["coverage"][0] > 0.8


def test_paired_bootstrap_signs_and_day_masks(rng: np.random.Generator) -> None:
    y = rng.uniform(2, 6, (40, 7))
    scale = np.full(40, 3.0)
    good, bad = make_scores("good", 0.0, y, rng), make_scores("bad", 1.0, y, rng)
    row = scoring.paired_bootstrap(good, bad, scale, n_boot=300, rng=rng)
    assert row is not None
    assert row.ci_high < 0.0
    assert row.share_series_better == 1.0
    same = scoring.paired_bootstrap(good, good, scale, n_boot=50, rng=rng)
    assert same is not None
    assert same.mean_diff == 0.0
    # Restricted to some days, the point estimate is the by-availability difference.
    availability = rng.uniform(0, 1, (40, 7))
    days = availability < 0.5
    masked = scoring.paired_bootstrap(good, bad, scale, days=days, n_boot=50, rng=rng)
    table_good = scoring.by_availability(good, y, availability, scale)
    table_bad = scoring.by_availability(bad, y, availability, scale)
    severe = pl.col("availability") == "severe stockout"
    expected = (
        table_good.filter(severe)["crps_scaled"][0] - table_bad.filter(severe)["crps_scaled"][0]
    )
    assert masked is not None
    assert masked.mean_diff == pytest.approx(expected, rel=1e-9)
    other = scoring.DailyScores.from_samples("x", ["a"] * 40, np.zeros((40, 5, 7)), y)
    with pytest.raises(ValueError, match="different series"):
        scoring.paired_bootstrap(good, other, scale, rng=rng)
    no_demand = scoring.DailyScores.from_samples("nd", good.series_ids, np.zeros((40, 5, 7)), y)
    assert scoring.paired_bootstrap(good, no_demand, scale, target="demand", rng=rng) is None


def test_scores_save_load_round_trip(rng: np.random.Generator, tmp_path) -> None:
    y = rng.uniform(2, 6, (3, 4))
    with_demand = make_scores("a", 0.0, y, rng)
    without = scoring.DailyScores.from_samples("b", ["s0", "s1", "s2"], np.ones((3, 9, 4)), y)
    scoring.save_scores(tmp_path / "s.npz", {"x/k7/a": with_demand, "x/k7/b": without})
    loaded = scoring.load_scores(tmp_path / "s.npz")
    assert loaded["x/k7/a"].series_ids == with_demand.series_ids
    np.testing.assert_allclose(loaded["x/k7/a"].crps, with_demand.crps, rtol=1e-6)
    assert loaded["x/k7/b"].crps_demand is None
    assert loaded["x/k7/b"].renamed("c").method == "c"


# --- the cold-start data and methods ---


def test_coldstart_windows(tiny_panel: Panel) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, 14)
    sales = tiny_panel.values(schema.COL_SALES).T
    np.testing.assert_allclose(data.y_context, sales[:, 16:30], rtol=1e-6)
    np.testing.assert_allclose(data.y_test, sales[:, 30:], rtol=1e-6)
    assert data.first_day == 16
    assert np.all(data.dow0_context == (tiny_panel.dow0 + 16) % 7)
    assert np.all(data.dow_origin == (tiny_panel.dow0 + 29) % 7)
    assert np.all(data.dow0_test == (tiny_panel.dow0 + 30) % 7)
    assert data.demand_origin is not None
    assert next(iter(data.strata())) == "all"
    day0 = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, 0)
    assert day0.y_context.shape == (tiny_panel.n_series, 0)
    assert not day0.stockout_in_context.any()
    assert day0.first_day == tiny_panel.t_train
    with pytest.raises(ValueError, match="context_length"):
        make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, 99)


def test_methods_produce_scorable_forecasts(
    tiny_panel: Panel, toy_prior: HierarchicalPrior, key: jax.Array, rng: np.random.Generator
) -> None:
    data = make_coldstart_data(tiny_panel, schema.FEATURE_NAMES, 7)
    shape = (tiny_panel.n_series, 20, tiny_panel.horizon)
    reference = reference_forecast(
        toy_prior, data, ReferenceConfig(svi_steps=30, num_draws=20), name="ref", key=key
    )
    assert reference.sales.shape == shape
    assert reference.theta is not None
    assert reference.theta.shape == (*shape[:2], n_inference_variables(len(schema.FEATURE_NAMES)))
    day0 = day0_forecast(toy_prior, data, name="d0", n_samples=20, key=key)
    assert day0.demand is not None
    assert day0.sales.shape == day0.demand.shape == shape
    forecasts: list[Forecast] = [
        reference,
        day0,
        *baseline_forecasts(data, n_samples=20, rng=rng),
        sibling_forecast(tiny_panel, data, name="sib", n_samples=20, rng=rng),
    ]
    for f in forecasts:
        scores = f.scores(data)
        assert scores.crps.shape == (tiny_panel.n_series, tiny_panel.horizon)
        assert np.isfinite(scores.crps).all()
        assert (scores.crps_demand is not None) == (f.demand is not None)
    # Sales and demand of one draw share the latent path: with full availability and
    # negligible noise they coincide.
    theta = np.array(reference.theta)
    theta[..., 6] = -12.0  # log_sigma
    full = replace(
        data,
        cov_test=np.concatenate([np.ones_like(data.cov_test[..., :1]), data.cov_test[..., 1:]], -1),
    )
    sales, demand = forecasts_from_theta(key, theta, full)
    # Only the basal noise (sd BASAL_NOISE on the scaled axis) separates them.
    assert np.all(np.abs(sales - demand) <= 6 * BASAL_NOISE * np.exp(theta[..., :1]) + 1e-3)
    assert sibling_counts(tiny_panel, data).min() >= 1


def test_amortizer_recovery_of_a_perfect_posterior() -> None:
    frame, truth = generate_synthetic(SyntheticConfig(n_series=30, n_stores=5, duration=20, seed=2))
    ids = truth[schema.COL_UNIQUE_ID].to_list()
    rng = np.random.default_rng(0)
    n, n_samples = len(ids), 40
    scale = truth["scale"].to_numpy()
    seasonal = np.stack([truth[f"seasonal_{d}"].to_numpy() for d in range(7)], 1)
    b = np.stack([truth[f"b_{name}"].to_numpy() for name in schema.FEATURE_NAMES], 1)
    level = rng.uniform(0.8, 1.2, n)
    cov_origin = np.concatenate([np.ones((n, 1)), rng.uniform(0, 1, (n, 3))], axis=1)
    dow_origin = rng.integers(0, 7, n)
    demand_origin = scale * (
        level + seasonal[np.arange(n), dow_origin] + (b * cov_origin[:, 1:]).sum(1)
    )
    phi = truth["phi_trend"].to_numpy()
    free = np.asarray(seasonal_to_free(jnp.asarray(seasonal)))
    theta = np.concatenate(
        [
            np.log(scale)[:, None],
            np.zeros((n, 1)),  # log_drift_scale
            np.log(phi / (1 - phi))[:, None],
            np.zeros((n, 4)),  # log_tau_trend, log_b_avail, logit_floor, log_sigma
            free,
            b,
            level[:, None],
            np.zeros((n, 1)),
        ],
        axis=1,
    )
    draws = np.repeat(theta[:, None, :], n_samples, axis=1) + 1e-4 * rng.normal(
        size=(n, n_samples, theta.shape[1])
    )
    table = amortizer_recovery(
        draws.astype(np.float32),
        ids,
        np.full(n, 5.0),
        demand_origin,
        cov_origin,
        dow_origin,
        truth,
        schema.FEATURE_NAMES,
    )
    rows = {r["parameter"]: r for r in table.iter_rows(named=True)}
    for name in ("log_demand_origin", "phi_trend", "seasonal_amplitude_units"):
        assert rows[name]["correlation"] == pytest.approx(1.0, abs=1e-3), name
        assert rows[name]["slope"] == pytest.approx(1.0, abs=1e-2), name
    assert frame.height == 30 * 20


def test_recovery_summary_and_derived_quantity() -> None:
    truth = np.linspace(0, 1, 50)
    row = recovery_summary(truth, truth.copy(), np.full(50, 0.1), "x")
    assert row.slope == pytest.approx(1.0)
    assert row.coverage_90 == 1.0
    names = ["log_scale", "x", "level_last"]
    draws = np.array([[[1.0, 0.0, np.e]]])
    d, t, n = add_derived(draws, np.array([[0.0, 0.0, 1.0]]), names)
    assert n[-1] == "log_demand_last"
    assert d[0, 0, -1] == pytest.approx(2.0)
    assert t[0, -1] == pytest.approx(0.0)


# --- configuration ---


def test_presets_are_consistent_and_misconfigurations_fail() -> None:
    assert set(PRESETS) == {"final", "smoke"}
    for cfg in (FINAL, SMOKE):
        assert cfg.simulation.burn_in == cfg.t_train - cfg.k_max
        assert cfg.headline_context in cfg.eval_contexts
        assert cfg.covariate_index == [cfg.panel_feature_names.index(n) for n in cfg.feature_names]
    with pytest.raises(ValueError, match="forecast origin"):
        Config(simulation=SimulationConfig(burn_in=10))
    with pytest.raises(ValueError, match="eval_contexts"):
        Config(eval_contexts=(7, 56))
    with pytest.raises(ValueError, match="headline_context"):
        Config(headline_context=21)
