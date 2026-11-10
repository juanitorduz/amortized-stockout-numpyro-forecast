"""The applications layer: daily filter updates, predictions and the decision rules."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from amortized_stockout.applications import decisions
from amortized_stockout.applications.filtering import (
    DrawParams,
    filter_states,
    observation_terms,
    one_step_moments,
    predict_observation,
    simulate_horizon,
    update_states,
)
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.model.kalman import predict_state

DRAWS, SERIES, DAYS, N_COV = 3, 4, 24, 2


@pytest.fixture(scope="module")
def params() -> DrawParams:
    rng = np.random.default_rng(0)

    def arr(x: np.ndarray | float, shape: tuple[int, ...] = (DRAWS, SERIES)) -> jax.Array:
        return jnp.asarray(np.broadcast_to(x, shape), dtype=jnp.float32)

    return DrawParams(
        init_level=arr(rng.normal(1.0, 0.1, (DRAWS, SERIES))),
        drift_scale=arr(0.05),
        phi=arr(0.9),
        tau=arr(0.02),
        b_avail=arr(3.0),
        floor=arr(0.1),
        sigma=arr(0.2),
        seasonal=arr(rng.normal(0.0, 0.1, (DRAWS, SERIES, 7)), (DRAWS, SERIES, 7)),
        b=arr(rng.normal(0.0, 0.1, (DRAWS, SERIES, N_COV)), (DRAWS, SERIES, N_COV)),
    )


@pytest.fixture(scope="module")
def window() -> tuple[jax.Array, jax.Array]:
    """Inputs ``(1 + n_cov, days, series)`` (availability first) and scaled sales."""
    rng = np.random.default_rng(1)
    availability = np.where(rng.random((DAYS, SERIES)) < 0.2, rng.random((DAYS, SERIES)), 1.0)
    covariates = np.concatenate(
        [availability[None], rng.normal(0.0, 1.0, (N_COV, DAYS, SERIES))], axis=0
    )
    y = np.maximum(availability * (1.0 + rng.normal(0.0, 0.2, (DAYS, SERIES))), 0.0)
    return jnp.asarray(covariates, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)


# --- filtering ---


def test_daily_updates_reproduce_the_batch_filter(
    params: DrawParams, window: tuple[jax.Array, jax.Array]
) -> None:
    covariates, y = window
    batch = filter_states(params, covariates, y)
    split = 15
    mean, cov = filter_states(params, covariates[:, :split], y[:split]).last()
    loglik = filter_states(params, covariates[:, :split], y[:split]).loglik
    for t in range(split, DAYS):
        step = update_states(params, mean, cov, covariates[:, t : t + 1], y[t : t + 1], day0=t)
        mean, cov = step.last()
        loglik = loglik + step.loglik
        assert_allclose(mean, batch.mean[:, :, t], atol=1e-4)
        assert_allclose(cov, batch.cov[:, :, t], atol=1e-5)
    # The marginal likelihood factorizes over the update steps.
    assert_allclose(loglik, batch.loglik, rtol=1e-4)


def test_smoother_ends_at_the_filter(
    params: DrawParams, window: tuple[jax.Array, jax.Array]
) -> None:
    covariates, y = window
    filtered = filter_states(params, covariates, y)
    smoothed = filter_states(params, covariates, y, smooth=True)
    assert_allclose(smoothed.mean[:, :, -1], filtered.mean[:, :, -1], atol=1e-5)
    assert_allclose(smoothed.cov[:, :, -1], filtered.cov[:, :, -1], atol=1e-6)
    # Earlier days see the future: never more uncertain than filtered.
    assert (smoothed.cov[..., 0, 0] <= filtered.cov[..., 0, 0] + 1e-6).all()


def test_skipped_days_only_predict_the_state(
    params: DrawParams, window: tuple[jax.Array, jax.Array]
) -> None:
    covariates, y = window
    mean, cov = filter_states(params, covariates[:, :10], y[:10]).last()
    skip = np.ones((1, SERIES), dtype=bool)
    learned = update_states(params, mean, cov, covariates[:, 10:11], 0.0 * y[10:11], day0=10)
    skipped = update_states(
        params, mean, cov, covariates[:, 10:11], 0.0 * y[10:11], day0=10, skip=skip
    )
    predicted, _ = predict_state(mean, cov, params.phi, params.drift_scale, params.tau)
    assert_allclose(skipped.mean[:, :, 0], predicted, atol=1e-4)
    # A zero-sales day pulls the level down only when learned from.
    assert (learned.mean[:, :, 0, 0] < skipped.mean[:, :, 0, 0]).all()


def test_one_step_forecast_is_tomorrows_prediction(
    params: DrawParams, window: tuple[jax.Array, jax.Array]
) -> None:
    covariates, y = window
    path = filter_states(params, covariates, y)
    one_step = one_step_moments(params, path, covariates, day0=0)
    for t in (5, 17):
        mean, cov = path.day(t - 1)
        tomorrow = predict_observation(params, mean, cov, covariates[:, t : t + 1], day0=t)
        assert_allclose(one_step.mean[:, :, t - 1], tomorrow.mean[:, :, 0], rtol=1e-5)
        assert_allclose(one_step.var[:, :, t - 1], tomorrow.var[:, :, 0], rtol=1e-5)
    # One draw: the forecast mean is the median.
    first = DrawParams.from_fit(_as_fit(params), 1)
    single = one_step_moments(first, filter_states(first, covariates, y), covariates, day0=0)
    assert_allclose(single.cdf(single.mean[0]), 0.5, atol=1e-6)


def test_draw_params_round_trip_the_fit_layout(params: DrawParams) -> None:
    again = DrawParams.from_fit(_as_fit(params))
    assert_allclose(again.b, params.b)
    assert_allclose(again.phi, params.phi)
    subset = params.series(np.array([0, 2]))
    assert subset.b.shape == (DRAWS, 2, N_COV)
    assert subset.seasonal.shape == (DRAWS, 2, 7)


def _as_fit(params: DrawParams) -> dict[str, np.ndarray]:
    """A `DrawParams` back in the fit's layout (``b`` covariate-major)."""
    fit = {
        "init_level": params.init_level,
        "drift_scale": params.drift_scale,
        "phi_trend": params.phi,
        "tau_trend": params.tau,
        "b_avail": params.b_avail,
        "floor": params.floor,
        "sigma": params.sigma,
        "seasonal": params.seasonal,
        "b": jnp.swapaxes(params.b, -1, -2),
    }
    return {k: np.asarray(v) for k, v in fit.items()}


def test_demand_forecast_ignores_the_availability_scenario(
    params: DrawParams, window: tuple[jax.Array, jax.Array], key: jax.Array
) -> None:
    covariates, y = window
    mean, cov = filter_states(params, covariates[:, :18], y[:18]).last()
    future = covariates[:, 18:]

    def run(target: str, availability: float | None) -> np.ndarray:
        paths = simulate_horizon(
            key, params, mean, cov, future, day0=18, target=target, availability=availability
        )
        return np.asarray(paths)

    assert run("demand", None).shape == (DRAWS, DAYS - 18, SERIES)
    assert_allclose(run("demand", None), run("demand", 0.2), atol=1e-6)
    # Sales are lower when the shelf is mostly empty.
    assert run("sales", 0.2).mean() < run("sales", 1.0).mean()


def test_observation_terms_scenario_sets_the_factor(
    params: DrawParams, window: tuple[jax.Array, jax.Array]
) -> None:
    covariates, _ = window
    in_stock = observation_terms(params, covariates, day0=0, availability=1.0)
    assert_allclose(in_stock.factor, 1.0, atol=1e-6)
    realized = observation_terms(params, covariates, day0=0)
    assert (realized.factor <= 1.0 + 1e-6).all()
    assert_allclose(realized.offset, in_stock.offset)


# --- decisions ---


def test_newsvendor_ordering() -> None:
    assert decisions.critical_ratio(1.0, 0.5) == pytest.approx(2.0 / 3.0)
    samples = np.arange(100, dtype=float)[:, None, None] * np.ones((1, 2, 3))
    orders = decisions.order_quantities(samples, 0.5)
    assert_allclose(orders, 49.5)
    outcome = decisions.order_outcome(np.full((2, 3), 10.0), np.array([[8.0, 10, 13]] * 2))
    assert outcome.lost.sum() == pytest.approx(6.0)
    assert outcome.waste.sum() == pytest.approx(4.0)
    assert outcome.cost(1.0, 0.5) == pytest.approx(8.0)
    assert outcome.fill_rate == pytest.approx(1.0 - 6.0 / 62.0)
    table = decisions.ordering_table({"a": samples}, np.full((2, 3), 50.0), underage=1, overage=0.5)
    assert table["service level"][0] == pytest.approx(2.0 / 3.0)


def test_lost_sales_counts_stockout_days_only() -> None:
    sales = np.array([[10.0, 4.0], [2.0, 4.0], [10.0, 0.0]])
    availability = np.array([[1.0, 1.0], [0.5, 1.0], [1.0, 0.0]])
    demand = np.array([[10.0, 4.0], [12.0, 4.0], [10.0, 4.0]])
    truth = decisions.true_lost_sales(demand, sales, availability)
    assert_allclose(truth, [10.0, 4.0])
    assert_allclose(decisions.lost_sales(demand.T[None], sales, availability)[0], truth)
    # Heuristic: in-stock mean (10, 4) times the share of the day out of stock.
    assert_allclose(decisions.naive_lost_sales(sales, availability), [5.0, 4.0])


def test_phantom_injection_and_alert_summary() -> None:
    rng = np.random.default_rng(0)
    days, series = 30, 12
    sales = rng.poisson(5.0, (days, series)).astype(float) + 2.0
    availability = np.ones((days, series))
    availability[25:, 0] = 0.3
    injection = decisions.inject_phantom_inventory(
        sales, availability, start=20, n_series=5, rng=np.random.default_rng(1)
    )
    assert injection.mask.sum() == 10
    assert injection.first_day.sum() == 5
    assert (injection.sales[injection.mask] == 0).all()
    assert not injection.mask[:21].any()
    assert (availability[injection.mask] >= decisions.IN_STOCK).all()
    assert (injection.mask | ~injection.first_day).all()
    summary = decisions.alert_summary(injection.mask, injection, availability, days=slice(20, None))
    rates = dict(zip(summary["days"], summary["alert rate"], strict=True))
    assert rates["phantom inventory, first day"] == 1.0
    assert rates["normal in-stock days"] == 0.0
    drop = decisions.zero_sales_rule(injection.sales, sales[:20])
    assert drop[injection.mask].all()


def test_availability_value_is_the_in_stock_gain() -> None:
    realized = np.ones((2, 5, 3))
    in_stock = realized + np.array([0.0, 1.0, 2.0])
    assert_allclose(decisions.availability_value(realized, in_stock), [[0, 5, 10]] * 2)


# --- end to end ---


def test_prior_overrides_keep_the_link(tiny_panel: Panel) -> None:
    from amortized_stockout.model.panel_model import make_panel_model

    store = jnp.asarray(tiny_panel.store_index, dtype=jnp.int32)
    with pytest.raises(ValueError, match="link"):
        make_panel_model(
            store,
            tiny_panel.n_stores,
            tiny_panel.n_series,
            4,
            priors={"b_avail": (0.0, 1.0, "identity")},
        )


@pytest.mark.slow
def test_analysis_runs_on_a_smoke_study(tiny_panel: Panel, tmp_path: Path) -> None:
    from amortized_stockout.applications import report
    from amortized_stockout.applications.analysis import Analysis
    from amortized_stockout.applications.study import FITS, SMOKE_STUDY, Study, fit_study

    # Two runs into one directory: the study is the union of the fits.
    first = fit_study(tmp_path, tiny_panel, schema.PANEL_FEATURE_NAMES, SMOKE_STUDY, fits=FITS[:2])
    fit_study(tmp_path, tiny_panel, schema.PANEL_FEATURE_NAMES, SMOKE_STUDY, fits=FITS[2:])
    loaded = Study.load(tmp_path, tiny_panel)
    assert tuple(loaded.fits) == FITS
    assert_allclose(loaded.fits["kalman"].losses, first.fits["kalman"].losses)
    # Only the example-prior fit keeps the example's curvature prior.
    assert SMOKE_STUDY.priors_for("kalman_example_prior") is None
    assert SMOKE_STUDY.priors_for("kalman") == SMOKE_STUDY.priors
    analysis = Analysis(loaded, draws=5)
    assert report.fit_comparison(loaded).height == 4
    assert report.ordering(analysis).height == 4
    assert report.lost_sales(analysis).height == 3
    assert report.availability_prior(analysis).height == 2
    assert report.alerts(analysis).height == 4
    curves = analysis.availability_curves
    assert_allclose(curves["kalman"][:, -1], 1.0, atol=1e-5)
    check = analysis.daily_update_check(3)
    assert check["max |mean difference|"] < 1e-3
