"""Tests for the benchmark forecasters and their quantile frames."""

import sys
from collections.abc import Callable
from datetime import date, timedelta
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pandera.errors
import polars as pl
import pytest
from conftest import FIRST_DAY
from scipy.stats import norm

from src.benchmarks import (
    MAX_LAG,
    add_input_leads_and_lags,
    check_ahead_covers_warm_series,
    check_sales_ahead_are_hidden,
    chronos_quantiles,
    fit_lightgbm,
    interleave_cold_and_warm_series,
    lightgbm_crossed_share,
    lightgbm_quantiles,
    lightgbm_raw_quantiles,
    lightgbm_training_rows,
    load_chronos,
    population_quantiles,
    sort_and_validate_forecast,
    statsforecast_models,
    statsforecast_quantiles,
)
from src.data import (
    PLAN_WINDOW,
    context_window,
    forecast_window,
    inputs_ahead,
)
from src.names import COVARIATES, QUANTILE_COLUMNS, QUANTILES, ChronosLocation
from src.schemas import PanelSchema
from src.types import Information, LightGBMFit

LATE_ORIGIN = FIRST_DAY + timedelta(days=45)


def _make_panel(sales: np.ndarray, availability: np.ndarray, n_cold: int) -> pl.DataFrame:
    """Build a panel from ``(series, days)`` arrays; the first ``n_cold`` series are cold."""
    n_series, n_days = sales.shape
    series = np.repeat(np.arange(n_series), n_days)
    days = np.tile(np.arange(n_days), n_series)
    frame = pl.DataFrame(
        {
            "unique_id": [f"s{i:02d}" for i in series],
            "ds": [FIRST_DAY + timedelta(days=int(t)) for t in days],
            "store_id": series,
            "product_id": np.zeros_like(series),
            "split": np.where(series < n_cold, "cold", "warm"),
            "y": sales.reshape(-1).astype(np.float64),
            "availability": availability.reshape(-1).astype(np.float64),
            "discount_magnitude": 0.0,
            "activity_flag": 0.0,
            "holiday_flag": 0.0,
            "post_launch": 0.0,
        }
    )
    return PanelSchema.validate(frame)


@pytest.fixture
def stockout_panel() -> pl.DataFrame:
    """12 series over 60 days whose sales are their level times the availability of the day."""
    rng = np.random.default_rng(0)
    availability = rng.uniform(0.2, 1.0, size=(12, 60))
    level = 10.0 * (1 + np.arange(12) % 4)
    return _make_panel(level[:, None] * availability, availability, n_cold=2)


def _windows(
    panel: pl.DataFrame, origin: date, k: int, horizon: int
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the warm history, the cold context and the inputs of the cold forecast days."""
    cold = panel.filter(pl.col("split") == "cold")
    context = context_window(cold, origin, k)
    ahead = inputs_ahead(context, forecast_window(cold, origin, horizon), "realized", 1.0)
    train = panel.filter(pl.col("split") == "warm", pl.col("ds") < origin)
    return train, context, ahead


def _warm_ahead(
    panel: pl.DataFrame, origin: date, horizon: int, information: Information = "realized"
) -> pl.DataFrame:
    """Return the inputs of the forecast days of the warm series."""
    warm = panel.filter(pl.col("split") == "warm")
    context = context_window(warm, origin, PLAN_WINDOW)
    return inputs_ahead(context, forecast_window(warm, origin, horizon), information, 1.0)


class StubForecaster:
    """Stands in for a fitted ``MLForecast``: predicts the rows it was built with."""

    def __init__(self, rows: pl.DataFrame, horizon: int):
        self.rows = rows
        self.ts = SimpleNamespace(max_horizon=horizon)

    def predict(self, **_: Any) -> pl.DataFrame:
        return self.rows


class StubPipeline:
    """Stands in for ``Chronos2Pipeline``: records each call and returns its output format."""

    def __init__(self, quantile_value: Callable[[float], float] = lambda level: 10.0 * level):
        self.quantile_value = quantile_value
        self.calls: list[dict[str, Any]] = []

    def predict_df(
        self,
        df: pd.DataFrame,
        *,
        future_df: pd.DataFrame | None,
        prediction_length: int,
        quantile_levels: list[float],
        id_column: str,
        timestamp_column: str,
        target: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self.calls.append({"df": df, "future_df": future_df, **kwargs})
        last_day = df.groupby(id_column, sort=False)[timestamp_column].max()
        steps = np.tile(np.arange(1, prediction_length + 1), len(last_day))
        result = pd.DataFrame(
            {
                id_column: np.repeat(last_day.index.to_numpy(), prediction_length),
                timestamp_column: np.repeat(last_day.to_numpy(), prediction_length)
                + pd.to_timedelta(steps, unit="D"),
                "target_name": target,
                "predictions": np.float32(self.quantile_value(0.5)),
            }
        )
        for level in quantile_levels:
            result[str(level)] = np.float32(self.quantile_value(level))
        return result


def test_check_ahead_rejects_a_single_known_sale() -> None:
    check_sales_ahead_are_hidden(pl.DataFrame({"y": [None, None]}, schema={"y": pl.Float64}))
    with pytest.raises(ValueError, match="must not hold sales"):
        check_sales_ahead_are_hidden(pl.DataFrame({"y": [None, 3.0]}))


def test_check_same_series_rejects_an_additional_series() -> None:
    train = pl.DataFrame({"unique_id": ["a", "a", "b"]})
    check_ahead_covers_warm_series(train, pl.DataFrame({"unique_id": ["b", "a"]}))
    with pytest.raises(ValueError, match="must cover the series of train, and no other"):
        check_ahead_covers_warm_series(train, pl.DataFrame({"unique_id": ["a", "b", "c"]}))


def test_validated_sorts_the_rows_and_rejects_crossing_quantiles() -> None:
    rows = pl.DataFrame({"unique_id": ["b", "a"], "ds": FIRST_DAY, "method": "m"})
    forecast = rows.with_columns(
        pl.lit(level).alias(f"q{100 * level:02.0f}") for level in QUANTILES
    )
    assert sort_and_validate_forecast(forecast)["unique_id"].to_list() == ["a", "b"]
    with pytest.raises(pandera.errors.SchemaError):
        sort_and_validate_forecast(forecast.with_columns(q05=pl.lit(99.0)))


@pytest.mark.parametrize(("k", "season_length"), [(13, 1), (14, 7)])
def test_local_models_have_a_weekly_season_from_two_weeks_on(k: int, season_length: int) -> None:
    models = statsforecast_models(k)
    assert models["AutoETS"].season_length == season_length
    assert models["AutoTheta"].season_length == season_length


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (2, set()),
        (3, {"Naive", "HistoricAverage"}),
        (7, {"Naive", "HistoricAverage", "AutoETS", "AutoTheta"}),
        (14, {"Naive", "HistoricAverage", "AutoETS", "AutoTheta", "SeasonalNaive"}),
    ],
)
def test_statsforecast_model_set_depends_on_the_context_length(
    panel: pl.DataFrame, origin: date, k: int, expected: set[str]
) -> None:
    forecast = statsforecast_quantiles(context_window(panel, origin, k), 5, n_jobs=1)
    assert set(forecast["method"].unique()) == expected
    assert forecast.height == len(expected) * panel["unique_id"].n_unique() * 5


def test_statsforecast_interval_bounds_land_on_their_quantile_levels(
    panel: pl.DataFrame, origin: date
) -> None:
    """The Naive intervals are Normal around the last sale, so each level has a known place."""
    context = context_window(panel, origin, 7)
    naive = statsforecast_quantiles(context, 5, n_jobs=1).filter(pl.col("method") == "Naive")
    last_sale = context.filter(pl.col("ds") == origin - timedelta(days=1)).select("unique_id", "y")
    naive = naive.join(last_sale, on="unique_id")
    assert naive["q50"].to_list() == pytest.approx(naive["y"].to_list())
    half_width = (naive["q95"] - naive["q50"]).to_numpy()
    assert (half_width > 0).all()
    for level, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True):
        offset = (naive[column] - naive["q50"]).to_numpy()
        np.testing.assert_allclose(
            offset, half_width * norm.ppf(level) / norm.ppf(0.95), rtol=1e-4, atol=1e-6
        )


def test_statsforecast_constant_series_has_a_constant_median(
    panel: pl.DataFrame, origin: date
) -> None:
    constant = pl.when(pl.col("unique_id") == "103::8").then(5.0).otherwise(pl.col("y"))
    context = context_window(panel.with_columns(constant.alias("y")), origin, 14)
    forecast = statsforecast_quantiles(context, 5, n_jobs=1)
    medians = forecast.filter(pl.col("unique_id") == "103::8")["q50"]
    assert medians.len() == 5 * 5
    assert medians.to_list() == pytest.approx([5.0] * 25)


def test_statsforecast_refuses_a_model_whose_interval_has_no_width_on_any_row(
    panel: pl.DataFrame, origin: date
) -> None:
    context = context_window(panel.with_columns(pl.lit(5.0).alias("y")), origin, 3)
    with pytest.raises(ValueError, match="Naive returned no interval with a width from 3 context"):
        statsforecast_quantiles(context, 5, n_jobs=1)


def test_statsforecast_refuses_a_model_with_a_missing_value_and_names_the_series(
    panel: pl.DataFrame, origin: date
) -> None:
    last_day = (pl.col("unique_id") == "103::8") & (pl.col("ds") == origin - timedelta(days=1))
    unknown = pl.when(last_day).then(float("nan")).otherwise(pl.col("y"))
    context = context_window(panel.with_columns(unknown.alias("y")), origin, 3)
    with pytest.raises(ValueError, match=r"Naive returned 5 forecast rows .* \['103::8'\]"):
        statsforecast_quantiles(context, 5, n_jobs=1)


def _fit(
    panel: pl.DataFrame, k: int, information: Information = "realized", horizon: int = 10
) -> LightGBMFit | None:
    """Fit on the warm series of a panel whose origin is `LATE_ORIGIN`."""
    train = panel.filter(pl.col("split") == "warm", pl.col("ds") < LATE_ORIGIN)
    ahead = _warm_ahead(panel, LATE_ORIGIN, horizon, information)
    return fit_lightgbm(train, ahead, k=k, information=information, n_estimators=30, n_jobs=1)


def test_lightgbm_forecast_of_day_10_reads_the_input_of_day_10(
    stockout_panel: pl.DataFrame,
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    day_10 = pl.col("ds") == LATE_ORIGIN + timedelta(days=9)
    model = _fit(stockout_panel, 7)
    medians = {}
    for availability in (0.2, 1.0):
        changed = ahead.with_columns(
            pl.when(day_10)
            .then(availability)
            .otherwise(pl.col("availability"))
            .alias("availability")
        )
        forecast = lightgbm_quantiles(model, context, changed)
        medians[availability] = forecast.filter(day_10)["q50"].to_numpy()
    assert (medians[1.0] > 1.5 * medians[0.2]).all()


def test_lightgbm_forecast_of_a_day_reads_the_availability_of_no_other_forecast_day(
    stockout_panel: pl.DataFrame,
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    day_10 = pl.col("ds") == LATE_ORIGIN + timedelta(days=9)
    model = _fit(stockout_panel, 7)
    full_on_the_other_days = ahead.with_columns(
        pl.when(day_10).then(pl.col("availability")).otherwise(1.0).alias("availability")
    )
    forecasts = [
        lightgbm_quantiles(model, context, inputs).filter(day_10).sort("unique_id")
        for inputs in (ahead, full_on_the_other_days)
    ]
    assert forecasts[0].equals(forecasts[1])


def test_lightgbm_forecast_reads_the_availability_of_the_context(
    stockout_panel: pl.DataFrame,
) -> None:
    """The same sales at half the availability mean a level twice as high."""
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    model = _fit(stockout_panel, 7)
    scarce = context.with_columns((pl.col("availability") / 2).alias("availability"))
    reference = lightgbm_quantiles(model, context, ahead).sort("unique_id", "ds")
    changed = lightgbm_quantiles(model, scarce, ahead).sort("unique_id", "ds")
    assert np.mean(changed["q50"].to_numpy() > reference["q50"].to_numpy()) > 0.9


def test_planned_training_rows_read_the_mean_availability_of_the_days_before() -> None:
    availability = np.array([[1.0, 0.5, 0.0, 1.0, 0.5, 1.0]])
    panel = _make_panel(np.ones((1, 6)), availability, n_cold=0)
    planned = add_input_leads_and_lags(panel, horizon=2, k=2, plan_days=2)
    recorded = add_input_leads_and_lags(panel, horizon=2, k=2)

    for column in ("availability_lead0", "availability_lead1"):
        assert planned[column].to_list() == [None, 1.0, 0.75, 0.25, 0.5, 0.75]
    assert recorded["availability_lead1"].to_list() == [0.5, 0.0, 1.0, 0.5, 1.0, None]
    assert recorded["availability_lag2"].to_list() == [None, None, 1.0, 0.5, 0.0, 1.0]
    assert recorded["availability_mean"].to_list() == [None, 1.0, 0.75, 0.25, 0.5, 0.75]
    assert "availability_lag3" not in recorded.columns
    other = [name for name in planned.columns if not name.startswith("availability")]
    assert planned.select(other).equals(recorded.select(other))


def test_planned_training_rows_of_a_long_context_read_the_plan_of_the_last_week() -> None:
    """One warm series whose availability is 0.2 for 21 days and 1.0 afterwards."""
    availability = np.concatenate([np.full(21, 0.2), np.ones(19)])[None, :]
    panel = _make_panel(np.ones((1, 40)), availability, n_cold=0)
    origin = FIRST_DAY + timedelta(days=30)
    ahead = _warm_ahead(panel, origin, 5, "planned")
    rows = lightgbm_training_rows(
        panel.filter(pl.col("ds") < origin), ahead, k=28, information="planned"
    ).sort("ds")

    assert rows.height == 30
    for column in ("availability_lead0", "availability_lead4"):
        plan = rows[column].to_list()
        assert plan[21] == pytest.approx(0.2)
        assert plan[25] == pytest.approx((3 * 0.2 + 4 * 1.0) / 7)
        assert plan[29] == pytest.approx(1.0)

    assert rows["availability_mean"][29] == pytest.approx((20 * 0.2 + 8 * 1.0) / 28)


def test_the_last_training_rows_read_the_inputs_of_the_forecast_days(
    stockout_panel: pl.DataFrame,
) -> None:
    train = stockout_panel.filter(pl.col("split") == "warm", pl.col("ds") < LATE_ORIGIN)
    ahead = _warm_ahead(stockout_panel, LATE_ORIGIN, 10)
    rows = lightgbm_training_rows(train, ahead, k=7, information="realized")
    last_row = rows.filter(pl.col("ds") == LATE_ORIGIN - timedelta(days=1)).sort("unique_id")
    day_9 = ahead.filter(pl.col("ds") == LATE_ORIGIN + timedelta(days=8)).sort("unique_id")

    assert last_row["availability_lead9"].to_list() == day_9["availability"].to_list()
    assert rows.select(pl.col("^.*_lead.*$")).null_count().sum_horizontal().item() == 0
    assert rows.select("unique_id", "ds", "y").equals(
        train.sort("unique_id", "ds").select("unique_id", "ds", "y")
    )


def test_the_training_rows_need_the_inputs_ahead_of_the_series_they_train_on(
    stockout_panel: pl.DataFrame,
) -> None:
    train, _, cold_ahead = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    with pytest.raises(ValueError, match="must cover the series of train"):
        lightgbm_training_rows(train, cold_ahead, k=7, information="realized")

    warm = stockout_panel.filter(pl.col("split") == "warm")
    with pytest.raises(ValueError, match="train must end before the first day of ahead"):
        lightgbm_training_rows(
            warm.filter(pl.col("ds") <= LATE_ORIGIN),
            _warm_ahead(stockout_panel, LATE_ORIGIN, 10),
            k=7,
            information="realized",
        )


def test_the_crossed_share_counts_the_rows_that_sorting_changes(
    panel: pl.DataFrame, origin: date
) -> None:
    """Four forecast rows: in the second the 20% and 25% quantiles are swapped, in the third equal."""
    _, context, ahead = _windows(panel, origin, 3, 2)
    predicted = np.tile(10.0 * np.asarray(QUANTILES), (4, 1))
    predicted[1, [3, 4]] = predicted[1, [4, 3]]
    predicted[2, 4] = predicted[2, 3]
    in_order = np.sort(predicted, axis=1)
    rows = ahead.select("unique_id", "ds").with_columns(
        [pl.Series(name, predicted[:, i]) for i, name in enumerate(QUANTILE_COLUMNS)]
    )
    model = LightGBMFit(forecaster=StubForecaster(rows, horizon=2), context_days=3)

    assert lightgbm_crossed_share(model, context, ahead) == 0.25
    sorted_rows = lightgbm_quantiles(model, context, ahead).select(QUANTILE_COLUMNS).to_numpy()
    np.testing.assert_allclose(sorted_rows, in_order)


def test_lightgbm_trained_on_the_plan_differs_from_the_one_trained_on_the_record(
    stockout_panel: pl.DataFrame,
) -> None:
    _, context, _ = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    future = forecast_window(stockout_panel.filter(pl.col("split") == "cold"), LATE_ORIGIN, 10)
    ahead = inputs_ahead(context, future, "planned", 1.0)
    forecasts = [
        lightgbm_quantiles(_fit(stockout_panel, 7, information), context, ahead)
        for information in ("planned", "realized")
    ]
    difference = (forecasts[0]["q50"] - forecasts[1]["q50"]).abs().to_numpy()
    assert np.mean(difference > 1e-6) > 0.5


def test_lightgbm_forecast_from_28_days_reads_the_sales_older_than_a_week(
    stockout_panel: pl.DataFrame,
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 28, 10)
    older = pl.col("ds") < LATE_ORIGIN - timedelta(days=MAX_LAG)
    boosted = pl.when(older).then(10 * pl.col("y")).otherwise(pl.col("y")).alias("y")
    model = _fit(stockout_panel, 28)
    reference = lightgbm_quantiles(model, context, ahead)
    changed = lightgbm_quantiles(model, context.with_columns(boosted), ahead)
    assert not changed.equals(reference)


def test_lightgbm_forecast_follows_the_level_of_the_context(
    stockout_panel: pl.DataFrame,
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 7, 10)
    boosted = pl.when(pl.col("unique_id") == "s00").then(10 * pl.col("y")).otherwise(pl.col("y"))
    model = _fit(stockout_panel, 7)
    reference = lightgbm_quantiles(model, context, ahead)
    changed = lightgbm_quantiles(model, context.with_columns(boosted.alias("y")), ahead)
    boosted_series = pl.col("unique_id") == "s00"
    assert (changed.filter(boosted_series)["q50"] > reference.filter(boosted_series)["q50"]).all()
    assert changed.filter(~boosted_series).equals(reference.filter(~boosted_series))


def test_lightgbm_fitted_for_a_context_shorter_than_a_week_forecasts_from_it() -> None:
    """Sales are the level of the series times a weekly pattern.

    The sales of 4 to 7 days ago predict the first days best, and a context of
    3 days does not hold them: a model trained on them forecasts from
    missing features and misses the level.
    """
    pattern = np.array([1.0, 0.6, 1.4, 0.8, 1.2, 0.5, 1.5])
    level = np.array([40.0, 30.0] + [10.0, 20.0, 30.0, 40.0] * 3)
    sales = level[:, None] * pattern[np.arange(60) % 7]
    panel = _make_panel(sales, np.ones_like(sales), n_cold=2)
    _, context, ahead = _windows(panel, LATE_ORIGIN, 3, 7)
    model = _fit(panel, 3, horizon=7)
    forecast = lightgbm_quantiles(model, context, ahead)
    observed = forecast_window(panel.filter(pl.col("split") == "cold"), LATE_ORIGIN, 7)

    assert forecast.select("unique_id", "ds").equals(observed.select("unique_id", "ds"))
    np.testing.assert_allclose(forecast["q50"].to_numpy(), observed["y"].to_numpy(), rtol=0.25)


def test_lightgbm_raw_rejects_a_horizon_the_model_was_not_fitted_for(
    panel: pl.DataFrame, origin: date
) -> None:
    _, context, ahead = _windows(panel, origin, 3, 2)
    model = LightGBMFit(forecaster=StubForecaster(ahead, horizon=5), context_days=3)
    with pytest.raises(ValueError, match="3 context days and 5 forecast days, got 3 and 2"):
        lightgbm_raw_quantiles(model, context, ahead)


@pytest.mark.parametrize("fitted_for", [0, 7])
def test_lightgbm_without_context_returns_no_forecast(
    stockout_panel: pl.DataFrame, fitted_for: int
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, 0, 10)
    forecast = lightgbm_quantiles(_fit(stockout_panel, fitted_for), context, ahead)
    assert forecast.height == 0
    assert forecast.columns == ["unique_id", "ds", "method", *QUANTILE_COLUMNS]


@pytest.mark.parametrize(("fitted_for", "k"), [(3, 7), (7, 3)])
def test_lightgbm_rejects_a_context_length_the_model_was_not_fitted_for(
    stockout_panel: pl.DataFrame, fitted_for: int, k: int
) -> None:
    _, context, ahead = _windows(stockout_panel, LATE_ORIGIN, k, 10)
    with pytest.raises(ValueError, match=f"fitted for {fitted_for} context days"):
        lightgbm_quantiles(_fit(stockout_panel, fitted_for), context, ahead)


def test_methods_reject_the_sales_of_the_forecast_days(panel: pl.DataFrame, origin: date) -> None:
    train, context, _ = _windows(panel, origin, 7, 5)
    scored = forecast_window(panel.filter(pl.col("split") == "cold"), origin, 5)
    with pytest.raises(ValueError, match="must not hold sales"):
        lightgbm_quantiles(None, context, scored)
    warm_scored = forecast_window(panel.filter(pl.col("split") == "warm"), origin, 5)
    with pytest.raises(ValueError, match="must not hold sales"):
        fit_lightgbm(train, warm_scored, k=7, information="realized")
    with pytest.raises(ValueError, match="must not hold sales"):
        chronos_quantiles(
            context,
            _windows(panel, origin, 7, 5)[2],
            covariates=True,
            train=train,
            train_ahead=warm_scored,
            pipeline=StubPipeline(),
        )
    with pytest.raises(ValueError, match="must not hold sales"):
        chronos_quantiles(context, scored, covariates=True, pipeline=StubPipeline())
    with pytest.raises(ValueError, match="must not hold sales"):
        population_quantiles(train, scored)


def test_chronos_univariate_passes_the_context_sales_only(
    panel: pl.DataFrame, origin: date
) -> None:
    _, context, ahead = _windows(panel, origin, 7, 5)
    stub = StubPipeline()
    forecast = chronos_quantiles(context, ahead, covariates=False, pipeline=stub)
    (call,) = stub.calls
    assert list(call["df"].columns) == ["unique_id", "ds", "y"]
    assert sorted(call["df"]["ds"].dt.date.unique()) == context["ds"].unique().sort().to_list()
    assert call["future_df"] is None
    assert set(forecast["method"]) == {"Chronos-2"}
    assert forecast.select("unique_id", "ds").equals(ahead.select("unique_id", "ds"))


def test_chronos_covariates_are_the_inputs_of_the_context_and_of_the_days_ahead(
    panel: pl.DataFrame, origin: date
) -> None:
    _, context, ahead = _windows(panel, origin, 7, 5)
    stub = StubPipeline()
    forecast = chronos_quantiles(context, ahead, covariates=True, pipeline=stub)
    (call,) = stub.calls
    past, future = pl.from_pandas(call["df"]), pl.from_pandas(call["future_df"])
    assert past.columns == ["unique_id", "ds", "y", *COVARIATES]
    assert past.height == context.height
    assert future.columns == ["unique_id", "ds", *COVARIATES]
    expected = ahead.select(future.columns).sort("unique_id", "ds")
    assert future.with_columns(pl.col("ds").cast(pl.Date)).sort("unique_id", "ds").equals(expected)
    assert set(forecast["method"]) == {"Chronos-2 + covariates"}


def test_chronos_quantiles_are_clipped_at_zero_and_sorted(
    panel: pl.DataFrame, origin: date
) -> None:
    _, context, ahead = _windows(panel, origin, 7, 5)
    crossing = StubPipeline(lambda level: 5.0 - 10.0 * level)
    forecast = chronos_quantiles(context, ahead, covariates=False, pipeline=crossing)
    expected = [0.0] * 10 + [0.5 * step for step in range(1, 10)]
    assert forecast.row(0)[3:] == pytest.approx(expected, abs=1e-6)


def test_chronos_cross_learning_adds_the_warm_series_and_returns_the_cold_ones(
    panel: pl.DataFrame, origin: date
) -> None:
    train, context, ahead = _windows(panel, origin, 3, 5)
    stub = StubPipeline()
    forecast = chronos_quantiles(context, ahead, covariates=True, train=train, pipeline=stub)
    (call,) = stub.calls
    past, future = pl.from_pandas(call["df"]), pl.from_pandas(call["future_df"])
    cold, warm = sorted(context["unique_id"].unique()), sorted(train["unique_id"].unique())
    assert sorted(past["unique_id"].unique()) == sorted(cold + warm)
    assert past.filter(pl.col("unique_id").is_in(warm)).height == train.height
    assert past.filter(pl.col("unique_id").is_in(cold)).height == context.height
    assert sorted(future["unique_id"].unique()) == sorted(cold + warm)
    assert sorted(forecast["unique_id"].unique()) == cold
    label = "Chronos-2 + covariates + cross-learning, last inputs repeated"
    assert set(forecast["method"]) == {label}


def test_chronos_cross_learning_repeats_the_last_inputs_of_the_warm_series(
    panel: pl.DataFrame, origin: date
) -> None:
    train, context, ahead = _windows(panel, origin, 3, 5)
    stub = StubPipeline()
    chronos_quantiles(context, ahead, covariates=True, train=train, pipeline=stub)
    future = pl.from_pandas(stub.calls[0]["future_df"])
    last_day = train.filter(pl.col("ds") == origin - timedelta(days=1))
    for row in last_day.iter_rows(named=True):
        repeated = future.filter(pl.col("unique_id") == row["unique_id"])
        assert repeated.height == 5
        for name in COVARIATES:
            assert set(repeated[name]) == {row[name]}


def test_chronos_cross_learning_hands_over_the_inputs_ahead_of_the_warm_series(
    panel: pl.DataFrame, origin: date
) -> None:
    train, context, ahead = _windows(panel, origin, 3, 5)
    warm_ahead = _warm_ahead(panel, origin, 5)
    stub = StubPipeline()
    forecast = chronos_quantiles(
        context, ahead, covariates=True, train=train, train_ahead=warm_ahead, pipeline=stub
    )
    future = pl.from_pandas(stub.calls[0]["future_df"]).with_columns(pl.col("ds").cast(pl.Date))
    handed = future.filter(pl.col("unique_id").is_in(train["unique_id"])).sort("unique_id", "ds")

    assert handed.equals(warm_ahead.select(handed.columns).sort("unique_id", "ds"))
    assert handed.height == train["unique_id"].n_unique() * 5
    label = "Chronos-2 + covariates + cross-learning, inputs ahead"
    assert set(forecast["method"]) == {label}
    assert sorted(forecast["unique_id"].unique()) == sorted(context["unique_id"].unique())


def test_chronos_rejects_inputs_ahead_that_do_not_match_the_warm_series(
    panel: pl.DataFrame, origin: date
) -> None:
    train, context, ahead = _windows(panel, origin, 3, 5)
    warm_ahead = _warm_ahead(panel, origin, 5)
    one_series_less = warm_ahead.filter(pl.col("unique_id") != warm_ahead["unique_id"][0])
    one_day_less = warm_ahead.filter(pl.col("ds") > origin)
    predict = partial(chronos_quantiles, context, ahead, covariates=True, pipeline=StubPipeline())

    with pytest.raises(ValueError, match="must cover the series of train"):
        predict(train=train, train_ahead=one_series_less)
    with pytest.raises(ValueError, match="must hold the dates of ahead"):
        predict(train=train, train_ahead=one_day_less)
    with pytest.raises(ValueError, match="train_ahead requires train"):
        predict(train_ahead=warm_ahead)


def test_interleave_spreads_the_cold_series_and_sorts_the_days_of_each_series() -> None:
    days = [FIRST_DAY, FIRST_DAY + timedelta(days=1)]
    cold = pl.DataFrame({"unique_id": ["c0", "c0", "c1", "c1"], "ds": days[::-1] * 2})
    warm = pl.DataFrame(
        {"unique_id": [f"w{i}" for i in range(4) for _ in range(2)], "ds": days[::-1] * 4}
    )
    stacked = interleave_cold_and_warm_series(cold, warm)

    order = stacked["unique_id"].unique(maintain_order=True).to_list()
    assert order == ["c0", "w0", "w1", "c1", "w2", "w3"]
    assert stacked["unique_id"].to_list() == [name for name in order for _ in range(2)]
    assert stacked["ds"].to_list() == days * 6


def test_chronos_cross_learning_puts_warm_series_between_the_cold_ones(
    panel: pl.DataFrame, origin: date
) -> None:
    """Chronos-2 batches the series in their order, so the cold ones must not be adjacent."""
    train, context, ahead = _windows(panel, origin, 3, 5)
    stub = StubPipeline()
    chronos_quantiles(context, ahead, covariates=True, train=train, pipeline=stub)
    order = pl.from_pandas(stub.calls[0]["df"])["unique_id"].unique(maintain_order=True).to_list()
    first, second = (order.index(unique_id) for unique_id in sorted(context["unique_id"].unique()))
    assert abs(second - first) > 1


def test_chronos_without_context_returns_no_forecast(panel: pl.DataFrame, origin: date) -> None:
    _, context, ahead = _windows(panel, origin, 0, 5)
    stub = StubPipeline()
    forecast = chronos_quantiles(context, ahead, covariates=True, pipeline=stub)
    assert forecast.height == 0
    assert forecast.columns == ["unique_id", "ds", "method", *QUANTILE_COLUMNS]
    assert stub.calls == []


def test_chronos_rejects_warm_series_without_covariates(panel: pl.DataFrame, origin: date) -> None:
    train, context, ahead = _windows(panel, origin, 3, 5)
    with pytest.raises(ValueError, match="covariates=True"):
        chronos_quantiles(context, ahead, covariates=False, train=train, pipeline=StubPipeline())


def _pretrained(*args: Any, **kwargs: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Stand in for ``Chronos2Pipeline.from_pretrained``: return the arguments it receives."""
    return args, kwargs


@pytest.mark.parametrize(
    ("cuda", "mps", "device"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_load_chronos_picks_cuda_then_mps_then_cpu(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, device: str
) -> None:
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )
    chronos = SimpleNamespace(Chronos2Pipeline=SimpleNamespace(from_pretrained=_pretrained))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "chronos", chronos)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    assert load_chronos() == (
        (ChronosLocation.REPO_ID,),
        {"revision": ChronosLocation.REVISION, "device_map": device},
    )
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    if not cuda:
        with pytest.raises(RuntimeError, match="torch sees no GPU"):
            load_chronos()


def test_population_forecast_is_the_quantile_of_the_same_weekday() -> None:
    weekday = np.array([(FIRST_DAY + timedelta(days=t)).isoweekday() for t in range(42)])
    sales = np.tile(weekday.astype(float), (5, 1))
    panel = _make_panel(sales, np.ones_like(sales), n_cold=2)
    train, _, ahead = _windows(panel, FIRST_DAY + timedelta(days=35), 0, 7)
    forecast = population_quantiles(train, ahead)
    assert forecast.height == 2 * 7
    for column in QUANTILE_COLUMNS:
        assert forecast[column].to_list() == forecast["ds"].dt.weekday().cast(pl.Float64).to_list()


def test_population_quantiles_pool_the_warm_series() -> None:
    sales = np.vstack([np.full((2, 35), 99.0), np.zeros((1, 35)), np.full((1, 35), 10.0)])
    panel = _make_panel(sales, np.ones_like(sales), n_cold=2)
    train, _, ahead = _windows(panel, FIRST_DAY + timedelta(days=28), 0, 7)
    forecast = population_quantiles(train, ahead, weeks=1)
    for level, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True):
        assert forecast[column].to_list() == pytest.approx([10.0 * level] * 14)


def test_population_ignores_sales_before_the_last_weeks() -> None:
    sales = np.full((4, 42), 5.0)
    sales[:, :21] = 50.0
    panel = _make_panel(sales, np.ones_like(sales), n_cold=1)
    train, _, ahead = _windows(panel, FIRST_DAY + timedelta(days=35), 0, 7)
    assert set(population_quantiles(train, ahead, weeks=2)["q50"]) == {5.0}
    assert set(population_quantiles(train, ahead, weeks=5)["q95"]) == {50.0}
