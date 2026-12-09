"""Tests for the features, the panel, its windows and the schemas."""

from datetime import date, timedelta

import numpy as np
import pandera.errors
import polars as pl
import pytest
from conftest import FIRST_DAY, make_raw

from src.data import (
    FEATURES,
    FORECAST_SCHEMA,
    INPUTS,
    PANEL_SCHEMA,
    QUANTILE_COLUMNS,
    QUANTILES,
    Information,
    build_panel,
    context_window,
    discount_magnitude,
    forecast_window,
    hourly_sales_weights,
    inputs_ahead,
    sales_weighted_availability,
    to_arrays,
)


def _stock_status(out_of_stock_hours: list[int]) -> list[int]:
    return [int(h in out_of_stock_hours) for h in range(24)]


def test_hourly_sales_weights_are_the_share_of_sales_per_hour() -> None:
    sales_at_10_and_20 = [[0.0] * 10 + [3.0] + [0.0] * 9 + [1.0] + [0.0] * 3] * 2
    weights = hourly_sales_weights(pl.LazyFrame({"hours_sale": sales_at_10_and_20}))
    assert weights[10] == pytest.approx(0.75)
    assert weights[20] == pytest.approx(0.25)
    assert weights.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("out_of_stock_hours", "expected"),
    [([], 1.0), ([10], 0.25), ([20], 0.75), ([10, 20], 0.0), ([3, 4, 5], 1.0)],
)
def test_availability_weights_each_hour_by_its_sales(
    out_of_stock_hours: list[int], expected: float
) -> None:
    weights = np.zeros(24)
    weights[10], weights[20] = 0.75, 0.25
    frame = pl.DataFrame({"hours_stock_status": [_stock_status(out_of_stock_hours)]})
    availability = frame.select(sales_weighted_availability(weights)).item()
    assert availability == pytest.approx(expected)


@pytest.mark.parametrize(
    ("discount", "expected"),
    [(1.0, 0.0), (0.8, 0.2), (0.0, 0.0), (1.3, 0.0), (0.25, 0.75)],
)
def test_discount_magnitude_is_the_depth_and_placeholders_are_no_discount(
    discount: float, expected: float
) -> None:
    depth = pl.DataFrame({"discount": [discount]}).select(discount_magnitude()).item()
    assert depth == pytest.approx(expected)


def test_build_panel_keeps_the_top_sellers_of_the_training_days(raw: pl.DataFrame) -> None:
    late_bloomer = (pl.col("store_id") == 100) & (pl.col("product_id") == 7)
    after_origin = pl.col("dt") >= (FIRST_DAY + timedelta(days=20)).isoformat()
    boosted = raw.with_columns(
        pl.when(late_bloomer & after_origin)
        .then(pl.col("sale_amount") * 1_000)
        .otherwise(pl.col("sale_amount"))
        .alias("sale_amount")
    )
    panel = build_panel(boosted.lazy(), n_series=3, t_train=20, n_cold=1, seed=0)
    assert sorted(panel["unique_id"].unique()) == ["102::8", "103::7", "103::8"]


def test_build_panel_leaves_out_a_series_without_sales_before_the_origin(
    raw: pl.DataFrame,
) -> None:
    series = (pl.col("store_id") == 100) & (pl.col("product_id") == 7)
    before_origin = pl.col("dt") < (FIRST_DAY + timedelta(days=20)).isoformat()
    silent = raw.with_columns(
        pl.when(series & before_origin)
        .then(0.0)
        .otherwise(pl.col("sale_amount"))
        .alias("sale_amount")
    )
    kwargs = {"n_series": 50, "t_train": 20, "n_cold": 2, "seed": 1}
    panel = build_panel(silent.lazy(), **kwargs)
    reference = build_panel(raw.filter(~series).lazy(), **kwargs)
    assert "100::7" not in panel["unique_id"]
    splits = panel.select("unique_id", "split").unique(maintain_order=True)
    assert splits.equals(reference.select("unique_id", "split").unique(maintain_order=True))


def test_build_panel_availability_ignores_the_hours_of_the_forecast_window(
    raw: pl.DataFrame,
) -> None:
    after_origin = pl.col("dt") >= (FIRST_DAY + timedelta(days=20)).isoformat()
    night_sales = [100.0] * 6 + [0.0] * 18
    shifted = raw.with_columns(
        pl.when(after_origin).then(pl.lit(night_sales)).otherwise(pl.col("hours_sale"))
    )
    kwargs = {"n_series": 6, "t_train": 20, "n_cold": 2, "seed": 1}
    reference = build_panel(raw.lazy(), **kwargs)
    changed = build_panel(shifted.lazy(), **kwargs)
    assert changed["availability"].to_list() == reference["availability"].to_list()


def test_build_panel_split_is_seeded(raw: pl.DataFrame) -> None:
    def cold_ids(seed: int) -> set[str]:
        panel = build_panel(raw.lazy(), n_series=8, t_train=20, n_cold=3, seed=seed)
        return set(panel.filter(pl.col("split") == "cold")["unique_id"])

    assert cold_ids(3) == cold_ids(3)
    assert len(cold_ids(3)) == 3
    assert len({frozenset(cold_ids(seed)) for seed in range(6)}) > 1


def test_build_panel_marks_the_launch_from_its_date_on(panel: pl.DataFrame) -> None:
    last_day_before = panel.filter(pl.col("post_launch") == 0.0)["ds"].max()
    first_day_after = panel.filter(pl.col("post_launch") == 1.0)["ds"].min()
    assert (last_day_before, first_day_after) == (date(2024, 4, 26), date(2024, 4, 27))


def test_build_panel_rejects_a_series_with_a_missing_day(raw: pl.DataFrame) -> None:
    gap = (pl.col("store_id") == 103) & (pl.col("dt") == FIRST_DAY.isoformat())
    with pytest.raises(ValueError, match="one row per date"):
        build_panel(raw.filter(~gap).lazy(), n_series=6, t_train=20, n_cold=2, seed=1)


@pytest.mark.parametrize(
    "corruption",
    [
        pl.lit(1.5).alias("availability"),
        pl.lit(-1.0).alias("y"),
        pl.lit(0.5).alias("holiday_flag"),
        pl.lit("test").alias("split"),
    ],
)
def test_panel_schema_rejects_values_outside_their_range(
    panel: pl.DataFrame, corruption: pl.Expr
) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        PANEL_SCHEMA.validate(panel.with_columns(corruption))


def test_panel_schema_rejects_a_duplicated_series_day(panel: pl.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        PANEL_SCHEMA.validate(pl.concat([panel, panel.head(1)]))


def _forecast_frame(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "unique_id": ["a"],
            "ds": [date(2024, 5, 1)],
            "method": ["m"],
            **{name: [value] for name, value in zip(QUANTILE_COLUMNS, values, strict=True)},
        }
    )


def test_forecast_schema_accepts_sorted_quantiles_and_rejects_crossing_ones() -> None:
    increasing = [float(q) for q in QUANTILES]
    FORECAST_SCHEMA.validate(_forecast_frame(increasing))
    crossing = [*increasing[:5], increasing[4] - 0.01, *increasing[6:]]
    with pytest.raises(pandera.errors.SchemaError):
        FORECAST_SCHEMA.validate(_forecast_frame(crossing))


def test_forecast_schema_rejects_negative_sales() -> None:
    with pytest.raises(pandera.errors.SchemaError):
        FORECAST_SCHEMA.validate(_forecast_frame([-1.0, *[1.0] * 18]))


@pytest.mark.parametrize("k", [0, 1, 7, 20])
def test_context_window_is_the_k_days_before_the_origin(
    panel: pl.DataFrame, origin: date, k: int
) -> None:
    context = context_window(panel, origin, k)
    expected = [origin - timedelta(days=d) for d in range(k, 0, -1)]
    assert context["ds"].unique().sort().to_list() == expected
    assert context.height == k * panel["unique_id"].n_unique()


def test_forecast_window_starts_at_the_origin(panel: pl.DataFrame, origin: date) -> None:
    future = forecast_window(panel, origin, 5)
    assert future["ds"].unique().sort().to_list() == [origin + timedelta(days=d) for d in range(5)]


@pytest.mark.parametrize("information", ["planned", "realized"])
def test_inputs_ahead_hides_the_sales(
    panel: pl.DataFrame, origin: date, information: Information
) -> None:
    future = forecast_window(panel, origin, 5)
    ahead = inputs_ahead(context_window(panel, origin, 7), future, information, 1.0)
    assert ahead["y"].null_count() == ahead.height
    assert ahead.select("unique_id", "ds").equals(future.select("unique_id", "ds"))


def test_inputs_ahead_realized_keeps_the_recorded_availability(
    panel: pl.DataFrame, origin: date
) -> None:
    future = forecast_window(panel, origin, 5)
    ahead = inputs_ahead(context_window(panel, origin, 7), future, "realized", 1.0)
    assert ahead["availability"].to_list() == future["availability"].to_list()


@pytest.mark.parametrize("k", [3, 7, 12])
def test_inputs_ahead_planned_is_the_mean_of_the_last_week_of_the_context(
    panel: pl.DataFrame, origin: date, k: int
) -> None:
    context = context_window(panel, origin, k)
    ahead = inputs_ahead(context, forecast_window(panel, origin, 5), "planned", 1.0)
    last_week = context_window(panel, origin, min(k, 7))
    mean_of_each_series = last_week.group_by("unique_id").agg(pl.col("availability").mean())
    expected = ahead.select("unique_id").join(mean_of_each_series, on="unique_id", how="left")
    assert ahead["availability"].to_list() == pytest.approx(expected["availability"].to_list())
    kept = ["discount_magnitude", "activity_flag", "holiday_flag", "post_launch"]
    assert ahead.select(kept).equals(forecast_window(panel, origin, 5).select(kept))


def test_inputs_ahead_planned_does_not_depend_on_the_row_order_of_the_context(
    panel: pl.DataFrame, origin: date
) -> None:
    context, future = context_window(panel, origin, 12), forecast_window(panel, origin, 5)
    shuffled = context.sample(fraction=1.0, shuffle=True, seed=0)
    assert inputs_ahead(shuffled, future, "planned", 1.0).equals(
        inputs_ahead(context, future, "planned", 1.0)
    )


def test_inputs_ahead_planned_without_context_uses_the_default(
    panel: pl.DataFrame, origin: date
) -> None:
    ahead = inputs_ahead(
        context_window(panel, origin, 0), forecast_window(panel, origin, 3), "planned", 0.9
    )
    assert set(ahead["availability"]) == {0.9}


def test_to_arrays_puts_series_last_and_follows_the_input_order(panel: pl.DataFrame) -> None:
    arrays = to_arrays(panel)
    assert arrays.sales.shape == (30, 6)
    assert arrays.inputs.shape == (len(INPUTS), 30, 6)
    series, day = 4, 13
    row = panel.filter(
        pl.col("unique_id") == arrays.unique_id[series], pl.col("ds") == arrays.ds[day]
    )
    assert arrays.sales[day, series] == pytest.approx(row["y"].item())
    expected = row.select("availability", *FEATURES).row(0)
    assert arrays.inputs[: 1 + len(FEATURES), day, series].tolist() == pytest.approx(expected)


def test_to_arrays_weekday_indicators_start_on_monday() -> None:
    panel = build_panel(make_raw(n_days=14).lazy(), n_series=4, t_train=10, n_cold=1, seed=0)
    arrays = to_arrays(panel)
    weekday_block = arrays.inputs[len(INPUTS) - 7 :, :, 0]
    assert weekday_block.sum(axis=0).tolist() == [1.0] * 14
    assert weekday_block.argmax(axis=0).tolist() == [day.weekday() for day in arrays.ds]


def test_to_arrays_keeps_hidden_sales_as_nan(panel: pl.DataFrame, origin: date) -> None:
    ahead = inputs_ahead(
        context_window(panel, origin, 7), forecast_window(panel, origin, 4), "realized", 1.0
    )
    assert np.isnan(to_arrays(ahead).sales).all()
