"""Feature expressions on a hand-built frame with known values."""

import numpy as np
import polars as pl
import pytest

from amortized_stockout.data import features, schema


def test_hourly_weights_sum_to_one_and_follow_sales(schema_frame: pl.DataFrame) -> None:
    weights = features.hourly_sales_weights(schema_frame.lazy())
    assert weights.shape == (24,)
    assert weights.sum() == pytest.approx(1.0)
    # Sales were recorded only at hours 10, 14 and 18.
    assert weights[14] > weights[10] > 0
    assert weights[0] == 0.0


def test_sales_weighted_availability_bounds_and_zero_set(schema_frame: pl.DataFrame) -> None:
    weights = features.hourly_sales_weights(schema_frame.lazy())
    out = schema_frame.lazy().with_columns(features.sales_weighted_availability(weights)).collect()
    availability = out[schema.COL_AVAILABILITY].to_numpy()
    assert np.all((availability >= 0) & (availability <= 1))
    # Store 1, day 1 is flagged for all 24 hours -> availability exactly zero.
    assert availability[1] == 0.0
    # Store 2, day 2 loses hours 20-23, which carry no sales weight here -> stays 1.
    assert availability[5] == pytest.approx(1.0)
    # Fully in-stock days are exactly one.
    assert availability[0] == pytest.approx(1.0)


def test_cleaned_discount_magnitude(schema_frame: pl.DataFrame) -> None:
    out = schema_frame.lazy().with_columns(features.cleaned_discount_magnitude()).collect()
    magnitude = out[schema.COL_DISCOUNT_MAGNITUDE].to_numpy()[:3]
    assert magnitude[0] == pytest.approx(0.1)  # discount 0.9 -> 10% off
    assert magnitude[1] == 0.0  # placeholder discount == 0 -> no discount
    assert magnitude[2] == 0.0  # discount > 1 artifact -> clipped to no discount


def test_stockout_hours_and_oos_all_day(schema_frame: pl.DataFrame) -> None:
    out = (
        schema_frame.lazy()
        .select(features.stockout_hours().alias("h"), features.oos_all_day().alias("oos"))
        .collect()
    )
    assert out["h"].to_list() == [0, 24, 0, 0, 0, 4]
    assert out["oos"].to_list() == [False, True, False, False, False, False]


def test_scaled_sales_has_unit_mean_per_series(schema_frame: pl.DataFrame) -> None:
    out = schema_frame.lazy().with_columns(features.scaled_sales().alias("s")).collect()
    means = out.group_by(schema.COL_STORE).agg(pl.col("s").mean())["s"].to_numpy()
    assert np.allclose(means, 1.0)


def test_top_series_ranking(schema_frame: pl.DataFrame) -> None:
    top = features.top_series_by_total_sales(schema_frame.lazy(), 1).collect()
    assert top[schema.COL_STORE].to_list() == [2]  # store 2 never has a full stockout day
    kept = features.keep_series(schema_frame.lazy(), top).collect()
    assert kept.height == 3
