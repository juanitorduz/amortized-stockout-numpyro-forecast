"""Panel building, splitting, saving, and the synthetic generator's invariants."""

import numpy as np
import polars as pl
import pytest

from amortized_stockout.data import features, schema
from amortized_stockout.data.panel import (
    Panel,
    encode_stores,
    load_panel,
    save_panel,
    split_series,
    weekday_of,
)
from amortized_stockout.data.synthetic import hourly_profile


def test_synthetic_frame_schema_and_identities(tiny_frame: pl.DataFrame) -> None:
    assert set(schema.RAW_COLUMNS) <= set(tiny_frame.columns)
    assert schema.COL_TRUE_DEMAND in tiny_frame.columns
    diff = (tiny_frame[schema.COL_HOURS_SALE].list.sum() - tiny_frame[schema.COL_SALES]).to_numpy()
    assert np.abs(diff).max() < 1e-9
    assert tiny_frame[schema.COL_HOURS_STOCK].list.len().max() == 24
    assert tiny_frame[schema.COL_STOCK_DAYTIME].to_numpy().max() <= 16
    assert (tiny_frame[schema.COL_SALES] >= 0).all()
    # One row per series and day, unique (store, product) pairs.
    assert tiny_frame.height == 12 * 40
    assert tiny_frame.select(schema.COL_STORE, schema.COL_PRODUCT).n_unique() == 12


def test_synthetic_sales_never_exceed_demand_much_and_stockouts_censor(
    tiny_frame: pl.DataFrame,
) -> None:
    # Flagged hours sell at most their demand share; fully in-stock days track demand up to noise.
    weights = features.hourly_sales_weights(tiny_frame.lazy())
    out = tiny_frame.lazy().with_columns(features.sales_weighted_availability(weights)).collect()
    full = out.filter(pl.col(schema.COL_AVAILABILITY) == 1.0)
    ratio = (full[schema.COL_SALES] / full[schema.COL_TRUE_DEMAND]).to_numpy()
    assert 0.8 < np.median(ratio) < 1.2
    zero = out.filter(pl.col(schema.COL_AVAILABILITY) == 0.0)
    if zero.height:
        assert (zero[schema.COL_SALES] / zero[schema.COL_TRUE_DEMAND]).to_numpy().mean() < 0.3


def test_hourly_profile() -> None:
    profile = hourly_profile()
    assert profile.sum() == pytest.approx(1.0)
    assert profile[6:22].sum() > 0.9
    assert profile.argmax() == 14


def test_weekday_of() -> None:
    assert weekday_of(np.datetime64("2024-03-28")) == 3  # a Thursday
    assert weekday_of(np.datetime64("2024-04-01")) == 0  # a Monday


def test_encode_stores() -> None:
    index, ids = encode_stores(np.array([7, 3, 7, 9]))
    assert ids == [3, 7, 9]
    assert index.tolist() == [1, 0, 1, 2]


def test_panel_shapes_and_coordinates(tiny_panel: Panel) -> None:
    assert tiny_panel.n_series == 12
    assert tiny_panel.duration == 40
    assert tiny_panel.t_train == 30
    assert tiny_panel.horizon == 10
    assert tiny_panel.dow0 == 3
    inputs = tiny_panel.inputs(schema.PANEL_FEATURE_NAMES)
    assert inputs.shape == (5, 40, 12)
    assert np.all((inputs[0] >= 0) & (inputs[0] <= 1))
    post_ramp = tiny_panel.values(schema.COL_POST_RAMP)
    assert post_ramp[:23].sum() == 0
    assert post_ramp[23:].all()
    assert tiny_panel.has_true_demand
    assert np.all(tiny_panel.scale() > 0)
    assert tiny_panel.store_index.max() + 1 == tiny_panel.n_stores


def test_split_series_is_disjoint_and_rebuilds_store_index(tiny_panel: Panel) -> None:
    train, cold = split_series(tiny_panel, cold_share=0.25, seed=0)
    assert train.n_series + cold.n_series == tiny_panel.n_series
    assert not set(train.series_ids) & set(cold.series_ids)
    assert cold.n_series == 3
    for part in (train, cold):
        assert part.store_index.max() + 1 == part.n_stores
        assert np.allclose(
            part.values(schema.COL_SALES),
            tiny_panel.ds[schema.COL_SALES].sel(series=part.series_ids).to_numpy(),
        )
    with pytest.raises(ValueError, match="cold_share"):
        split_series(tiny_panel, cold_share=1.5, seed=0)


def test_save_and_load_panel(tiny_panel: Panel, tmp_path) -> None:
    path = tmp_path / "panel.npz"
    save_panel(tiny_panel, path)
    loaded = load_panel(path)
    assert loaded.series_ids == tiny_panel.series_ids
    assert loaded.store_ids == tiny_panel.store_ids
    assert loaded.t_train == tiny_panel.t_train
    assert np.array_equal(loaded.dates, tiny_panel.dates)
    for name in map(str, tiny_panel.ds.data_vars):
        assert np.allclose(loaded.values(name), tiny_panel.values(name))
