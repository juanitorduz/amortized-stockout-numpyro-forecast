"""Pandera models of the raw file, the panel and the quantile forecasts.

A model validates a frame where it is produced and where it is scored. Its
fields spell the columns of `src.names`: the ones the study reads in
`RawSchema`, and every column of the frame in the other two. The order of the
columns is not checked.
"""

from itertools import pairwise
from typing import Annotated

import pandera.polars as pa
import polars as pl

from src.names import QUANTILE_COLUMNS, Column, Split


class RawSchema(pa.DataFrameModel):
    """The columns of the FreshRetailNet-50K training split that the study reads."""

    store_id: pl.Int64
    product_id: pl.Int64
    dt: pl.String
    sale_amount: pl.Float64
    hours_sale: Annotated[pl.List, pl.Float64()]
    hours_stock_status: Annotated[pl.List, pl.Int64()]
    discount: pl.Float64
    holiday_flag: pl.Int32
    activity_flag: pl.Int32


class PanelSchema(pa.DataFrameModel):
    """A panel or one of its windows: one row per series and day.

    ``y`` is null only where a window hides the sales (the forecast days handed
    to a method).
    """

    unique_id: pl.String
    ds: pl.Date
    store_id: pl.Int64
    product_id: pl.Int64
    split: pl.String = pa.Field(isin=[Split.WARM, Split.COLD])
    y: pl.Float64 = pa.Field(ge=0.0, nullable=True)
    availability: pl.Float64 = pa.Field(in_range={"min_value": 0.0, "max_value": 1.0})
    discount_magnitude: pl.Float64 = pa.Field(in_range={"min_value": 0.0, "max_value": 1.0})
    activity_flag: pl.Float64 = pa.Field(isin=[0.0, 1.0])
    holiday_flag: pl.Float64 = pa.Field(isin=[0.0, 1.0])
    post_launch: pl.Float64 = pa.Field(isin=[0.0, 1.0])

    class Config:  # ty: ignore[invalid-attribute-override]
        """No other column, and one row per series and day."""

        strict = True
        unique = [Column.UNIQUE_ID, Column.DS]


class ForecastSchema(pa.DataFrameModel):
    """The quantile forecast every method returns: one row per method, series and day."""

    unique_id: pl.String
    ds: pl.Date
    method: pl.String
    q05: pl.Float64 = pa.Field(ge=0.0)
    q10: pl.Float64 = pa.Field(ge=0.0)
    q15: pl.Float64 = pa.Field(ge=0.0)
    q20: pl.Float64 = pa.Field(ge=0.0)
    q25: pl.Float64 = pa.Field(ge=0.0)
    q30: pl.Float64 = pa.Field(ge=0.0)
    q35: pl.Float64 = pa.Field(ge=0.0)
    q40: pl.Float64 = pa.Field(ge=0.0)
    q45: pl.Float64 = pa.Field(ge=0.0)
    q50: pl.Float64 = pa.Field(ge=0.0)
    q55: pl.Float64 = pa.Field(ge=0.0)
    q60: pl.Float64 = pa.Field(ge=0.0)
    q65: pl.Float64 = pa.Field(ge=0.0)
    q70: pl.Float64 = pa.Field(ge=0.0)
    q75: pl.Float64 = pa.Field(ge=0.0)
    q80: pl.Float64 = pa.Field(ge=0.0)
    q85: pl.Float64 = pa.Field(ge=0.0)
    q90: pl.Float64 = pa.Field(ge=0.0)
    q95: pl.Float64 = pa.Field(ge=0.0)

    class Config:  # ty: ignore[invalid-attribute-override]
        """No other column, and one row per method, series and day."""

        strict = True
        unique = [Column.METHOD, Column.UNIQUE_ID, Column.DS]

    @pa.dataframe_check(error="quantile forecasts must not cross")
    @classmethod
    def quantiles_do_not_cross(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """Check that no quantile of a row lies above the one of the next level.

        Parameters
        ----------
        data
            The forecast that pandera validates.

        Returns
        -------
        polars.LazyFrame
            One boolean per row, true where the quantiles are in order.
        """
        return data.lazyframe.select(
            pl.all_horizontal(
                pl.col(low) <= pl.col(high) for low, high in pairwise(QUANTILE_COLUMNS)
            )
        )
