"""Polars expressions for the stockout and promotion features.

Ported from the ``numpyro_forecast`` fresh-retail example as small named
functions: each returns a ``pl.Expr`` so the frame-level pipeline stays
readable and each step is unit-testable on a tiny frame.
"""

import numpy as np
import polars as pl
from jaxtyping import Float

from amortized_stockout.data import schema
from amortized_stockout.typing import typechecked


def stockout_hours() -> pl.Expr:
    """Count the hours of the day flagged out of stock."""
    return pl.col(schema.COL_HOURS_STOCK).list.sum()


def oos_all_day() -> pl.Expr:
    """Flag days out of stock for all 24 hours."""
    return stockout_hours() == schema.HOURS_PER_DAY


def scaled_sales() -> pl.Expr:
    """Daily sales divided by the series' own mean, so ``1`` is an average day."""
    return pl.col(schema.COL_SALES) / pl.col(schema.COL_SALES).mean().over(
        schema.COL_STORE, schema.COL_PRODUCT
    )


def total_sales_in_hour(hour: int) -> pl.Expr:
    """Total sales recorded in one hour of the day over the whole frame."""
    return pl.col(schema.COL_HOURS_SALE).list.get(hour).sum()


@typechecked
def hourly_sales_weights(lf: pl.LazyFrame) -> Float[np.ndarray, " hours"]:
    """Share of total sales recorded in each hour of the day.

    Parameters
    ----------
    lf
        The long frame (or a lazy scan of it).

    Returns
    -------
    Float[np.ndarray, "hours"]
        Non-negative weights summing to one, one per hour.
    """
    row = (
        lf.select([total_sales_in_hour(h).alias(f"sales_{h}") for h in range(schema.HOURS_PER_DAY)])
        .collect(engine="streaming")
        .row(0)
    )
    sales_by_hour = np.asarray(row, dtype=np.float64)
    total = sales_by_hour.sum()
    if total <= 0:
        msg = "The frame records no sales; cannot build hourly weights."
        raise ValueError(msg)
    return sales_by_hour / total


@typechecked
def sales_weighted_availability(weights: Float[np.ndarray, " hours"]) -> pl.Expr:
    """In-stock share of the day, weighting each hour by its share of global sales.

    Parameters
    ----------
    weights
        Hourly sales weights from `hourly_sales_weights`.

    Returns
    -------
    pl.Expr
        The ``availability`` column in ``[0, 1]``.
    """
    return pl.sum_horizontal(
        [
            (1 - pl.col(schema.COL_HOURS_STOCK).list.get(h)) * float(weights[h])
            for h in range(schema.HOURS_PER_DAY)
        ]
    ).alias(schema.COL_AVAILABILITY)


def raw_discount_magnitude() -> pl.Expr:
    """Depth of the discount read literally: ``1 - discount``."""
    return 1 - pl.col(schema.COL_DISCOUNT)


def cleaned_discount_magnitude() -> pl.Expr:
    """Discount depth with placeholder days encoded as no discount.

    ``discount == 0`` records are unpriced placeholders, not free giveaways, so
    they map to zero magnitude; values above one are clipped artifacts.
    """
    return (
        pl.when(pl.col(schema.COL_DISCOUNT) > 0)
        .then(raw_discount_magnitude().clip(0.0, 1.0))
        .otherwise(0.0)
        .alias(schema.COL_DISCOUNT_MAGNITUDE)
    )


def series_unique_id() -> pl.Expr:
    """Store-product identifier ``store::product`` naming each series."""
    return pl.concat_str([schema.COL_STORE, schema.COL_PRODUCT], separator="::").alias(
        schema.COL_UNIQUE_ID
    )


def top_series_by_total_sales(lf: pl.LazyFrame, n: int) -> pl.LazyFrame:
    """Rank the series by total sales over the frame and keep the top ``n``.

    Parameters
    ----------
    lf
        A long frame restricted to the ranking window.
    n
        Number of series to keep.

    Returns
    -------
    pl.LazyFrame
        ``store_id``, ``product_id`` and ``total_sales`` of the selected series.
    """
    return (
        lf.group_by(schema.COL_STORE, schema.COL_PRODUCT)
        .agg(pl.col(schema.COL_SALES).sum().alias("total_sales"))
        .sort("total_sales", descending=True)
        .head(n)
    )


def keep_series(lf: pl.LazyFrame, series: pl.DataFrame) -> pl.LazyFrame:
    """Keep only the rows belonging to the given store-product series."""
    return lf.join(
        series.lazy().select(schema.COL_STORE, schema.COL_PRODUCT),
        on=[schema.COL_STORE, schema.COL_PRODUCT],
    )
