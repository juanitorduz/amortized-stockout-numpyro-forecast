"""Column names and constants of the FreshRetailNet-50K long frame.

The synthetic generator emits the same columns, so the feature pipeline is
source-agnostic.
"""

from typing import Final

HOURS_PER_DAY: Final[int] = 24
"""Length of the hourly lists ``hours_sale`` and ``hours_stock_status``."""

DAYTIME_HOURS: Final[tuple[int, int]] = (6, 22)
"""The ``[start, end)`` hour window of ``stock_hour6_22_cnt``."""

SALE_RESOLUTION: Final[float] = 0.1
"""Sales are recorded in tenths of a unit."""

COL_STORE: Final[str] = "store_id"
COL_PRODUCT: Final[str] = "product_id"
COL_DATE: Final[str] = "dt"
COL_SALES: Final[str] = "sale_amount"
COL_HOURS_SALE: Final[str] = "hours_sale"
COL_HOURS_STOCK: Final[str] = "hours_stock_status"
COL_STOCK_DAYTIME: Final[str] = "stock_hour6_22_cnt"
COL_DISCOUNT: Final[str] = "discount"
COL_ACTIVITY: Final[str] = "activity_flag"
COL_HOLIDAY: Final[str] = "holiday_flag"
COL_TRUE_DEMAND: Final[str] = "true_demand"
"""Hidden latent demand, present only in synthetic frames."""

COL_UNIQUE_ID: Final[str] = "unique_id"
COL_AVAILABILITY: Final[str] = "availability"
COL_DISCOUNT_MAGNITUDE: Final[str] = "discount_magnitude"
COL_POST_RAMP: Final[str] = "post_ramp"

RAW_COLUMNS: Final[tuple[str, ...]] = (
    "city_id",
    COL_STORE,
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    COL_PRODUCT,
    COL_DATE,
    COL_SALES,
    COL_HOURS_SALE,
    COL_STOCK_DAYTIME,
    COL_HOURS_STOCK,
    COL_DISCOUNT,
    COL_HOLIDAY,
    COL_ACTIVITY,
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)
"""Columns of the public parquet file, in its order."""

FEATURE_NAMES: Final[tuple[str, ...]] = (COL_DISCOUNT_MAGNITUDE, COL_ACTIVITY, COL_HOLIDAY)
"""Regression features shared by the panel model and the single-series model."""

PANEL_FEATURE_NAMES: Final[tuple[str, ...]] = (*FEATURE_NAMES, COL_POST_RAMP)
"""Regression features of the panel model (adds the panel-wide launch step)."""
