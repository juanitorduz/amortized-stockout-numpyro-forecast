"""Shared fixtures: small generated frames in the layout of the real data."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.data import HOURS_PER_DAY, build_panel

FIRST_DAY = date(2024, 4, 15)
"""First date of the generated frames; the launch date falls on day 12."""


def make_raw(n_series: int = 8, n_days: int = 30, seed: int = 0) -> pl.DataFrame:
    """Generate a raw frame with the columns of the FreshRetailNet-50K file.

    Series ``i`` sells about ``10 * (i + 1)`` units a day, so the ranking by
    sales is known. Every third day of a series has a stockout in the evening.
    """
    rng = np.random.default_rng(seed)
    hourly_profile = np.zeros(HOURS_PER_DAY)
    hourly_profile[8:20] = 1.0 / 12.0
    rows = []
    for i in range(n_series):
        for t in range(n_days):
            sales = float(10 * (i + 1) + rng.normal(0.0, 1.0))
            stock = [0] * HOURS_PER_DAY
            if (t + i) % 3 == 0:
                stock[17:24] = [1] * 7
            rows.append(
                {
                    "store_id": 100 + i // 2,
                    "product_id": 7 + i % 2,
                    "dt": (FIRST_DAY + timedelta(days=t)).isoformat(),
                    "sale_amount": sales,
                    "hours_sale": (sales * hourly_profile).tolist(),
                    "hours_stock_status": stock,
                    "discount": 0.8 if t % 5 == 0 else 1.0,
                    "holiday_flag": int((FIRST_DAY + timedelta(days=t)).weekday() >= 5),
                    "activity_flag": int(t % 7 == 2),
                }
            )
    return pl.DataFrame(
        rows,
        schema_overrides={
            "hours_stock_status": pl.List(pl.Int64),
            "holiday_flag": pl.Int32,
            "activity_flag": pl.Int32,
        },
    )


@pytest.fixture
def raw() -> pl.DataFrame:
    """A raw frame of 8 series over 30 days."""
    return make_raw()


@pytest.fixture
def panel(raw: pl.DataFrame) -> pl.DataFrame:
    """The panel of the 6 top series of `raw`, 2 of them cold, origin after 20 days."""
    return build_panel(raw.lazy(), n_series=6, t_train=20, n_cold=2, seed=1)


@pytest.fixture
def origin() -> date:
    """The forecast origin of `panel`: day 20."""
    return FIRST_DAY + timedelta(days=20)
