"""Tests for the schemas of the frames."""

from datetime import date

import pandera.errors
import polars as pl
import pytest

from src.names import QUANTILE_COLUMNS, QUANTILES
from src.schemas import ForecastSchema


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
    ForecastSchema.validate(_forecast_frame(increasing))
    crossing = [*increasing[:5], increasing[4] - 0.01, *increasing[6:]]
    with pytest.raises(pandera.errors.SchemaError):
        ForecastSchema.validate(_forecast_frame(crossing))
