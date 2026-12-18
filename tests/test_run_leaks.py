"""Runs of the forecasting stages in which the data no method may read are changed.

The file is apart from ``tests/test_run.py`` so that xdist, which keeps a test
file on one worker, can run its three runs beside the run of every stage.
"""

from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest
from conftest import FIRST_DAY, make_raw, run_small_study, small_config

from src.benchmarks import CHRONOS_AHEAD, CHRONOS_REPEATED

FORECAST_STAGES = ("warm", "train", "amortized", "refit", "nixtla", "lightgbm", "chronos")
ORIGIN = FIRST_DAY + timedelta(days=24)
READ_THE_INPUTS = (
    "amortized",
    "svi (population prior)",
    "svi (base prior)",
    "prior",
    "LightGBM",
    "Chronos-2 + covariates",
    CHRONOS_REPEATED,
    CHRONOS_AHEAD,
)
READ_NO_INPUT = (
    "Naive",
    "HistoricAverage",
    "AutoETS",
    "AutoTheta",
    "SeasonalNaive",
    "Chronos-2",
    "population",
)
RUN = ["information", "dynamics", "method", "k", "seed", "unique_id", "ds"]


def _change_forecast_days(raw: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """Change columns of the raw frame from the forecast origin on."""
    ahead = pl.col("dt").str.to_date() >= ORIGIN
    changes = {
        "sale_amount": pl.col("sale_amount") * 7.0 + 3.0,
        "hours_sale": pl.col("hours_sale").list.eval(pl.element() * 7.0 + 3.0),
        "hours_stock_status": pl.col("hours_stock_status").list.eval(1 - pl.element()),
    }
    return raw.with_columns(
        [
            pl.when(ahead).then(changes[name]).otherwise(pl.col(name)).alias(name)
            for name in columns
        ]
    )


def _forecasts(directory: Path) -> pl.DataFrame:
    paths = sorted((directory / "outputs" / "origin_24" / "forecasts").glob("*.parquet"))
    stored = pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
    return stored.sort(RUN)


def _changed_methods(first: pl.DataFrame, second: pl.DataFrame) -> set[str]:
    """Return the methods with a forecast that differs between two runs of the same layout."""
    assert first.select(RUN).equals(second.select(RUN))
    quantiles = [name for name in first.columns if name not in RUN]
    differs = pl.any_horizontal([pl.col(name) != pl.col(f"{name}_other") for name in quantiles])
    paired = first.join(second, on=RUN, suffix="_other")
    return set(paired.filter(differs)["method"])


@pytest.fixture(scope="module")
def cfg(run: ModuleType) -> Any:
    return small_config(run)


@pytest.fixture(scope="module")
def raw() -> pl.DataFrame:
    return make_raw(n_series=12, n_days=36)


@pytest.fixture(scope="module")
def reference(
    run: ModuleType, cfg: Any, raw: pl.DataFrame, tmp_path_factory: pytest.TempPathFactory
) -> pl.DataFrame:
    directory = tmp_path_factory.mktemp("reference")
    return _forecasts(run_small_study(run, directory, cfg, FORECAST_STAGES, raw))


@pytest.mark.slow
def test_no_forecast_depends_on_the_sales_of_the_forecast_days(
    run: ModuleType, cfg: Any, raw: pl.DataFrame, reference: pl.DataFrame, tmp_path: Path
) -> None:
    changed = _change_forecast_days(raw, "sale_amount", "hours_sale")
    other = _forecasts(run_small_study(run, tmp_path, cfg, FORECAST_STAGES, changed))

    assert set(reference["method"]) == {*READ_THE_INPUTS, *READ_NO_INPUT, "prior (pooled draws)"}
    assert other.equals(reference)


@pytest.mark.slow
def test_a_planned_forecast_reads_neither_the_stock_of_the_forecast_days_nor_the_days_before_its_context(
    run: ModuleType, cfg: Any, raw: pl.DataFrame, reference: pl.DataFrame, tmp_path: Path
) -> None:
    """Change the forecast days of every series and the cold days before the longest context."""
    changed = _change_forecast_days(raw, "sale_amount", "hours_sale", "hours_stock_status")
    hidden = (pl.col("split") == "cold") & (
        pl.col("ds") < ORIGIN - timedelta(days=max(cfg.contexts))
    )
    cold_history = [
        pl.when(hidden).then(pl.col("y") * 7.0 + 3.0).otherwise(pl.col("y")).alias("y"),
        pl.when(hidden)
        .then(1.0 - pl.col("availability"))
        .otherwise(pl.col("availability"))
        .alias("availability"),
    ]
    other = _forecasts(
        run_small_study(run, tmp_path, cfg, FORECAST_STAGES, changed, cold_history=cold_history)
    )
    from_a_context = pl.col("k").is_in([0, *cfg.contexts])
    planned, realized = pl.col("information") == "planned", pl.col("information") == "realized"

    assert (
        _changed_methods(
            reference.filter(from_a_context, planned), other.filter(from_a_context, planned)
        )
        == set()
    )
    assert _changed_methods(
        reference.filter(from_a_context, realized), other.filter(from_a_context, realized)
    ) == {*READ_THE_INPUTS, "prior (pooled draws)"}
    full_history = _changed_methods(
        reference.filter(~from_a_context, planned), other.filter(~from_a_context, planned)
    )
    assert {"svi (population prior)", "Naive", "Chronos-2"} <= full_history
