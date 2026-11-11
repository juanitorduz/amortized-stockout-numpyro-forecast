"""Shared fixtures: small generated frames in the layout of the real data, and the pipeline."""

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.data import HOURS_PER_DAY, build_panel

FIRST_DAY = date(2024, 4, 15)
"""First date of the generated frames; the launch date falls on day 12."""

SCRIPT = Path(__file__).parents[1] / "scripts" / "run.py"
"""The pipeline script, which the pipeline tests load as a module."""


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the flag that lets the tests marked ``network`` run."""
    parser.addoption(
        "--network",
        action="store_true",
        default=False,
        help="run the tests that download model weights",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the tests marked ``network`` unless ``--network`` is given."""
    if config.getoption("--network"):
        return
    skip = pytest.mark.skip(reason="downloads model weights: run with --network")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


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


@pytest.fixture(scope="session")
def run() -> ModuleType:
    """The module of ``scripts/run.py``."""
    spec = importlib.util.spec_from_file_location("run", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run"] = module
    spec.loader.exec_module(module)
    return module


class EchoPipeline:
    """Stands in for ``Chronos2Pipeline`` in a pipeline run: every input moves its forecast.

    The forecast of a series is the mean of the sales it was handed. With
    covariates it is scaled by a mean of the future covariates of the series
    in which a later day weighs more, so their order counts. With
    cross-learning the mean sales and the mean future covariate of the whole
    call are added, so the warm series reach the cold forecasts.
    """

    model = SimpleNamespace(device="stub")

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
        cross_learning: bool,
        **_: Any,
    ) -> pd.DataFrame:
        """Return one row per series and forecast day with a column per quantile level."""
        level = df.groupby(id_column, sort=False)[target].mean()
        if future_df is not None:
            covariates = [c for c in future_df.columns if c not in (id_column, timestamp_column)]
            day = 1.0 + future_df.groupby(id_column, sort=False).cumcount()
            weighted = future_df[covariates].mul(day, axis=0).assign(series=future_df[id_column])
            own = weighted.groupby("series", sort=False).mean().sum(axis=1)
            level = level * (1.0 + own.reindex(level.index))
            if cross_learning:
                level = level + df[target].mean() + future_df[covariates].to_numpy().mean()
        last_day = df.groupby(id_column, sort=False)[timestamp_column].max()
        steps = np.tile(np.arange(1, prediction_length + 1), len(level))
        result = pd.DataFrame(
            {
                id_column: np.repeat(level.index.to_numpy(), prediction_length),
                timestamp_column: np.repeat(last_day.to_numpy(), prediction_length)
                + pd.to_timedelta(steps, unit="D"),
            }
        )
        median = np.repeat(level.to_numpy(), prediction_length)
        for quantile in quantile_levels:
            result[str(quantile)] = median * (0.5 + quantile)
        return result


def small_config(run: ModuleType, **changes: Any) -> Any:
    """Return a configuration that runs every stage in seconds on `make_raw` frames."""
    settings: dict[str, Any] = {
        "origin": 24,
        "dynamics": ("base",),
        "network_seeds": 1,
        "svi_seeds": 1,
        "split_seed": 0,
        "n_series": 10,
        "n_cold": 4,
        "horizon": 4,
        "contexts": (3, 7),
        "k_max": 7,
        "timing_context": 7,
        "warm_steps": 300,
        "refit_steps": 200,
        "posterior_draws": 20,
        "forecast_draws": 40,
        "simulations_per_k": 64,
        "validation_per_k": 32,
        "check_simulations": 32,
        "epochs": 1,
        "batch_size": 32,
        "bootstrap_resamples": 200,
    }
    return run.Config(**(settings | changes))


def run_small_study(
    run: ModuleType,
    directory: Path,
    cfg: Any,
    stages: tuple[str, ...],
    raw: pl.DataFrame,
    *,
    cold_history: list[pl.Expr] | None = None,
) -> Path:
    """Run stages of the pipeline in a directory, Chronos-2 being replaced by `EchoPipeline`.

    Parameters
    ----------
    run
        The module of ``scripts/run.py``.
    directory
        Where ``outputs/`` and ``results/`` are written.
    cfg
        The configuration.
    stages
        The stages to run after ``panel``, in order.
    raw
        The raw frame the panel is built from.
    cold_history
        Columns that replace those of the stored panel before the other stages
        run: a way to change what no method may read.

    Returns
    -------
    pathlib.Path
        ``directory``.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        patch.setattr(run, "load_raw", raw.lazy)
        patch.setattr(run, "load_chronos", EchoPipeline)
        patch.setattr(run, "current_commit", lambda: "test")
        patch.setattr(run, "JAX_WORKERS", 1)
        run.run_stage(cfg, "panel")
        if cold_history is not None:
            path = cfg.outputs / "panel.parquet"
            pl.read_parquet(path).with_columns(cold_history).write_parquet(path)
        for stage in stages:
            run.run_stage(cfg, stage)
    return directory
