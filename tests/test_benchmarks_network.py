"""The benchmark test that downloads model weights. It runs only with ``--network``.

It has its own file: with one worker per test file it runs in another process
than the LightGBM tests, and torch and LightGBM must not share one on macOS.
"""

from datetime import date

import polars as pl
import pytest

from src.benchmarks import chronos_quantiles, load_chronos
from src.data import context_window, forecast_window, inputs_ahead
from src.names import Method


@pytest.mark.network
def test_chronos_real_model_forecasts_from_two_days_of_context(
    panel: pl.DataFrame, origin: date
) -> None:
    recast = pl.when(pl.col("unique_id").is_in(["100::7", "100::8"])).then(pl.lit("warm"))
    four_cold = panel.with_columns(recast.otherwise(pl.lit("cold")).alias("split"))
    cold = four_cold.filter(pl.col("split") == "cold")
    context = context_window(cold, origin, 2)
    ahead = inputs_ahead(context, forecast_window(cold, origin, 5), "realized", 1.0)
    train = four_cold.filter(pl.col("split") == "warm", pl.col("ds") < origin)
    forecast = chronos_quantiles(
        context, ahead, covariates=True, train=train, pipeline=load_chronos()
    )
    assert set(forecast["method"]) == {Method.CHRONOS_REPEATED}
    assert forecast.select("unique_id", "ds").equals(ahead.select("unique_id", "ds"))
    assert (forecast["q95"] > forecast["q05"]).all()
