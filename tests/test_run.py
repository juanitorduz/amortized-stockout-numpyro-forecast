"""A run of the pipeline stages on a small generated panel."""

import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest
from conftest import make_raw

SCRIPT = Path(__file__).parents[1] / "scripts" / "run.py"
STAGES = ("panel", "warm", "recovery", "train", "checks", "amortized", "refit", "timing", "nixtla")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run"] = module
    spec.loader.exec_module(module)
    return module


def test_no_method_input_depends_on_hidden_sales(
    run: ModuleType,
    panel: pl.DataFrame,
    origin: date,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sales of the forecast days, and cold sales before the context, reach no method."""
    cfg = run.Config(
        origin=20, dynamics=("base",), network_seeds=1, svi_seeds=1, n_cold=2, horizon=5
    )
    monkeypatch.chdir(tmp_path)
    cfg.outputs.mkdir(parents=True)
    k = 4
    cold = pl.col("split") == "cold"
    ahead_of_origin = pl.col("ds") >= origin
    before_context = pl.col("ds") < origin - timedelta(days=k)
    hidden = ahead_of_origin | (cold & before_context)
    scrambled = panel.with_columns(
        pl.when(hidden).then(pl.col("y") * 7.0 + 3.0).otherwise(pl.col("y")).alias("y")
    )

    inputs = []
    for frame in (panel, scrambled):
        frame.write_parquet(cfg.outputs / "panel.parquet")
        study = run.load_study(cfg)
        context, ahead, _ = run.cold_windows(study, cfg, k)
        inputs.append((study, context, ahead, run.warm_history(study)))
    (study, context, ahead, warm), (other, other_context, other_ahead, other_warm) = inputs

    assert context.equals(other_context)
    assert all(ahead[name].equals(other_ahead[name]) for name in ahead)
    assert warm.equals(other_warm)
    assert set(warm["split"]) == {"warm"}
    assert warm["ds"].max() < origin
    np.testing.assert_array_equal(study.warm.sales, other.warm.sales)
    np.testing.assert_array_equal(study.scale, other.scale)
    assert study.default_availability == other.default_availability


@pytest.fixture(scope="module")
def results(run: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run every stage but the two that need LightGBM or the Chronos-2 weights."""
    cfg = run.Config(
        origin=24,
        dynamics=("fitted",),
        network_seeds=1,
        svi_seeds=1,
        n_series=10,
        n_cold=3,
        horizon=4,
        contexts=(3, 7),
        k_max=7,
        timing_context=7,
        warm_steps=300,
        refit_steps=200,
        posterior_draws=20,
        forecast_draws=40,
        simulations_per_k=64,
        validation_per_k=32,
        check_simulations=32,
        epochs=1,
        batch_size=32,
        bootstrap_resamples=200,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("study"))
        patch.setattr(run, "load_raw", make_raw(n_series=12, n_days=30).lazy)
        patch.setattr(run, "current_commit", lambda: "none")
        patch.setattr(run, "JAX_WORKERS", 1)
        for stage in (*STAGES, "score"):
            run.STAGES[stage](cfg)
        return cfg.results.resolve()


@pytest.mark.slow
def test_every_method_is_scored_on_every_cold_series(results: Path) -> None:
    scores = pl.read_parquet(results / "scores_series.parquet")
    methods = set(scores["method"])

    assert {"amortized", "svi", "prior", "population", "Naive", "HistoricAverage"} <= methods
    assert scores["unique_id"].n_unique() == 3
    assert np.isfinite(scores["crps"].to_numpy()).all()
    assert (scores["crps"] >= 0).all()
    assert set(scores.filter(pl.col("method") == "amortized")["k"]) == {3, 7}
    assert set(scores.filter(pl.col("method") == "svi")["k"]) == {3, 7, 24}


@pytest.mark.slow
def test_the_comparisons_use_the_verdict_rule(results: Path) -> None:
    comparisons = pl.read_parquet(results / "comparisons.parquet")
    assert set(comparisons["verdict"]) <= {"better", "not worse", "worse", "undecided"}
    assert set(comparisons["information"]) == {"planned", "realized"}
    assert "svi" in set(comparisons.filter(pl.col("method") == "amortized")["reference"])
    assert set(comparisons.filter(pl.col("method") == "svi")["reference"]) == {"svi (base prior)"}
    assert (comparisons["low"] <= comparisons["high"]).all()


@pytest.mark.slow
def test_the_daily_scores_count_every_cell_once(results: Path) -> None:
    daily = pl.read_parquet(results / "scores_daily.parquet")
    amortized = daily.filter(
        pl.col("method") == "amortized", pl.col("k") == 7, pl.col("information") == "planned"
    )
    assert amortized["cells"].sum() == 3 * 4
    assert set(amortized["horizon_day"]) == {1, 2, 3, 4}


@pytest.mark.slow
def test_both_inference_routes_are_timed_for_one_series_and_for_all(results: Path) -> None:
    timings = json.loads((results / "timings.json").read_text())
    assert set(timings) == {"1_series", "3_series"}
    assert all(seconds > 0 for batch in timings.values() for seconds in batch.values())


@pytest.mark.slow
def test_the_checks_cover_the_identified_demand_level(results: Path) -> None:
    calibration = pl.read_parquet(results / "simulated_calibration.parquet")
    assert "demand_level" in set(calibration["variable"])
    assert set(calibration["method"]) == {"amortized", "svi"}
    assert calibration["coverage_90"].is_between(0.0, 1.0).all()
