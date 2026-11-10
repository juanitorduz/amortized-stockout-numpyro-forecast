"""A run of the pipeline stages on a small generated panel."""

import importlib.util
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest
from conftest import make_raw

SCRIPT = Path(__file__).parents[1] / "scripts" / "run.py"
FORECAST_STAGES = ("warm", "train", "amortized", "refit", "nixtla", "lightgbm")
OTHER_STAGES = ("recovery", "checks", "timing", "score")
NUM_COLD, HORIZON = 3, 4


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run"] = module
    spec.loader.exec_module(module)
    return module


def _run_stages(
    run: ModuleType, directory: Path, stages: tuple[str, ...], *, scramble_future: bool
) -> Path:
    cfg = run.Config(
        origin=24,
        dynamics=("base",),
        network_seeds=1,
        svi_seeds=1,
        n_series=10,
        n_cold=NUM_COLD,
        horizon=HORIZON,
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
        patch.chdir(directory)
        patch.setattr(run, "load_raw", make_raw(n_series=12, n_days=30).lazy)
        patch.setattr(run, "current_commit", lambda: "none")
        patch.setattr(run, "JAX_WORKERS", 1)
        run.stage_panel(cfg)
        if scramble_future:
            path = cfg.outputs / "panel.parquet"
            panel = pl.read_parquet(path)
            first_forecast_day = panel.select(pl.col("ds").min()).item() + timedelta(days=24)
            ahead = pl.col("ds") >= first_forecast_day
            panel.with_columns(
                pl.when(ahead).then(pl.col("y") * 7.0 + 3.0).otherwise(pl.col("y")).alias("y")
            ).write_parquet(path)
        for stage in stages:
            run.STAGES[stage](cfg)
        return directory


@pytest.fixture(scope="module")
def study(run: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run every stage but the one that needs the Chronos-2 weights."""
    directory = tmp_path_factory.mktemp("study")
    return _run_stages(run, directory, (*FORECAST_STAGES, *OTHER_STAGES), scramble_future=False)


@pytest.fixture(scope="module")
def results(study: Path) -> Path:
    return study / "results" / "origin_24"


@pytest.fixture(scope="module")
def forecasts(study: Path) -> Path:
    return study / "outputs" / "origin_24" / "forecasts"


def test_the_windows_handed_to_the_methods_do_not_depend_on_hidden_sales(
    run: ModuleType,
    panel: pl.DataFrame,
    origin: date,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        loaded = run.load_study(cfg)
        context, ahead = run.cold_windows(loaded, cfg, k)
        inputs.append((loaded, context, ahead, run.warm_history(loaded)))
    (first, context, ahead, warm), (second, other_context, other_ahead, other_warm) = inputs

    assert context.equals(other_context)
    assert all(ahead[name].equals(other_ahead[name]) for name in ahead)
    assert warm.equals(other_warm)
    assert set(warm["split"]) == {"warm"}
    assert warm["ds"].max() < origin
    np.testing.assert_array_equal(first.warm.sales, second.warm.sales)
    np.testing.assert_array_equal(first.scale, second.scale)
    assert first.default_availability == second.default_availability


def test_stream_gives_every_job_its_own_key(run: ModuleType) -> None:
    cfg = run.CONFIGS[62]
    jobs = [("refit", 0, 3, 0), ("refit", 0, 3, 1), ("refit", 1, 3, 0), ("checks", 0, 3)]
    keys = [tuple(np.asarray(run.stream(cfg, *job)).tolist()) for job in jobs]
    assert len(set(keys)) == len(jobs)
    assert keys == [tuple(np.asarray(run.stream(cfg, *job)).tolist()) for job in jobs]


def test_score_refuses_a_stage_of_another_commit(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = run.CONFIGS[62]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    run.write_json(cfg.outputs / "stages" / "warm.json", run.provenance(cfg) | {"seconds": 2.5})
    assert run.stage_seconds(cfg) == {"warm": 2.5}

    monkeypatch.setattr(run, "current_commit", lambda: "second")
    with pytest.raises(RuntimeError, match="warm"):
        run.stage_seconds(cfg)


def test_score_refuses_a_stage_of_another_configuration(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    cfg = run.CONFIGS[62]
    longer = replace(cfg, refit_steps=cfg.refit_steps + 1)
    run.write_json(cfg.outputs / "stages" / "refit.json", run.provenance(cfg) | {"seconds": 1.0})
    with pytest.raises(RuntimeError, match="refit"):
        run.stage_seconds(longer)


@pytest.mark.slow
def test_no_forecast_depends_on_the_sales_of_the_forecast_days(
    run: ModuleType, forecasts: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    directory = tmp_path_factory.mktemp("scrambled")
    scrambled = _run_stages(run, directory, FORECAST_STAGES, scramble_future=True)
    names = sorted(path.name for path in forecasts.glob("*.parquet"))
    assert names == ["amortized.parquet", "lightgbm.parquet", "nixtla.parquet", "svi.parquet"]
    for name in names:
        other = pl.read_parquet(scrambled / "outputs" / "origin_24" / "forecasts" / name)
        assert pl.read_parquet(forecasts / name).equals(other), name


@pytest.mark.slow
def test_every_run_is_scored_on_every_cold_series(run: ModuleType, results: Path) -> None:
    scores = pl.read_parquet(results / "scores_series.parquet")
    series_per_run = scores.group_by(run.RUN).agg(pl.col("unique_id").n_unique())

    assert (series_per_run["unique_id"] == NUM_COLD).all()
    assert np.isfinite(scores["crps"].to_numpy()).all()
    assert (scores["crps"] >= 0).all()
    lengths = {
        method: set(scores.filter(pl.col("method") == method)["k"])
        for method in ("amortized", "svi", "LightGBM", "Naive", "population", "prior")
    }
    assert lengths == {
        "amortized": {3, 7},
        "svi": {3, 7, 24},
        "LightGBM": {3, 7},
        "Naive": {3, 7, 24},
        "population": {0},
        "prior": {0},
    }


@pytest.mark.slow
def test_the_verdicts_follow_the_rule_on_the_stored_intervals(results: Path) -> None:
    comparisons = pl.read_parquet(results / "comparisons.parquet")
    margin = 0.02 * pl.col("reference_score")
    rule = (
        pl.when(pl.col("high") < 0)
        .then(pl.lit("better"))
        .when(pl.col("low") > 0)
        .then(pl.lit("worse"))
        .when(pl.col("high") < margin)
        .then(pl.lit("not worse"))
        .otherwise(pl.lit("undecided"))
    )
    assert comparisons.select((pl.col("verdict") == rule).all()).item()
    assert set(comparisons["k"]) == {"all", "3", "7"}
    assert set(comparisons.filter(pl.col("method") == "svi")["reference"]) == {"svi (base prior)"}
    amortized = comparisons.filter(pl.col("method") == "amortized", pl.col("k") == "all")
    assert {"svi", "LightGBM", "Naive"} <= set(amortized["reference"])


@pytest.mark.slow
def test_the_scores_by_horizon_agree_with_the_scores_by_series(results: Path) -> None:
    one_run = (
        (pl.col("method") == "amortized")
        & (pl.col("k") == 7)
        & (pl.col("information") == "planned")
    )
    by_horizon = pl.read_parquet(results / "scores_horizon.parquet").filter(one_run)
    by_series = pl.read_parquet(results / "scores_series.parquet").filter(one_run)

    assert by_horizon["cells"].sum() == NUM_COLD * HORIZON
    mean_score = by_horizon.select(pl.col("crps_sum").sum() / pl.col("cells").sum()).item()
    assert mean_score == pytest.approx(by_series["crps"].mean())
    assert (by_horizon["covered"] <= by_horizon["cells"]).all()


@pytest.mark.slow
def test_only_the_methods_that_read_the_inputs_differ_between_the_information_sets(
    forecasts: Path,
) -> None:
    stored = pl.concat(
        [pl.read_parquet(path) for path in sorted(forecasts.glob("*.parquet"))],
        how="diagonal_relaxed",
    ).filter(pl.col("k") == 7, pl.col("seed") == 0, pl.col("dynamics").is_in(["base", "none"]))
    medians = {
        (method, information): stored.filter(
            pl.col("method") == method, pl.col("information") == information
        )
        .sort("unique_id", "ds")["q50"]
        .to_numpy()
        for method in ("Naive", "amortized", "svi", "LightGBM")
        for information in ("planned", "realized")
    }
    np.testing.assert_array_equal(medians["Naive", "planned"], medians["Naive", "realized"])
    for method in ("amortized", "svi", "LightGBM"):
        assert not np.allclose(medians[method, "planned"], medians[method, "realized"]), method
