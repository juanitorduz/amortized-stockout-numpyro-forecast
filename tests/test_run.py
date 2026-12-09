"""The helpers of the pipeline script and one run of every stage on a small generated panel."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl
import pytest
from conftest import FIRST_DAY, SCRIPT, make_raw, run_small_study, small_config

from src.benchmarks import CHRONOS_AHEAD, CHRONOS_REPEATED, COVARIATES
from src.data import PLAN_WINDOW
from src.evaluation import Comparison, verdict

STAGES = (
    "warm",
    "recovery",
    "train",
    "checks",
    "amortized",
    "refit",
    "timing",
    "nixtla",
    "lightgbm",
    "chronos",
    "score",
)
NUM_COLD, HORIZON = 4, 11


class Recorder:
    """Stands in for a stage: records the origin it is called for, and fails on request."""

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.fails = False

    def __call__(self, cfg: Any) -> None:
        self.calls.append(cfg.origin)
        if self.fails:
            msg = "the stage failed"
            raise ValueError(msg)


def _write_records(run: ModuleType, cfg: Any) -> None:
    """Write the record of every stage and an empty file per forecasting stage."""
    for stage in run.STAGES:
        run.write_json(
            cfg.outputs / "stages" / f"{stage}.json", run.provenance(cfg) | {"seconds": 2.5}
        )
    for name in run.STAGE_FORECASTS.values():
        path = cfg.outputs / "forecasts" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"method": [name]}).write_parquet(path)


def _refuse_git(*arguments: str, root: Path) -> str:
    """Stand in for `git` where the commit must not come from a repository."""
    msg = f"git {' '.join(arguments)} was called in {root}"
    raise AssertionError(msg)


@pytest.fixture(scope="module")
def cfg(run: ModuleType) -> Any:
    """Two treatments of the dynamics, two networks each, and a horizon that reaches every third."""
    return small_config(run, dynamics=("base", "fitted"), network_seeds=2, horizon=HORIZON)


@pytest.fixture(scope="module")
def study(run: ModuleType, cfg: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run every stage, with a stand-in for the Chronos-2 weights."""
    directory = tmp_path_factory.mktemp("study")
    return run_small_study(run, directory, cfg, STAGES, make_raw(n_series=12, n_days=36))


@pytest.fixture(scope="module")
def results(study: Path) -> Path:
    return study / "results" / "origin_24"


@pytest.fixture(scope="module")
def forecasts(study: Path) -> pl.DataFrame:
    paths = sorted((study / "outputs" / "origin_24" / "forecasts").glob("*.parquet"))
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")


def test_the_windows_handed_to_the_methods_do_not_depend_on_hidden_sales(
    run: ModuleType,
    panel: pl.DataFrame,
    origin: date,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = run.Config(origin=20, dynamics=("base",), n_cold=2, horizon=5)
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


def test_the_inputs_ahead_of_the_warm_series_hold_no_sales_and_the_plan_of_one_week(
    run: ModuleType,
    panel: pl.DataFrame,
    origin: date,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = run.Config(origin=20, dynamics=("base",), n_cold=2, horizon=5)
    monkeypatch.chdir(tmp_path)
    cfg.outputs.mkdir(parents=True)
    panel.write_parquet(cfg.outputs / "panel.parquet")
    loaded = run.load_study(cfg)
    ahead = run.warm_inputs_ahead(loaded, cfg)
    warm = panel.filter(pl.col("split") == "warm")
    week_before = pl.col("ds").is_between(
        origin - timedelta(days=PLAN_WINDOW), origin, closed="left"
    )
    plan = (
        warm.filter(week_before)
        .group_by("unique_id")
        .agg(pl.col("availability").mean().alias("plan"))
    )
    forecast_days = pl.col("ds").is_between(
        origin, origin + timedelta(days=cfg.horizon), closed="left"
    )
    recorded = warm.filter(forecast_days).sort("unique_id", "ds")

    for frame in ahead.values():
        assert frame["y"].null_count() == frame.height
        assert frame.height == warm["unique_id"].n_unique() * cfg.horizon
        assert frame["ds"].min() == origin
    planned = ahead["planned"].join(plan, on="unique_id")
    assert planned["availability"].to_list() == pytest.approx(planned["plan"].to_list())
    realized = ahead["realized"].sort("unique_id", "ds")
    assert realized["availability"].to_list() == recorded["availability"].to_list()


def test_stream_gives_every_job_of_every_origin_its_own_key(run: ModuleType) -> None:
    jobs = [
        ("refit", 0, 3, 0),
        ("refit", 0, 3, 1),
        ("refit", 1, 3, 0),
        ("checks", 0, 3),
        ("recovery", 0),
        ("train", 0),
        ("amortized", 0),
    ]
    keys = [
        tuple(np.asarray(run.stream(run.CONFIGS[origin], *job)).tolist())
        for origin in run.CONFIGS
        for job in jobs
    ]
    assert len(set(keys)) == len(jobs) * len(run.CONFIGS)
    again = tuple(np.asarray(run.stream(run.CONFIGS[62], *jobs[0])).tolist())
    assert again == keys[2 * len(jobs)]


def test_the_networks_of_two_origins_do_not_share_a_seed(run: ModuleType) -> None:
    seeds = {
        origin: [run.integer_seed(run.stream(cfg, "train", 1, seed)) for seed in range(5)]
        for origin, cfg in run.CONFIGS.items()
    }
    every_seed = [seed for per_origin in seeds.values() for seed in per_origin]
    assert len(set(every_seed)) == len(every_seed)
    assert all(0 <= seed < 2**31 for seed in every_seed)
    assert seeds[62] == [
        run.integer_seed(run.stream(run.CONFIGS[62], "train", 1, s)) for s in range(5)
    ]


def test_the_thirds_of_the_horizon_split_the_14_days_into_5_5_and_4(run: ModuleType) -> None:
    days = pl.DataFrame({"day": list(range(14))})
    thirds = days.select(run.horizon_tercile(pl.col("day")).alias("third"))["third"].to_list()
    assert thirds == [1] * 5 + [2] * 5 + [3] * 4


def test_the_loss_change_compares_the_last_100_steps_with_the_start_of_the_last_5_percent(
    run: ModuleType,
) -> None:
    losses = np.concatenate([np.full(3_800, 10.0), np.full(100, 2.0), np.full(100, 1.0)])
    assert run.loss_change(losses) == pytest.approx(-0.5)
    assert run.loss_change(np.full(4_000, 3.0)) == pytest.approx(0.0)


def test_the_mismatch_of_repeated_inputs_is_counted_per_input(run: ModuleType) -> None:
    """One series: the last day has availability 0.5 and no holiday; two forecast days follow."""
    constant = dict.fromkeys(set(COVARIATES) - {"availability", "holiday_flag"}, 0.0)
    train = pl.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": [FIRST_DAY, FIRST_DAY + timedelta(days=1)],
            "availability": [1.0, 0.5],
            "holiday_flag": [1.0, 0.0],
            **constant,
        }
    )
    ahead = pl.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": [FIRST_DAY + timedelta(days=2), FIRST_DAY + timedelta(days=3)],
            "availability": [0.5, 1.0],
            "holiday_flag": [1.0, 1.0],
            **constant,
        }
    )
    expected = dict.fromkeys(COVARIATES, 0.0) | {"availability": 0.5, "holiday_flag": 1.0}
    assert run.repeated_input_mismatch(train, ahead) == expected


def test_the_commit_is_marked_when_the_code_differs_from_it(
    run: ModuleType, tmp_path: Path
) -> None:
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.com")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "module.py").write_text("first\n")
    (tmp_path / "tests" / "test_module.py").write_text("first\n")
    run.git("init", "--quiet", root=tmp_path)
    run.git("add", ".", root=tmp_path)
    run.git(
        *identity, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "first", root=tmp_path
    )
    commit = run.git("log", "-1", "--format=%H", root=tmp_path)

    assert run.current_commit(tmp_path) == commit
    (tmp_path / "tests" / "test_module.py").write_text("second\n")
    assert run.current_commit(tmp_path) == commit
    (tmp_path / "src" / "module.py").write_text("second\n")
    one_change = run.current_commit(tmp_path)
    (tmp_path / "src" / "module.py").write_text("third\n")
    another_change = run.current_commit(tmp_path)
    assert one_change.startswith(f"{commit}-dirty-")
    assert another_change.startswith(f"{commit}-dirty-")
    assert one_change != another_change
    (tmp_path / "src" / "module.py").write_text("first\n")
    assert run.current_commit(tmp_path) == commit
    (tmp_path / "src" / "new_module.py").write_text("not tracked\n")
    assert run.current_commit(tmp_path).startswith(f"{commit}-dirty-")


def test_the_commit_of_the_launcher_replaces_the_one_of_git(
    run: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDY_COMMIT", "abc")
    monkeypatch.setattr(run, "git", _refuse_git)
    assert run.current_commit() == "abc"


@pytest.mark.parametrize(("platforms", "workers"), [("cuda,cpu", "1"), (None, "3")])
def test_one_jax_worker_when_jax_runs_on_cuda(platforms: str | None, workers: str) -> None:
    environment = os.environ | {"PYTHONPATH": str(SCRIPT.parents[1])}
    environment.pop("JAX_PLATFORMS", None)
    if platforms is not None:
        environment["JAX_PLATFORMS"] = platforms
    printed = subprocess.run(
        [sys.executable, "-c", "import run; print(run.JAX_WORKERS)"],
        cwd=SCRIPT.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert printed.splitlines()[-1] == workers


def test_a_stage_runs_once_at_an_origin_that_is_not_the_development_origin(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Recorder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "panel", stage)
    monkeypatch.setitem(run.STAGES, "warm", stage)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    final, development = run.CONFIGS[76], run.CONFIGS[62]

    run.run_stage(final, "panel")
    with pytest.raises(RuntimeError, match="--force"):
        run.run_stage(final, "panel")
    run.run_stage(final, "warm")
    assert stage.calls == [76, 76]
    run.run_stage(final, "panel", force=True)
    run.run_stage(development, "panel")
    run.run_stage(development, "panel")
    assert stage.calls == [76, 76, 76, 62, 62]

    log = run.run_log(final)
    assert [(line["stage"], line["forced"]) for line in log] == [
        ("panel", False),
        ("warm", False),
        ("panel", True),
    ]
    assert {line["commit"] for line in log} == {"first"}
    assert [line["forced"] for line in run.run_log(development)] == [False, False]
    record = json.loads((final.outputs / "stages" / "warm.json").read_text())
    assert record["commit"] == "first"
    assert record["origin"] == 76


def test_score_reads_the_seconds_of_every_stage_but_its_own(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = run.CONFIGS[62]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    _write_records(run, cfg)
    stages = [name for name in run.STAGES if name != "score"]
    assert run.stage_seconds(cfg) == dict.fromkeys(stages, 2.5)


def test_score_refuses_a_stage_of_another_commit(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = run.CONFIGS[62]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    _write_records(run, cfg)
    monkeypatch.setattr(run, "current_commit", lambda: "second")
    run.write_json(cfg.outputs / "stages" / "warm.json", run.provenance(cfg) | {"seconds": 1.0})
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    with pytest.raises(RuntimeError, match=r"\['warm'\] ran at another commit"):
        run.stage_seconds(cfg)


def test_score_refuses_a_stage_of_another_configuration(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    cfg = run.CONFIGS[62]
    _write_records(run, cfg)
    longer = replace(cfg, refit_steps=cfg.refit_steps + 1)
    run.write_json(
        cfg.outputs / "stages" / "refit.json", run.provenance(longer) | {"seconds": 1.0}
    )
    with pytest.raises(RuntimeError, match=r"\['refit'\] ran at another commit or configuration"):
        run.stage_seconds(cfg)


def test_the_full_panel_changes_three_sizes_and_the_directories(run: ModuleType) -> None:
    full, top = run.config_for(62, "full"), run.config_for(62, "top_1k")
    assert (full.n_series, full.n_cold, full.check_simulations) == (50_000, 10_000, 100_000)
    assert full.results == Path("results/full/origin_62")
    assert full.outputs == Path("outputs/full/origin_62")
    assert top == run.CONFIGS[62]
    assert (top.results, top.outputs) == (Path("results/origin_62"), Path("outputs/origin_62"))
    assert (
        replace(full, panel="top_1k", n_series=1_000, n_cold=200, check_simulations=2_000) == top
    )
    assert full.check_simulations // full.n_cold == top.check_simulations // top.n_cold == 10


def test_score_refuses_a_stage_of_another_panel(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    cfg = run.CONFIGS[62]
    _write_records(run, cfg)
    assert {"panel", "n_series", "n_cold", "check_simulations"} <= set(run.provenance(cfg))
    full = replace(cfg, panel="full")
    run.write_json(cfg.outputs / "stages" / "warm.json", run.provenance(full) | {"seconds": 1.0})
    with pytest.raises(RuntimeError, match=r"\['warm'\] ran at another commit or configuration"):
        run.stage_seconds(cfg)


def test_a_capped_panel_has_a_finite_log_scale_for_every_warm_series(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    series = (pl.col("store_id") == 100) & (pl.col("product_id") == 7)
    before_origin = pl.col("dt") < (FIRST_DAY + timedelta(days=24)).isoformat()
    raw = make_raw(n_series=12, n_days=36).with_columns(
        pl.when(series & before_origin)
        .then(0.0)
        .otherwise(pl.col("sale_amount"))
        .alias("sale_amount")
    )
    cfg = small_config(run, n_series=50)
    run_small_study(run, tmp_path, cfg, (), raw)
    training = (
        raw.filter(before_origin)
        .group_by("store_id", "product_id")
        .agg(
            pl.col("sale_amount").sum().alias("total"), pl.col("sale_amount").mean().alias("mean")
        )
        .select(
            pl.concat_str(["store_id", "product_id"], separator="::").alias("unique_id"),
            "total",
            "mean",
        )
    )
    sold = training.filter(pl.col("total") > 0).height

    monkeypatch.chdir(tmp_path)
    assert json.loads((cfg.results / "panel.json").read_text())["series"] == sold == 11
    assert "100::7" not in pl.read_parquet(cfg.outputs / "panel.parquet")["unique_id"]
    study = run.load_study(cfg)
    assert np.isfinite(np.log(study.scale)).all()
    means = dict(training.select("unique_id", "mean").iter_rows())
    expected = [means[unique_id] for unique_id in study.warm.unique_id]
    assert study.scale.tolist() == pytest.approx(expected, rel=1e-5)


def test_a_stage_that_failed_is_not_logged_and_runs_again_without_force(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Recorder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "warm", stage)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    final = run.CONFIGS[76]

    stage.fails = True
    with pytest.raises(ValueError, match="the stage failed"):
        run.run_stage(final, "warm")
    assert run.run_log(final) == []
    assert not (final.outputs / "stages" / "warm.json").exists()

    stage.fails = False
    run.run_stage(final, "warm")
    assert stage.calls == [76, 76]
    assert [line["stage"] for line in run.run_log(final)] == ["warm"]


def test_a_stage_is_refused_when_the_code_changes_while_it_runs(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits = iter(["first", "second"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "warm", Recorder())
    monkeypatch.setattr(run, "current_commit", lambda: next(commits))

    with pytest.raises(RuntimeError, match="the code changed while the stage warm ran"):
        run.run_stage(run.CONFIGS[76], "warm")
    assert run.run_log(run.CONFIGS[76]) == []


@pytest.mark.parametrize(
    ("removed", "added", "message"),
    [
        ("stages/lightgbm.json", None, r"\['lightgbm'\] have no record"),
        (None, "forecasts/copied.parquet", "copied"),
        ("forecasts/chronos.parquet", None, "are not those of the stages"),
    ],
)
def test_score_writes_no_table_from_outputs_it_cannot_trace(
    run: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    removed: str | None,
    added: str | None,
    message: str,
) -> None:
    cfg = run.CONFIGS[62]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    _write_records(run, cfg)
    if removed is not None:
        (cfg.outputs / removed).unlink()
    if added is not None:
        shutil.copy(cfg.outputs / "forecasts" / "svi.parquet", cfg.outputs / added)

    with pytest.raises(RuntimeError, match=message):
        run.stage_score(cfg)
    assert not cfg.results.exists()


@pytest.mark.slow
def test_the_cold_series_spread_over_two_products_of_unequal_size(results: Path) -> None:
    scores = pl.read_parquet(results / "scores_series.parquet")
    cold = scores.select("unique_id", "product_id").unique()
    sizes = cold.group_by("product_id").len().sort("len")["len"].to_list()
    panel = json.loads((results / "panel.json").read_text())

    assert sizes == [1, 3]
    assert (panel["cold"], panel["cold_products"]) == (NUM_COLD, 2)
    assert panel["share_of_cold_series_in_top_five_products"] == 1.0
    assert panel["post_launch_days_before_origin"] == 12


@pytest.mark.slow
def test_every_run_is_scored_on_every_cold_series(run: ModuleType, results: Path) -> None:
    scores = pl.read_parquet(results / "scores_series.parquet")
    series_per_run = scores.group_by(run.RUN).agg(pl.col("unique_id").n_unique())

    assert (series_per_run["unique_id"] == NUM_COLD).all()
    assert np.isfinite(scores["crps"].to_numpy()).all()
    assert (scores["crps"] >= 0).all()
    methods = ("amortized", "svi", "LightGBM", "Naive", "population", "prior", CHRONOS_AHEAD)
    lengths = {method: set(scores.filter(pl.col("method") == method)["k"]) for method in methods}
    assert lengths == {
        "amortized": {3, 7},
        "svi": {3, 7, 24},
        "LightGBM": {3, 7},
        "Naive": {3, 7, 24},
        "population": {0},
        "prior": {0},
        CHRONOS_AHEAD: {3, 7, 24},
    }
    seeds = (
        scores.filter(pl.col("method") == "amortized")
        .group_by("dynamics")
        .agg(pl.col("seed").n_unique())
    )
    assert dict(seeds.iter_rows()) == {"base": 2, "fitted": 2}


@pytest.mark.slow
def test_the_verdicts_are_those_of_the_rule_of_the_package(results: Path) -> None:
    comparisons = pl.read_parquet(results / "comparisons.parquet")
    expected = [
        verdict(
            Comparison(
                difference=row["difference"],
                low=row["low"],
                high=row["high"],
                reference=row["reference_score"],
            )
        )
        for row in comparisons.iter_rows(named=True)
    ]
    assert comparisons["verdict"].to_list() == expected
    assert set(comparisons["k"]) == {"all", "3", "7"}
    assert set(comparisons.filter(pl.col("method") == "svi")["reference"]) == {"svi (base prior)"}
    amortized = comparisons.filter(pl.col("method") == "amortized", pl.col("k") == "all")
    references = {"svi", "LightGBM", "Naive", CHRONOS_REPEATED, CHRONOS_AHEAD}
    assert references <= set(amortized["reference"])


@pytest.mark.slow
def test_a_comparison_is_the_difference_of_the_seed_means_of_the_first_treatment(
    results: Path,
) -> None:
    """Recompute amortized against LightGBM under planned availability from the series scores."""
    scores = pl.read_parquet(results / "scores_series.parquet").filter(
        pl.col("information") == "planned", pl.col("k").is_in([3, 7])
    )
    reference = scores.filter(pl.col("method") == "LightGBM").select("unique_id", "k", "crps")
    difference = {}
    for dynamics in ("base", "fitted"):
        ours = (
            scores.filter(pl.col("method") == "amortized", pl.col("dynamics") == dynamics)
            .group_by("unique_id", "k")
            .agg(pl.col("crps").mean())
        )
        paired = ours.join(reference, on=["unique_id", "k"], suffix="_reference")
        difference[dynamics] = paired.select(
            (pl.col("crps") - pl.col("crps_reference")).mean()
        ).item()
    stored = pl.read_parquet(results / "comparisons.parquet").filter(
        pl.col("information") == "planned",
        pl.col("k") == "all",
        pl.col("method") == "amortized",
        pl.col("reference") == "LightGBM",
    )

    assert sorted(stored["cluster"]) == ["product_id", "unique_id"]
    assert stored["difference"].to_list() == pytest.approx([difference["base"]] * 2)
    assert abs(difference["base"] - difference["fitted"]) > 1e-6
    by_cluster = dict(zip(stored["cluster"], stored["high"] - stored["low"], strict=True))
    assert by_cluster["product_id"] != by_cluster["unique_id"]


@pytest.mark.slow
def test_the_scores_by_horizon_agree_with_the_scores_by_series(results: Path) -> None:
    one_run = (
        (pl.col("method") == "amortized")
        & (pl.col("dynamics") == "base")
        & (pl.col("seed") == 1)
        & (pl.col("k") == 7)
        & (pl.col("information") == "planned")
    )
    by_horizon = pl.read_parquet(results / "scores_horizon.parquet").filter(one_run)
    by_series = pl.read_parquet(results / "scores_series.parquet").filter(one_run)

    cells = by_horizon.group_by("tercile").agg(pl.col("cells").sum()).sort("tercile")
    assert cells["cells"].to_list() == [5 * NUM_COLD, 5 * NUM_COLD, NUM_COLD]
    mean_score = by_horizon.select(pl.col("crps_sum").sum() / pl.col("cells").sum()).item()
    assert mean_score == pytest.approx(by_series["crps"].mean())
    assert (by_horizon["covered"] <= by_horizon["cells"]).all()


@pytest.mark.slow
def test_the_tails_account_for_every_cell_of_every_run(run: ModuleType, results: Path) -> None:
    tails = pl.read_parquet(results / "scores_tails.parquet")
    horizon = pl.read_parquet(results / "scores_horizon.parquet")
    per_run = tails.group_by(run.RUN).agg(pl.col("cells", "covered").sum()).sort(run.RUN)
    expected = horizon.group_by(run.RUN).agg(pl.col("cells", "covered").sum()).sort(run.RUN)

    assert per_run.equals(expected)
    assert (per_run["cells"] == NUM_COLD * HORIZON).all()
    assert set(tails["tercile"]) == {1, 2, 3}
    assert set(tails["stratum"]) == set(horizon["stratum"])
    by_third = tails.group_by([*run.RUN, "tercile"]).agg(pl.col("cells").sum())
    assert set(by_third["cells"]) == {5 * NUM_COLD, NUM_COLD}
    assert (tails["covered"] + tails["below"] + tails["above"] == tails["cells"]).all()
    assert tails.filter(pl.col("lower_at_zero"))["below"].sum() == 0
    assert (tails["zero_width"] <= tails["cells"]).all()


@pytest.mark.slow
def test_only_the_methods_that_read_the_inputs_differ_between_the_information_sets(
    forecasts: pl.DataFrame,
) -> None:
    stored = forecasts.filter(
        pl.col("k") == 7, pl.col("seed") == 0, pl.col("dynamics").is_in(["base", "none"])
    )
    readers = (
        "amortized",
        "svi",
        "LightGBM",
        "Chronos-2 + covariates",
        CHRONOS_REPEATED,
        CHRONOS_AHEAD,
    )
    medians = {
        (method, information): stored.filter(
            pl.col("method") == method, pl.col("information") == information
        )
        .sort("unique_id", "ds")["q50"]
        .to_numpy()
        for method in ("Naive", "Chronos-2", *readers)
        for information in ("planned", "realized")
    }
    for method in ("Naive", "Chronos-2"):
        np.testing.assert_array_equal(medians[method, "planned"], medians[method, "realized"])
    for method in readers:
        assert not np.allclose(medians[method, "planned"], medians[method, "realized"]), method
    assert not np.allclose(medians[CHRONOS_REPEATED, "planned"], medians[CHRONOS_AHEAD, "planned"])


@pytest.mark.slow
def test_every_stage_is_logged_once_and_recorded_at_one_commit(
    run: ModuleType, results: Path
) -> None:
    log = [json.loads(line) for line in (results / "runs.jsonl").read_text().splitlines()]
    config = json.loads((results / "config.json").read_text())
    chronos = json.loads((results / "chronos.json").read_text())
    mismatch = chronos["share_of_warm_cells_where_the_repeated_input_differs"]

    assert [line["stage"] for line in log] == list(run.STAGES)
    assert {line["commit"] for line in log} == {config["commit"]}
    assert not any(line["forced"] for line in log)
    assert list(config["stage_seconds"]) == [name for name in run.STAGES if name != "score"]
    assert set(mismatch) == {"planned", "realized"}
    assert all(0.0 <= share <= 1.0 for shares in mismatch.values() for share in shares.values())
    assert mismatch["realized"]["availability"] > 0.0
