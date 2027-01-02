"""The helpers of the pipeline script and one run of every stage on a small generated panel."""

import json
import shutil
from collections.abc import Callable
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl
import pytest
from conftest import FIRST_DAY, make_raw, run_small_study, small_config

from src.amortizer import summary_distances
from src.data import PLAN_WINDOW, forecast_window
from src.evaluation import comparison_verdict
from src.names import COVARIATES, TARGETS, Coordinate, Method
from src.types import Comparison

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
    "counterfactual",
    "counterfactual_chronos",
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


def _study_files() -> set[Path]:
    return {
        path
        for folder in ("outputs", "results")
        for path in Path(folder).rglob("*")
        if path.is_file()
    }


def _run_stage_with_its_inputs_only(
    run_stage: Callable[..., None],
    requires: dict[str, tuple[str, ...]],
    written: dict[str, set[Path]],
    cfg: Any,
    stage: str,
) -> None:
    """Run a stage while the files of the stages it does not name in ``REQUIRES`` are hidden."""
    hidden = [
        path for other, paths in written.items() if other not in requires[stage] for path in paths
    ]
    for path in hidden:
        path.rename(path.with_name(f"{path.name}-hidden"))
    before = _study_files()
    try:
        run_stage(cfg, stage)
        written[stage] = _study_files() - before
    finally:
        for path in hidden:
            path.with_name(f"{path.name}-hidden").rename(path)


def _write_records(run: ModuleType, cfg: Any) -> None:
    """Write the record of every stage and an empty file per forecasting stage."""
    for stage in run.STAGES:
        run.write_json(
            cfg.outputs / "stages" / f"{stage}.json", run.stage_provenance(cfg) | {"seconds": 2.5}
        )
    for name in run.STAGE_FORECASTS.values():
        path = cfg.outputs / "forecasts" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"method": [name]}).write_parquet(path)


@pytest.fixture(scope="module")
def cfg(run: ModuleType) -> Any:
    """Two treatments of the dynamics, two networks each, and a horizon that reaches every third."""
    return small_config(run, dynamics=("base", "fitted"), network_seeds=2, horizon=HORIZON)


@pytest.fixture(scope="module")
def study(run: ModuleType, cfg: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run every stage, with a stand-in for the Chronos-2 weights.

    A stage finds only the files of the stages it names in ``REQUIRES``: the
    launcher on Modal starts it as soon as those have passed.
    """
    directory = tmp_path_factory.mktemp("study")
    isolated = partial(_run_stage_with_its_inputs_only, run.run_stage, run.REQUIRES, {})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "run_stage", isolated)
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


def test_the_inputs_ahead_of_the_warm_series_hold_the_plan_of_one_week_or_the_record(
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
    ahead = run.warm_inputs_ahead(run.load_study(cfg), cfg)
    warm = panel.filter(pl.col("split") == "warm")
    week_before = pl.col("ds").is_between(
        origin - timedelta(days=PLAN_WINDOW), origin, closed="left"
    )
    plan = (
        warm.filter(week_before)
        .group_by("unique_id")
        .agg(pl.col("availability").mean().alias("plan"))
    )
    planned = ahead["planned"].join(plan, on="unique_id")
    recorded = forecast_window(warm, origin, cfg.horizon)

    assert planned.height == recorded.height
    assert planned["availability"].to_list() == pytest.approx(planned["plan"].to_list())
    assert ahead["realized"].drop("y").equals(recorded.drop("y"))


def test_job_key_gives_every_job_of_every_origin_its_own_key(run: ModuleType) -> None:
    jobs = [
        ("refit", 0, 3, 0),
        ("refit", 0, 3, 1),
        ("refit", 1, 3, 0),
        ("checks", 0, 3),
        ("recovery", 0),
        ("train", 0),
        ("amortized", 0),
    ]
    keys = [run.job_key(cfg, *job) for cfg in run.CONFIGS.values() for job in jobs]
    assert len({tuple(np.asarray(key).tolist()) for key in keys}) == len(keys)
    assert len({run.integer_seed(key) for key in keys}) == len(keys)


def test_the_full_scenario_differs_from_the_plan_in_the_availability_alone(
    run: ModuleType,
) -> None:
    days = [FIRST_DAY + timedelta(days=day) for day in range(3)]
    plan = pl.DataFrame(
        {
            "unique_id": ["a"] * 3,
            "ds": days,
            "availability": [0.5, 0.6, 0.7],
            "activity_flag": [0.0, 1.0, 0.0],
        }
    )

    scenarios = run.counterfactual_scenarios({"planned": plan})

    assert scenarios["plan"].equals(plan)
    assert scenarios[run.FULL_AVAILABILITY]["availability"].to_list() == [1.0, 1.0, 1.0]
    assert scenarios[run.FULL_AVAILABILITY].drop("availability").equals(plan.drop("availability"))


def test_covered_series_are_counted_among_the_flagged_and_the_others(run: ModuleType) -> None:
    """Three series with a demand level between 0 and 1: the true one is 0.5, 2 and 0.5."""
    theta = np.zeros((3, 101, len(TARGETS)))
    theta[..., TARGETS.index(Coordinate.LEVEL)] = np.linspace(0.0, 1.0, 101)
    truth = np.zeros((3, len(TARGETS)))
    truth[:, TARGETS.index(Coordinate.LEVEL)] = [0.5, 2.0, 0.5]
    counts = run.count_covered_by_flag(np.array([True, True, False]), theta, truth)
    assert counts.rows() == [(False, 1, 1), (True, 2, 1)]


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
    run.run_git("init", "--quiet", root=tmp_path)
    run.run_git("add", ".", root=tmp_path)
    run.run_git(
        *identity, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "first", root=tmp_path
    )
    commit = run.run_git("log", "-1", "--format=%H", root=tmp_path)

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
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder is no repository, as in the container: git would fail there."""
    monkeypatch.setenv("STUDY_COMMIT", "abc")
    assert run.current_commit(tmp_path) == "abc"


def test_only_the_default_panel_writes_to_the_folders_of_version_1(run: ModuleType) -> None:
    results = {panel: run.config_for(62, panel).results for panel in run.PANELS}
    outputs = {panel: run.config_for(62, panel).outputs for panel in run.PANELS}
    assert run.config_for(62, "top_1k") == run.CONFIGS[62]
    assert (results["top_1k"], outputs["top_1k"]) == (
        Path("results/origin_62"),
        Path("outputs/origin_62"),
    )
    assert (results["top_5k"], outputs["top_5k"]) == (
        Path("results/v2/origin_62"),
        Path("outputs/v2/origin_62"),
    )
    assert (results["top_15k"], outputs["top_15k"]) == (
        Path("results/v3/origin_62"),
        Path("outputs/v3/origin_62"),
    )
    assert len(set(results.values())) == len(set(outputs.values())) == len(run.PANELS)


def test_every_stage_comes_after_the_stages_it_reads_from(run: ModuleType) -> None:
    stages = list(run.STAGES)
    assert list(run.REQUIRES) == stages
    for stage, needs in run.REQUIRES.items():
        assert all(stages.index(need) < stages.index(stage) for need in needs)


def test_a_stage_runs_once_at_an_origin_that_is_not_the_development_origin(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Recorder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "panel", stage)
    monkeypatch.setitem(run.STAGES, "warm", stage)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    final, development = run.CONFIGS[76], run.config_for(62, "top_5k")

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


def test_the_line_of_a_stage_goes_to_the_file_the_launcher_names(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two containers cannot add a line to one log at once, so each stage has its file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "panel", Recorder())
    monkeypatch.setitem(run.STAGES, "warm", Recorder())
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    final = run.CONFIGS[76]
    run.run_stage(final, "panel")

    monkeypatch.setenv("STAGE_LOG", str(tmp_path / "warm"))
    run.run_stage(final, "warm")
    assert [line["stage"] for line in run.run_log(final)] == ["panel"]
    assert json.loads((tmp_path / "warm").read_text())["stage"] == "warm"


def test_the_tables_of_version_1_are_not_written_again_at_the_development_origin(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Recorder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(run.STAGES, "panel", stage)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    run.run_stage(run.CONFIGS[62], "panel")
    with pytest.raises(RuntimeError, match="--force"):
        run.run_stage(run.CONFIGS[62], "panel")
    assert stage.calls == [62]


@pytest.mark.parametrize("changed", [{"commit": "second"}, {"refit_steps": 1}])
def test_score_refuses_a_stage_of_another_commit_or_configuration(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: dict[str, Any]
) -> None:
    cfg = run.CONFIGS[62]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "current_commit", lambda: "first")
    _write_records(run, cfg)
    record = run.stage_provenance(cfg) | {"seconds": 1.0} | changed
    run.write_json(cfg.outputs / "stages" / "warm.json", record)
    with pytest.raises(RuntimeError, match=r"\['warm'\] ran at another commit or configuration"):
        run.stage_seconds(cfg)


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
def test_the_panel_summary_counts_the_cold_products_and_the_days_after_the_launch(
    results: Path,
) -> None:
    panel = json.loads((results / "panel.json").read_text())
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
    methods = (
        "amortized",
        "svi (population prior)",
        "svi (base prior)",
        "LightGBM",
        "Naive",
        "population",
        "prior",
        Method.CHRONOS_AHEAD,
    )
    lengths = {method: set(scores.filter(pl.col("method") == method)["k"]) for method in methods}
    assert lengths == {
        "amortized": {3, 7},
        "svi (population prior)": {3, 7, 24},
        "svi (base prior)": {3, 7, 24},
        "LightGBM": {3, 7},
        "Naive": {3, 7, 24},
        "population": {0},
        "prior": {0},
        Method.CHRONOS_AHEAD: {3, 7, 24},
    }
    seeds = (
        scores.filter(pl.col("method") == "amortized")
        .group_by("dynamics")
        .agg(pl.col("seed").n_unique())
    )
    assert dict(seeds.iter_rows()) == {"base": 2, "fitted": 2}


@pytest.mark.slow
def test_the_comparisons_cover_every_context_and_reference(results: Path) -> None:
    comparisons = pl.read_parquet(results / "comparisons.parquet")
    columns = ["difference", "low", "high", "reference_score"]
    stored = [Comparison(*row) for row in comparisons.select(columns).iter_rows()]
    assert comparisons["verdict"].to_list() == [
        comparison_verdict(comparison) for comparison in stored
    ]
    assert set(comparisons["k"]) == {"all", "3", "7"}
    refit = comparisons.filter(pl.col("method") == "svi (population prior)")
    assert set(refit["reference"]) == {"svi (base prior)"}
    amortized = comparisons.filter(pl.col("method") == "amortized", pl.col("k") == "all")
    references = {
        "svi (population prior)",
        "svi (base prior)",
        "LightGBM",
        "Naive",
        Method.CHRONOS_REPEATED,
        Method.CHRONOS_AHEAD,
    }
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
class TestWorkflowDiagnostics:
    """The tables of the checks of Li et al. (2024) on the small study."""

    def test_the_ranks_and_the_recovery_hold_every_checked_simulation(
        self, cfg: Any, results: Path
    ) -> None:
        quantity = ["dynamics", "k", "method", "variable"]
        ranks = pl.read_parquet(results / "simulated_ranks.parquet")
        per_quantity = ranks.group_by(quantity).agg(pl.col("simulations").sum(), pl.len())
        assert per_quantity.height == 2 * 2 * 2 * (len(TARGETS) + 1)
        assert (per_quantity["simulations"] == cfg.check_simulations).all()
        assert (per_quantity["len"] == 20).all()
        recovery = pl.read_parquet(results / "simulated_recovery.parquet")
        assert (recovery.group_by(quantity).len()["len"] == cfg.check_simulations).all()

    def test_the_flags_count_every_simulated_series_of_both_priors_for_both_methods(
        self, cfg: Any, results: Path
    ) -> None:
        one_set = ["dynamics", "k", "simulations"]
        flags = pl.read_parquet(results / "simulated_flags.parquet")
        per_method = flags.group_by(*one_set, "method").agg(pl.col("series").sum())
        assert set(flags["simulations"]) == {"training prior", "prior twice as wide"}
        assert per_method.height == 2 * 2 * 2 * 2
        assert (per_method["series"] == cfg.check_simulations).all()
        assert (flags["covered"] <= flags["series"]).all()
        distances = pl.read_parquet(results / "simulated_distances.parquet")
        assert (distances.group_by(one_set).len()["len"] == cfg.check_simulations).all()

    def test_every_cold_series_has_a_distance_in_the_summary_space_of_every_network(
        self, results: Path
    ) -> None:
        distances = pl.read_parquet(results / "summary_distances.parquet")
        per_network = distances.group_by("dynamics", "seed", "k").agg(
            pl.col("unique_id").n_unique(), pl.col("threshold").n_unique()
        )
        assert per_network.height == 2 * 2 * 2
        assert (per_network["unique_id"] == NUM_COLD).all()
        assert (per_network["threshold"] == 1).all()
        assert (distances["distance"] > 0).all()

    def test_the_threshold_flags_about_one_training_simulation_in_twenty(
        self, run: ModuleType, cfg: Any, study: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(study)
        with np.load(cfg.outputs / "simulations_base.npz") as stored:
            same_k = stored["train_k"] == 7
            reference = {name: stored[f"train_{name}"][same_k] for name in ("context", "observed")}
        estimator = run.load_estimator(cfg, "base", 0)
        threshold = run.flag_threshold(estimator, reference)
        assert (
            0.03 < (summary_distances(estimator, reference, reference) > threshold).mean() < 0.08
        )
        stored = pl.read_parquet(cfg.results / "summary_distances.parquet").filter(
            pl.col("dynamics") == "base", pl.col("seed") == 0, pl.col("k") == 7
        )
        assert stored["threshold"].unique().to_list() == pytest.approx([threshold])


@pytest.mark.slow
def test_a_forecast_that_is_not_the_scored_one_is_refused(
    run: ModuleType,
    cfg: Any,
    study: Path,
    forecasts: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(study)
    is_run = (pl.col("information") == "realized") & (pl.col("dynamics") == "none")
    stored = forecasts.filter(pl.col("method") == "LightGBM", is_run, pl.col("seed") == 0)
    scored = {"information": "realized", "dynamics": "none"}
    forecast = stored.filter(pl.col("k") == 7)

    run.check_scored(cfg, "lightgbm", forecast, k=7, **scored)
    for changed in (
        forecast.with_columns(pl.col("q50") * 1.01),
        forecast.head(forecast.height - 1),
    ):
        with pytest.raises(RuntimeError, match="not the one the study scored"):
            run.check_scored(cfg, "lightgbm", changed, k=7, **scored)
    with pytest.raises(RuntimeError, match="not the one the study scored"):
        run.check_scored(cfg, "lightgbm", stored.filter(pl.col("k") == 3), k=7, **scored)


@pytest.mark.slow
def test_every_stage_is_logged_once_and_recorded_at_one_commit(
    run: ModuleType, results: Path
) -> None:
    log = [json.loads(line) for line in (results / "runs.jsonl").read_text().splitlines()]
    config = json.loads((results / "config.json").read_text())

    assert [line["stage"] for line in log] == list(run.STAGES)
    assert {line["commit"] for line in log} == {config["commit"]}
    assert not any(line["forced"] for line in log)
    assert list(config["stage_seconds"]) == [name for name in run.STAGES if name != "score"]
