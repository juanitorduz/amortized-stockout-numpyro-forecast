"""The launcher of the study on Modal, run with a fake Volume and a recorder of the processes."""

import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import modal
import pytest
from modal.types import FileEntryType

LAUNCHER = Path(__file__).parents[1] / "scripts" / "modal_run.py"
STAGES = ("panel", "warm", "checks", "amortized", "refit", "score")
RESULTS = "results/v3/origin_62"
GRAPH = {
    "panel": [],
    "warm": ["panel"],
    "nixtla": ["panel"],
    "train": ["panel", "warm"],
    "score": ["panel", "warm", "nixtla", "train"],
}


class FakeVolume:
    """Stands in for ``modal.Volume``: a dict of path to bytes.

    As on the real Volume, a missing file raises only once its read is consumed.
    A folder without files is refused, so the launcher never relies on listing one.
    """

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.commits = 0
        self.reloads = 0

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        self.reloads += 1

    def read_file(self, path: str) -> Iterator[bytes]:
        if not isinstance(path, str):
            msg = f"a path on the Volume is a str, not {type(path).__name__}"
            raise TypeError(msg)
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    def iterdir(self, path: str, *, recursive: bool = True) -> Iterator[SimpleNamespace]:
        assert isinstance(path, str)
        assert recursive
        names = [name for name in sorted(self.files) if name.startswith(f"{path}/")]
        if not names:
            raise FileNotFoundError(path)
        for name in names:
            yield SimpleNamespace(path=name, type=FileEntryType.FILE)

    @contextmanager
    def batch_upload(self) -> Generator[FakeVolume]:
        yield self

    def put_directory(self, local_path: Path, remote_path: str) -> None:
        for file in sorted(local_path.rglob("*")):
            if file.is_file():
                name = file.relative_to(local_path).as_posix()
                self.files[f"{remote_path}/{name}"] = file.read_bytes()


class Recorder:
    """Stands in for `subprocess.run`: records each call and fails the given programs or stages.

    As ``scripts/run.py`` does, a stage that passes adds its line to the run log of the origin.
    ``then`` is a stage whose line follows, as if its container had written the log since.
    """

    def __init__(self, *failing: str, then: str | None = None) -> None:
        self.failing = failing
        self.then = then
        self.calls: list[SimpleNamespace] = []

    def __call__(
        self,
        argv: list[str],
        *,
        env: dict[str, str],
        check: bool,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(SimpleNamespace(argv=argv, cwd=cwd, env=env))
        code = int(argv[2] in self.failing)
        if check and code:
            raise subprocess.CalledProcessError(code, argv)
        if cwd is not None and not code:
            log = cwd / RESULTS / "runs.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as lines:
                lines.write(_line(argv[2], len(self.calls)) + "\n")
                if self.then:
                    lines.write(_line(self.then, len(self.calls) + 1) + "\n")
        return subprocess.CompletedProcess(argv, code)

    def stages(self) -> list[str]:
        return [call.argv[2] for call in self.calls if call.argv[1].endswith("scripts/run.py")]


class FailingRemote:
    """Stands in for the remote call: writes files to the Volume, then fails."""

    def __init__(self, volume: FakeVolume, files: dict[str, bytes], message: str) -> None:
        self.volume = volume
        self.files = files
        self.message = message

    def __call__(self, *_: object) -> None:
        self.volume.files.update(self.files)
        raise RuntimeError(self.message)


class PendingCall:
    """Stands in for the call of a stage container.

    Each reading raises the next of ``outcomes``, or returns when it is
    ``None``. After the last one the stage runs on and a reading times out.
    The first ``unanswered_cancels`` cancellations get no answer from Modal.
    """

    object_id = "fc-test"

    def __init__(self, *outcomes: BaseException | None, unanswered_cancels: int = 0) -> None:
        self.outcomes = list(outcomes)
        self.unanswered_cancels = unanswered_cancels
        self.readings = 0
        self.cancels = 0

    def get(self, timeout: float) -> None:
        assert timeout > 0
        self.readings += 1
        outcome = self.outcomes.pop(0) if self.outcomes else TimeoutError()
        if outcome is not None:
            raise outcome

    def cancel(self, *, terminate_containers: bool) -> None:
        assert terminate_containers
        self.cancels += 1
        if self.cancels <= self.unanswered_cancels:
            raise modal.exception.ServiceError


class StageFunction:
    """Stands in for the Modal function of a kind of container: its calls return at once."""

    def __init__(self) -> None:
        self.stages: list[str] = []

    def spawn(self, _origin: int, _panel: str, stage: str, *_: object) -> PendingCall:
        self.stages.append(stage)
        return PendingCall(None)


class StageCalls:
    """Stands in for the call of a stage container: records when each stage starts and ends."""

    def __init__(self, *failing: str, together: tuple[str, ...] = ()) -> None:
        self.failing = failing
        self.together = together
        self.barrier = threading.Barrier(max(len(together), 1), timeout=5)
        self.events: list[tuple[str, str]] = []

    def __call__(self, stage: str) -> None:
        self.events.append(("start", stage))
        if stage in self.together:
            self.barrier.wait()
        if stage in self.failing:
            msg = f"{stage} failed"
            raise RuntimeError(msg)
        self.events.append(("end", stage))

    def passed(self) -> set[str]:
        return {stage for event, stage in self.events if event == "end"}


@pytest.fixture(scope="module")
def modal_run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("modal_run", LAUNCHER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["modal_run"] = module
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(LAUNCHER.parent))
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def launcher(modal_run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(modal_run, "ROOT", tmp_path / "repository")
    (tmp_path / "volume").mkdir()
    for name in ("GPU", "CPU"):
        container = getattr(modal_run, name)._replace(volume=str(tmp_path / "volume"))
        monkeypatch.setattr(modal_run, name, container)
    return modal_run


@pytest.fixture
def root(launcher: ModuleType) -> Path:
    return Path(launcher.GPU.volume)


def _execute(
    launcher: ModuleType, recorder: Recorder, volume: FakeVolume, **changes: object
) -> None:
    arguments: dict[str, object] = {
        "origin": 62,
        "panel": "top_15k",
        "stage": "warm",
        "commit": "abc",
        "launch_id": "first",
        "force": False,
        "directory": RESULTS,
        "container": launcher.GPU,
    } | changes
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "run", recorder)
        launcher.execute(**arguments, volume=volume)


def _write(root: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _read(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _line(stage: str, second: int) -> str:
    return json.dumps({"stage": stage, "utc": f"2027-01-02T10:00:{second:02d}+00:00"})


def _log(lines: int) -> bytes:
    return "".join(f"{_line('panel', line)}\n" for line in range(lines)).encode()


class TestOrderedStages:
    def test_unknown_stages_are_refused_by_name(self, modal_run: ModuleType) -> None:
        with pytest.raises(ValueError, match="bogus"):
            modal_run.ordered_stages("refit bogus", STAGES)

    def test_stages_run_once_in_the_order_of_the_study(self, modal_run: ModuleType) -> None:
        assert modal_run.ordered_stages("score refit", STAGES) == ["refit", "score"]
        assert modal_run.ordered_stages("refit  refit", STAGES) == ["refit"]
        assert modal_run.ordered_stages("", STAGES) == list(STAGES)


class TestExecute:
    def test_a_stage_is_its_own_process_on_the_gpu_with_the_latest_volume(
        self, launcher: ModuleType, root: Path
    ) -> None:
        recorder, volume = Recorder(), FakeVolume()
        _execute(launcher, recorder, volume, stage="refit", force=True)

        preflight, stage = recorder.calls
        assert preflight.argv == [sys.executable, "-c", launcher.GPU.preflight]
        assert stage.argv == [
            sys.executable,
            "/project/scripts/run.py",
            "refit",
            "--origin",
            "62",
            "--panel",
            "top_15k",
            "--force",
        ]
        assert stage.cwd == root
        assert stage.env["JAX_PLATFORMS"] == "cuda,cpu"
        assert stage.env["PYTHONPATH"] == "/project"
        assert stage.env["STUDY_COMMIT"] == "abc"
        assert (volume.reloads, volume.commits) == (1, 1)

    def test_a_stage_without_a_gpu_has_no_preflight_and_runs_jax_on_the_cpu(
        self, launcher: ModuleType
    ) -> None:
        recorder = Recorder()
        _execute(launcher, recorder, FakeVolume(), stage="lightgbm", container=launcher.CPU)
        assert recorder.stages() == ["lightgbm"]
        assert len(recorder.calls) == 1
        assert recorder.calls[0].env["JAX_PLATFORMS"] == "cpu"

    def test_the_working_directory_of_a_stage_is_a_project_root_for_pyprojroot(
        self, launcher: ModuleType, root: Path
    ) -> None:
        """Without a marker, ``from paths import ROOT`` fails in every stage process."""
        _execute(launcher, Recorder(), FakeVolume(), stage="panel")
        found = subprocess.run(
            [sys.executable, "-c", "from pyprojroot import here; print(here())"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert Path(found) == root.resolve()

    def test_a_failed_stage_is_committed_and_runs_again_when_the_container_restarts(
        self, launcher: ModuleType
    ) -> None:
        volume = FakeVolume()
        with pytest.raises(subprocess.CalledProcessError):
            _execute(launcher, Recorder("warm"), volume)
        assert volume.commits == 1

        restarted = Recorder()
        _execute(launcher, restarted, volume)
        assert restarted.stages() == ["warm"]

    def test_a_container_without_a_gpu_runs_no_stage(self, launcher: ModuleType) -> None:
        recorder, volume = Recorder(launcher.GPU.preflight), FakeVolume()
        with pytest.raises(subprocess.CalledProcessError):
            _execute(launcher, recorder, volume)
        assert len(recorder.calls) == 1
        assert recorder.stages() == []
        assert volume.commits == 0

    def test_a_restarted_container_does_not_run_a_stage_that_passed(
        self, launcher: ModuleType
    ) -> None:
        volume = FakeVolume()
        _execute(launcher, Recorder(), volume)
        restarted = Recorder()
        _execute(launcher, restarted, volume)
        assert restarted.calls == []

        another = Recorder()
        _execute(launcher, another, volume, launch_id="second")
        assert another.stages() == ["warm"]

    def test_the_file_of_a_stage_holds_its_own_line_of_the_run_log(
        self, launcher: ModuleType, root: Path
    ) -> None:
        _execute(launcher, Recorder(then="nixtla"), FakeVolume())
        stored = json.loads((root / "launches" / RESULTS / "first" / "warm").read_text())
        assert stored["stage"] == "warm"


class TestMergeRunLog:
    def test_a_line_that_another_container_overwrote_comes_back_once(
        self, launcher: ModuleType, root: Path
    ) -> None:
        """Two containers ran ``warm`` and ``nixtla`` at once, and the log of the second won."""
        _write(root, {f"{RESULTS}/runs.jsonl": _log(1)})
        _execute(launcher, Recorder(), FakeVolume(), stage="warm")
        warm = (root / RESULTS / "runs.jsonl").read_text().splitlines()[-1]
        nixtla = _line("nixtla", 1)
        (root / RESULTS / "runs.jsonl").write_bytes(_log(1) + f"{nixtla}\n".encode())

        launcher.merge_run_log(root, RESULTS)
        merged = (root / RESULTS / "runs.jsonl").read_text()
        assert merged.splitlines() == [_line("panel", 0), nixtla, warm]

        launcher.merge_run_log(root, RESULTS)
        assert (root / RESULTS / "runs.jsonl").read_text() == merged


class TestRunGraph:
    def test_a_stage_starts_after_the_stages_it_reads_from_passed(
        self, modal_run: ModuleType
    ) -> None:
        calls = StageCalls()
        modal_run.run_graph(calls, GRAPH)
        for stage, needs in GRAPH.items():
            start = calls.events.index(("start", stage))
            assert all(calls.events.index(("end", need)) < start for need in needs)

    def test_stages_that_do_not_read_from_each_other_run_at_once(
        self, modal_run: ModuleType
    ) -> None:
        """Each of the two waits for the other to start: one after another, they would never end."""
        calls = StageCalls(together=("warm", "nixtla"))
        modal_run.run_graph(calls, GRAPH)
        assert calls.passed() == set(GRAPH)

    def test_a_failed_stage_stops_the_stages_that_read_from_it_and_not_the_others(
        self, modal_run: ModuleType
    ) -> None:
        calls = StageCalls("warm")
        with pytest.raises(RuntimeError, match="warm failed"):
            modal_run.run_graph(calls, GRAPH)
        assert calls.passed() == {"panel", "nixtla"}
        assert ("start", "train") not in calls.events


class TestBudget:
    """A container at 3,600 USD per hour costs one USD per second."""

    def test_the_cost_counts_a_stage_to_its_end_and_a_running_one_to_now(
        self, modal_run: ModuleType
    ) -> None:
        spans = {"warm": [3_600.0, 0.0, 2.0], "nixtla": [1_800.0, 1.0]}
        assert modal_run.launch_cost(spans, now=3.0) == pytest.approx(2.0 + 1.0)

    def test_a_stage_is_stopped_when_the_launch_has_used_its_budget(
        self, modal_run: ModuleType
    ) -> None:
        call, seconds = PendingCall(), iter(range(10))
        with pytest.raises(RuntimeError, match=r"budget of 3\.0 USD"):
            modal_run.wait_within_budget(
                call, {"warm": [3_600.0, 0.0]}, 3.0, clock=lambda: next(seconds)
            )
        assert (call.readings, call.cancels) == (3, 1)

    def test_a_stage_that_ends_within_the_budget_is_not_stopped(
        self, modal_run: ModuleType
    ) -> None:
        """Modal leaves one reading without an answer, and the stage ends at the third."""
        call = PendingCall(TimeoutError(), modal.exception.ConnectionError(), None)
        modal_run.wait_within_budget(call, {}, 3.0, pause=lambda _: None)
        assert (call.readings, call.cancels) == (3, 0)

    def test_a_stage_is_stopped_when_modal_stops_answering(self, modal_run: ModuleType) -> None:
        """Otherwise its container would run on, and the launch would no longer count it."""
        silence = [modal.exception.ConnectionError() for _ in range(modal_run.MODAL.attempts)]
        call = PendingCall(*silence, unanswered_cancels=2)
        with pytest.raises(modal.exception.ConnectionError):
            modal_run.wait_within_budget(call, {}, 3.0, pause=lambda _: None)
        assert call.cancels == 3

    def test_a_stage_starts_in_the_container_of_its_kind_and_not_after_the_budget_is_used(
        self, modal_run: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gpu, cpu = StageFunction(), StageFunction()
        monkeypatch.setattr(modal_run, "run_stage_gpu", gpu)
        monkeypatch.setattr(modal_run, "run_stage_cpu", cpu)
        spans: dict[str, list[float]] = {}
        arguments = (62, "smoke", "abc", "first", False, RESULTS)

        modal_run.call_stage(spans, 1.0, *arguments, "lightgbm")
        modal_run.call_stage(spans, 1.0, *arguments, "warm")
        assert (cpu.stages, gpu.stages) == (["lightgbm"], ["warm"])
        assert spans["lightgbm"][0] == modal_run.CPU.usd_per_hour
        assert spans["warm"][0] == modal_run.GPU.usd_per_hour

        spans["refit"] = [3_600.0, 0.0, 3_600.0]
        with pytest.raises(RuntimeError, match="checks does not start"):
            modal_run.call_stage(spans, 1.0, *arguments, "checks")
        assert gpu.stages == ["warm"]


def test_the_run_log_of_an_origin_is_whole_before_the_first_stage_and_after_a_failure(
    launcher: ModuleType, root: Path
) -> None:
    """The line of ``warm`` is only in its stage file: another container overwrote the log."""
    volume = FakeVolume()
    _execute(launcher, Recorder(), volume, stage="warm")
    log = root / RESULTS / "runs.jsonl"
    warm = log.read_text()
    log.write_text("")
    seen: list[str] = []

    def train(stage: str) -> None:
        seen.append(log.read_text())
        log.write_text("")
        msg = f"{stage} failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="train failed"):
        launcher.drive(train, {"train": []}, RESULTS, "first", volume=volume, root=root)
    assert seen == [warm]
    assert log.read_text() == warm


def test_a_driver_that_modal_starts_again_runs_no_stage(launcher: ModuleType, root: Path) -> None:
    """Its count of the cost would start at zero, and the stages of its first life may still run."""
    calls, volume = StageCalls(), FakeVolume()
    launcher.drive(calls, {"panel": []}, RESULTS, "first", volume=volume, root=root)
    with pytest.raises(RuntimeError, match="started before"):
        launcher.drive(calls, {"panel": []}, RESULTS, "first", volume=volume, root=root)
    assert calls.events == [("start", "panel"), ("end", "panel")]


class TestLaunch:
    def test_the_tables_come_back_whether_the_run_succeeded_or_failed(
        self, launcher: ModuleType
    ) -> None:
        volume = FakeVolume({f"{RESULTS}/runs.jsonl": _log(3)})
        _write(launcher.ROOT, {f"{RESULTS}/runs.jsonl": _log(3), f"{RESULTS}/stale.json": b"{}"})
        written = {f"{RESULTS}/runs.jsonl": _log(4), f"{RESULTS}/panel.json": b"1"}
        remote = FailingRemote(volume, written, "warm failed")

        with pytest.raises(RuntimeError, match="warm failed"):
            launcher.launch(remote, volume, RESULTS, 62)
        assert _read(launcher.ROOT) == written

    def test_a_failure_before_any_table_exists_is_not_masked(self, launcher: ModuleType) -> None:
        volume = FakeVolume()
        _write(launcher.ROOT, {"results/origin_62/runs.jsonl": _log(3)})
        before = _read(launcher.ROOT)
        remote = FailingRemote(volume, {}, "panel failed")

        with pytest.raises(RuntimeError, match="panel failed"):
            launcher.launch(remote, volume, RESULTS, 62)
        assert _read(launcher.ROOT) == before

    def test_a_run_log_on_the_volume_is_not_overwritten(self, launcher: ModuleType) -> None:
        volume = FakeVolume({f"{RESULTS}/runs.jsonl": _log(7)})
        _write(launcher.ROOT, {f"{RESULTS}/runs.jsonl": _log(3)})

        launcher.launch(lambda *_: None, volume, RESULTS, 62)
        assert volume.files[f"{RESULTS}/runs.jsonl"] == _log(7)
        assert (launcher.ROOT / RESULTS / "runs.jsonl").read_bytes() == _log(7)

    def test_a_volume_without_a_run_log_receives_the_local_tables(
        self, launcher: ModuleType
    ) -> None:
        volume = FakeVolume()
        tables = {f"{RESULTS}/runs.jsonl": _log(3), f"{RESULTS}/panel.json": b"1"}
        _write(launcher.ROOT, tables)

        launcher.launch(lambda *_: None, volume, RESULTS, 62)
        assert volume.files == tables
        assert _read(launcher.ROOT) == tables


class TestMain:
    @pytest.fixture
    def launched(self, modal_run: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        """The arguments of every launch, which is recorded and not run."""
        launches: list[tuple] = []
        monkeypatch.setattr(modal_run, "launch", lambda *arguments: launches.append(arguments))
        return launches

    @pytest.mark.parametrize("panel", ["top_1k", "top_5k"])
    def test_a_panel_whose_tables_are_committed_is_refused(
        self, modal_run: ModuleType, launched: list[tuple], panel: str
    ) -> None:
        with pytest.raises(ValueError, match=panel):
            modal_run.main.info.raw_f(panel=panel)
        assert launched == []

    def test_code_that_is_not_committed_is_refused_for_tables_that_are_kept(
        self, modal_run: ModuleType, launched: list[tuple], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("STUDY_COMMIT", "abc-dirty-12345678")
        with pytest.raises(RuntimeError, match="commit the code"):
            modal_run.main.info.raw_f(panel="top_15k")
        assert launched == []

    def test_a_requested_stage_waits_only_for_the_requested_stages_it_reads_from(
        self, modal_run: ModuleType, launched: list[tuple], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("STUDY_COMMIT", "abc")
        modal_run.main.info.raw_f(origin=76, panel="top_15k", stages="checks warm score")
        _, _, directory, origin, panel, requires, *_ = launched[0]
        assert (directory, origin, panel) == ("results/v3/origin_76", 76, "top_15k")
        assert requires == {"warm": [], "checks": ["warm"], "score": ["warm", "checks"]}


def test_importing_the_launcher_loads_neither_the_pipeline_nor_jax(tmp_path: Path) -> None:
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("MODAL_")
    }
    environment["MODAL_CONFIG_PATH"] = str(tmp_path / "modal.toml")
    code = (
        "import sys; import modal_run; "
        "assert 'jax' not in sys.modules and 'run' not in sys.modules"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=LAUNCHER.parent, env=environment, check=True
    )
