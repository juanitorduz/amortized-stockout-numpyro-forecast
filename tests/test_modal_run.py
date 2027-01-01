"""The launcher of the study on Modal, run with a fake Volume and a recorder of the processes."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from modal.types import FileEntryType

LAUNCHER = Path(__file__).parents[1] / "scripts" / "modal_run.py"
STAGES = ("panel", "warm", "checks", "amortized", "refit", "score")
RESULTS = "results/v2/origin_62"


class FakeVolume:
    """Stands in for ``modal.Volume``: a dict of path to bytes.

    As on the real Volume, a missing file raises only once its read is consumed.
    A folder without files is refused, so the launcher never relies on listing one.
    """

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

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
    """Stands in for `subprocess.run`: records each call and fails the given programs or stages."""

    def __init__(self, *failing: str) -> None:
        self.failing = failing
        self.calls: list[SimpleNamespace] = []

    def __call__(
        self,
        argv: list[str],
        *,
        env: dict[str, str],
        check: bool,
        cwd: str | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(SimpleNamespace(argv=argv, cwd=cwd, env=env))
        code = int(argv[2] in self.failing)
        if check and code:
            raise subprocess.CalledProcessError(code, argv)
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
    container = modal_run.CONTAINER._replace(volume=str(tmp_path / "volume"))
    monkeypatch.setattr(modal_run, "CONTAINER", container)
    return modal_run


def _execute(
    launcher: ModuleType, recorder: Recorder, volume: FakeVolume, **changes: object
) -> None:
    arguments: dict[str, object] = {
        "origin": 62,
        "panel": "top_5k",
        "stages": ["panel", "warm", "checks", "amortized"],
        "commit": "abc",
        "launch_id": "first",
        "force": False,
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


def _log(lines: int) -> bytes:
    return b"".join(b'{"stage": "panel", "line": %d}\n' % line for line in range(lines))


class TestOrderedStages:
    def test_unknown_stages_are_refused_by_name(self, modal_run: ModuleType) -> None:
        with pytest.raises(ValueError, match="bogus"):
            modal_run.ordered_stages("refit bogus", STAGES)

    def test_stages_run_once_in_the_order_of_the_study(self, modal_run: ModuleType) -> None:
        assert modal_run.ordered_stages("score refit", STAGES) == ["refit", "score"]
        assert modal_run.ordered_stages("refit  refit", STAGES) == ["refit"]
        assert modal_run.ordered_stages("", STAGES) == list(STAGES)


class TestExecute:
    def test_every_stage_is_its_own_process_on_the_gpu(self, launcher: ModuleType) -> None:
        recorder, volume = Recorder(), FakeVolume()
        _execute(launcher, recorder, volume, stages=["amortized", "refit"], force=True)

        preflight, *stages = recorder.calls
        assert preflight.argv == [sys.executable, "-c", launcher.CONTAINER.preflight]
        for call, stage in zip(stages, ["amortized", "refit"], strict=True):
            assert call.argv == [
                sys.executable,
                "/project/scripts/run.py",
                stage,
                "--origin",
                "62",
                "--panel",
                "top_5k",
                "--force",
            ]
            assert call.cwd == launcher.CONTAINER.volume
            assert call.env["JAX_PLATFORMS"] == "cuda,cpu"
            assert call.env["PYTHONPATH"] == "/project"
            assert call.env["STUDY_COMMIT"] == "abc"
        assert volume.commits == 2

    def test_the_working_directory_of_a_stage_is_a_project_root_for_pyprojroot(
        self, launcher: ModuleType
    ) -> None:
        """Without a marker, ``from paths import ROOT`` fails in every stage process."""
        _execute(launcher, Recorder(), FakeVolume(), stages=["panel"])
        found = subprocess.run(
            [sys.executable, "-c", "from pyprojroot import here; print(here())"],
            cwd=launcher.CONTAINER.volume,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert Path(found) == Path(launcher.CONTAINER.volume).resolve()

    def test_the_run_stops_at_the_first_failing_stage(self, launcher: ModuleType) -> None:
        recorder, volume = Recorder("checks"), FakeVolume()
        with pytest.raises(subprocess.CalledProcessError):
            _execute(launcher, recorder, volume)
        assert recorder.stages() == ["panel", "warm", "checks"]
        assert volume.commits == 3

    def test_a_container_without_a_gpu_runs_no_stage(self, launcher: ModuleType) -> None:
        recorder, volume = Recorder(launcher.CONTAINER.preflight), FakeVolume()
        with pytest.raises(subprocess.CalledProcessError):
            _execute(launcher, recorder, volume)
        assert len(recorder.calls) == 1
        assert recorder.stages() == []
        assert volume.commits == 0

    def test_a_restarted_container_runs_only_the_stages_that_are_left(
        self, launcher: ModuleType
    ) -> None:
        volume = FakeVolume()
        with pytest.raises(subprocess.CalledProcessError):
            _execute(launcher, Recorder("warm"), volume, stages=["panel", "warm"])
        restarted = Recorder()
        _execute(launcher, restarted, volume, stages=["panel", "warm"])
        assert restarted.stages() == ["warm"]

        another = Recorder()
        _execute(launcher, another, volume, stages=["panel", "warm"], launch_id="second")
        assert another.stages() == ["panel", "warm"]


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


def test_the_panel_of_version_1_is_refused_before_anything_is_downloaded(
    modal_run: ModuleType,
) -> None:
    with pytest.raises(ValueError, match="top_1k"):
        modal_run.main.info.raw_f(panel="top_1k")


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
