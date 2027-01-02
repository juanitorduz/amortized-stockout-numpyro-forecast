"""Run the stages of one origin of the study on a GPU in one Modal container.

```bash
uv run modal run --detach scripts/modal_run.py --origin 62 --panel top_5k --stages "refit score"
```

``make run ORIGIN=62`` runs this command. Each stage is its own
``scripts/run.py`` process in the container, with JAX on CUDA, and works in the
root of a Modal Volume that holds ``outputs/`` and ``results/``. A preflight
stops the run before the first stage unless JAX and torch both see the GPU. A
file on the Volume lists the stages of a launch that passed, so a container
that Modal restarts after a preemption skips them. When the run ends, passed or
failed, the tables of the origin are downloaded to ``results/``.

The behavior is in plain functions that take the Volume and the remote call as
parameters, so the tests run them with fakes. Only this module imports
``modal``, and it imports neither ``scripts/run.py`` nor JAX at module level.
"""

import os
import resource
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import modal
from modal.types import FileEntryType
from paths import ROOT

from names import CONTAINER, MODAL

app = modal.App(MODAL.app)
volume = modal.Volume.from_name(MODAL.volume, create_if_missing=True)
# The code comes last and is not copied into a layer: a change of the code
# does not build the dependencies again. The container works in the project
# folder, where `paths.ROOT` finds the pyproject.toml. `names` and `paths` go
# to /root, next to this module.
image = (
    modal.Image.from_registry("python:3.14-slim")
    # statsforecast has no Python 3.14 wheel for Linux and compiles its C++;
    # LightGBM loads the system OpenMP runtime.
    .apt_install("g++", "libgomp1")
    .uv_sync(str(ROOT), extras=["benchmarks", "gpu"])
    .workdir(CONTAINER.project)
    .add_local_file(ROOT / "pyproject.toml", f"{CONTAINER.project}/pyproject.toml")
    .add_local_dir(ROOT / "src", f"{CONTAINER.project}/src")
    .add_local_dir(ROOT / "scripts", f"{CONTAINER.project}/scripts")
    .add_local_python_source("names", "paths")
)


def ordered_stages(requested: str, known: Sequence[str]) -> list[str]:
    """Return the requested stages in the order of the study.

    Parameters
    ----------
    requested
        Names of stages separated by whitespace. An empty string requests every
        stage.
    known
        The stages of the study, in their order.

    Returns
    -------
    list of str
        The requested stages, each once, in the order of ``known``.

    Raises
    ------
    ValueError
        If a requested name is not a stage. The message names every such name.
    """
    names = requested.split()
    unknown = [name for name in names if name not in known]
    if unknown:
        msg = f"unknown stages {unknown}: the stages are {list(known)}"
        raise ValueError(msg)
    return [stage for stage in known if not names or stage in names]


def execute(
    origin: int,
    panel: str,
    stages: Sequence[str],
    commit: str,
    launch_id: str,
    *,
    force: bool,
    volume: modal.Volume,
) -> None:
    """Run the stages of one origin in the container, each in its own process.

    Parameters
    ----------
    origin
        The forecast origin.
    panel
        The panel, passed to ``scripts/run.py --panel``.
    stages
        The stages to run, in order.
    commit
        The commit of the code, which every stage records in place of the one
        of git: the container has no repository.
    launch_id
        Name of the file on the Volume that lists the stages of this launch
        that passed. Modal restarts a preempted container with the same
        arguments, and those stages are not run again.
    force
        Pass ``--force`` to every stage.
    volume
        The Volume mounted at ``CONTAINER.volume``. It is committed after
        each stage, whether the stage passed or failed.

    Raises
    ------
    subprocess.CalledProcessError
        If the preflight fails, before any stage runs, or at the first stage
        that fails. No later stage runs.
    """
    environment = os.environ | CONTAINER.environment | {"STUDY_COMMIT": commit}
    subprocess.run([sys.executable, "-c", CONTAINER.preflight], env=environment, check=True)  # noqa: S603
    flags = ["--origin", str(origin), "--panel", panel, *(["--force"] if force else [])]
    launch_file = Path(CONTAINER.volume) / "launches" / launch_id
    launch_file.parent.mkdir(parents=True, exist_ok=True)
    # A stage works in the root of the Volume, and `paths.ROOT` needs a project marker there.
    (Path(CONTAINER.volume) / ".here").touch()
    passed = launch_file.read_text().split() if launch_file.exists() else []
    for stage in stages:
        if stage in passed:
            continue
        command = [sys.executable, f"{CONTAINER.project}/scripts/run.py", stage, *flags]
        process = subprocess.run(command, cwd=CONTAINER.volume, env=environment, check=False)  # noqa: S603
        if process.returncode == 0:
            with launch_file.open("a") as log:
                log.write(f"{stage}\n")
        # Linux counts in KiB. The largest process so far sizes the memory limit of the container.
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        print(f"{stage}: exit code {process.returncode}, largest process so far {peak:.1f} GiB")
        volume.commit()
        process.check_returncode()


def has_run_log(volume: modal.Volume, directory: str) -> bool:
    """Return whether the Volume holds the run log of a results directory.

    The whole file is read: `modal.Volume.read_file` raises only once it is read.
    """
    try:
        b"".join(volume.read_file(f"{directory}/runs.jsonl"))
    except FileNotFoundError:
        return False
    return True


def seed(volume: modal.Volume, directory: str) -> None:
    """Upload the local results directory to a Volume that has no run log for it.

    The stages then continue the committed run log, and a stage that is in it
    runs again only with ``--force``. A run log on the Volume is never
    overwritten.
    """
    local = ROOT / directory
    if local.is_dir() and not has_run_log(volume, directory):
        with volume.batch_upload() as upload:
            upload.put_directory(local, directory)


def fetch(volume: modal.Volume, directory: str) -> None:
    """Replace the local results directory with the one on the Volume.

    Nothing changes when the Volume has no run log for the directory, which is
    the case when the run failed before any stage passed.
    """
    if not has_run_log(volume, directory):
        return
    local = ROOT / directory
    if local.exists():
        shutil.rmtree(local)
    for entry in volume.iterdir(directory, recursive=True):
        if entry.type == FileEntryType.FILE:
            path = ROOT / entry.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(volume.read_file(entry.path)))


def launch(
    remote: Callable[..., None], volume: modal.Volume, directory: str, *arguments: object
) -> None:
    """Seed the Volume, run the stages remotely and download the tables, also after a failure.

    Parameters
    ----------
    remote
        The call that runs the stages in the container.
    volume
        The Volume of the study.
    directory
        The results directory of the origin, relative to the root of the
        repository and of the Volume.
    arguments
        The arguments of ``remote``.
    """
    seed(volume, directory)
    try:
        remote(*arguments)
    finally:
        fetch(volume, directory)


@app.function(
    image=image,
    gpu=CONTAINER.gpu,
    cpu=CONTAINER.cpus,
    memory=CONTAINER.memory_mib,
    timeout=CONTAINER.timeout_seconds,
    volumes={CONTAINER.volume: volume},
)
def run_stages(
    origin: int, panel: str, stages: list[str], commit: str, launch_id: str, force: bool
) -> None:
    """Run the stages of one origin in the container with the Volume of the study (`execute`)."""
    execute(origin, panel, stages, commit, launch_id, force=force, volume=volume)


@app.local_entrypoint()
def main(origin: int = 62, panel: str = "top_5k", stages: str = "", force: bool = False) -> None:
    """Run the stages of one origin in Modal and download its tables (`launch`).

    The panel of version 1 is refused: the download would replace its committed
    tables. So is code that is not committed, except for a rehearsal: ``score``
    refuses stages that ran at another commit than the one of the last stage.
    """
    if panel == "top_1k":
        msg = "the top_1k panel runs on the laptop (make study): its tables are committed"
        raise ValueError(msg)
    import run

    commit = run.current_commit()
    if "-dirty-" in commit and panel != "smoke":
        msg = f"commit the code before a run whose tables are kept: it is at {commit}"
        raise RuntimeError(msg)
    launch(
        run_stages.remote,
        volume,
        # The command line gives a str: a panel that is not in `run.PANELS` raises a KeyError here.
        run.config_for(origin, panel).results.as_posix(),  # ty: ignore[invalid-argument-type]
        origin,
        panel,
        ordered_stages(stages, tuple(run.STAGES)),
        commit,
        f"{panel}-{origin}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
        force,
    )
