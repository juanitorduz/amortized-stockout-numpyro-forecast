"""Run the stages of one origin of the study on Modal, each stage in a container of its own.

```bash
uv run modal run --detach scripts/modal_run.py --origin 62 --panel top_15k --stages "refit score"
```

``make run ORIGIN=62`` runs this command. A driver, which is a small container,
starts every stage as soon as the stages it reads from have passed
(``run.REQUIRES``), so stages that do not read from each other run at once.
A stage is one ``scripts/run.py`` process. It runs with JAX on CUDA in a
container with a GPU, or in a container without one (``MODAL.cpu_stages``),
and it works in the root of a Modal Volume that holds ``outputs/`` and
``results/``. A preflight stops a stage unless JAX and torch both see the GPU.
When the run ends, passed or failed, the tables of the origin are downloaded
to ``results/``.

A launch has a budget in USD. The driver counts the time of every stage at the
most its container can cost, and it cancels the stages that run when the count
reaches the budget (`wait_within_budget`). The count runs on Modal, so it
holds when the local machine sleeps.

Two containers that write one file of the Volume lose the write of one of
them. Hence a stage that passed stores the line it added to the run log of the
origin in a file of its own, and the driver writes the run log again from
these files (`merge_run_log`). The same file tells a container that Modal
restarts after a preemption that its stage already passed.

The behavior is in plain functions that take the Volume and the remote call as
parameters, so the tests run them with fakes. Only this module imports
``modal``, and it imports neither ``scripts/run.py`` nor JAX at module level.
"""

import json
import os
import resource
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import monotonic, sleep

import modal
from modal.types import FileEntryType
from paths import ROOT

from names import CPU, GPU, MODAL, Container

app = modal.App(MODAL.app)
volume = modal.Volume.from_name(MODAL.volume, create_if_missing=True, version=2)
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
    .workdir(GPU.project)
    .add_local_file(ROOT / "pyproject.toml", f"{GPU.project}/pyproject.toml")
    .add_local_dir(ROOT / "src", f"{GPU.project}/src")
    .add_local_dir(ROOT / "scripts", f"{GPU.project}/scripts")
    .add_local_python_source("names", "paths")
)

NO_ANSWER = (
    modal.exception.ConnectionError,
    modal.exception.ServiceError,
    modal.exception.InternalError,
)
"""The errors of a call to Modal that did not answer: they say nothing about the stage."""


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


def merge_run_log(root: Path, directory: str) -> None:
    """Write the run log of an origin from the log and the files of the stages that passed.

    A container sees the Volume as it was when the container started, and its
    commit replaces the whole log. So the log on the Volume can miss the line
    of a stage that another container ran at the same time. Every such line
    is also in the file of its stage (`execute`), and comes back here. A line
    is kept once, and the lines are ordered by their time.

    Parameters
    ----------
    root
        Where the Volume is mounted.
    directory
        The results directory of the origin, relative to ``root``.
    """
    log = root / directory / "runs.jsonl"
    lines = set(log.read_text().splitlines()) if log.exists() else set()
    lines |= {path.read_text().strip() for path in (root / "launches" / directory).glob("*/*")}
    if lines:
        ordered = sorted(lines, key=lambda line: (json.loads(line)["utc"], line))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(f"{line}\n" for line in ordered))


def execute(
    origin: int,
    panel: str,
    stage: str,
    commit: str,
    launch_id: str,
    *,
    force: bool,
    directory: str,
    volume: modal.Volume,
    container: Container,
) -> None:
    """Run one stage of one origin in the container, in a process of its own.

    Parameters
    ----------
    origin
        The forecast origin.
    panel
        The panel, passed to ``scripts/run.py --panel``.
    stage
        The stage to run.
    commit
        The commit of the code, which the stage records in place of the one of
        git: the container has no repository.
    launch_id
        Name of the launch. The line that the stage adds to the run log goes
        to ``launches/<directory>/<launch_id>/<stage>`` on the Volume. Modal
        restarts a preempted container with the same arguments, and a stage
        that has this file is not run again.
    force
        Pass ``--force`` to the stage.
    directory
        The results directory of the origin, relative to the Volume.
    volume
        The Volume mounted at ``container.volume``. It is reloaded first, so
        that the stage reads what the stages before it wrote in other
        containers, and it is committed after the stage, whether the stage
        passed or failed.
    container
        The settings of the container the stage runs in.

    Raises
    ------
    subprocess.CalledProcessError
        If the preflight fails, before the stage runs, or if the stage fails.
    """
    volume.reload()
    root = Path(container.volume)
    passed = root / "launches" / directory / launch_id / stage
    if passed.exists():
        return
    environment = os.environ | container.environment | {"STUDY_COMMIT": commit}
    if container.gpu:
        subprocess.run([sys.executable, "-c", container.preflight], env=environment, check=True)  # noqa: S603
    # A stage works in the root of the Volume, and `paths.ROOT` needs a project marker there.
    (root / ".here").touch()
    flags = ["--origin", str(origin), "--panel", panel, *(["--force"] if force else [])]
    command = [sys.executable, f"{container.project}/scripts/run.py", stage, *flags]
    process = subprocess.run(command, cwd=root, env=environment, check=False)  # noqa: S603
    if process.returncode == 0:
        # `run.run_stage` adds the line of a stage that passed to the log.
        lines = (root / directory / "runs.jsonl").read_text().splitlines()
        passed.parent.mkdir(parents=True, exist_ok=True)
        passed.write_text(
            [line for line in lines if json.loads(line)["stage"] == stage][-1] + "\n"
        )
    # Linux counts in KiB. The largest process sizes the memory limit of the container.
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(f"{stage}: exit code {process.returncode}, largest process {peak:.1f} GiB")
    volume.commit()
    process.check_returncode()


def run_after(needs: Sequence[Future[None]], run: Callable[[str], None], stage: str) -> None:
    """Run a stage once the stages it reads from have passed, and not at all if one failed."""
    for need in needs:
        need.result()
    run(stage)


def run_graph(run: Callable[[str], None], requires: Mapping[str, Sequence[str]]) -> None:
    """Run every stage as soon as the stages it reads from have passed.

    Stages that do not read from each other run at once, each in a thread that
    waits for its call. A stage that fails stops the stages that read from it.
    The others finish: their outputs stay valid.

    Parameters
    ----------
    run
        The call that runs one stage and returns when it has passed.
    requires
        For every stage to run, in the order of the study, the stages it reads
        from among them.

    Raises
    ------
    Exception
        The error of the first stage, in the order of the study, that failed,
        once every stage has ended.
    """
    with ThreadPoolExecutor(max_workers=len(requires)) as pool:
        futures: dict[str, Future[None]] = {}
        for stage, needs in requires.items():
            futures[stage] = pool.submit(run_after, [futures[need] for need in needs], run, stage)
    for future in futures.values():
        future.result()


def launch_cost(spans: Mapping[str, Sequence[float]], now: float) -> float:
    """Return the most a launch can have cost so far, in USD.

    Parameters
    ----------
    spans
        For every stage that started: the most an hour of its container costs,
        the second it started and, once it ended, the second it ended.
    now
        The current second, on the clock of the spans.
    """
    # A copy: the thread of another stage may add its span meanwhile.
    return sum(
        rate * ((times[0] if times else now) - start) / 3_600
        for rate, start, *times in tuple(spans.values())
    )


def stop_call(call: modal.FunctionCall, *, pause: Callable[[float], None] = sleep) -> None:
    """Cancel the call of a stage and stop its container, again while Modal does not answer.

    Nothing is raised: the caller has an error of its own to raise. A call
    that could not be canceled is printed, as its container may still cost.
    """
    for _ in range(MODAL.attempts):
        try:
            call.cancel(terminate_containers=True)
        except NO_ANSWER:
            pause(MODAL.poll_seconds)
        except modal.exception.Error as error:
            print(f"the call {call.object_id} was not canceled: {error!r}")
            return
        else:
            return
    print(f"the call {call.object_id} may still run and cost: stop it with `modal app stop`")


def wait_within_budget(
    call: modal.FunctionCall,
    spans: Mapping[str, Sequence[float]],
    budget: float,
    *,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
) -> None:
    """Wait for the call of a stage, and cancel it when the launch has used its budget.

    The cost is read every ``MODAL.poll_seconds``. Whenever the wait ends with
    an error, the call is canceled (`stop_call`), so that no container runs
    without being counted.

    Parameters
    ----------
    call
        The call of a stage container.
    spans
        The stages of the launch that started (`launch_cost`).
    budget
        The most the launch may cost, in USD.
    clock
        Returns the current second.
    pause
        Waits for a number of seconds.

    Raises
    ------
    RuntimeError
        If the cost of the launch reaches the budget before the call returns.
    Exception
        The error of the stage, or the error of Modal after it left
        ``MODAL.attempts`` calls in a row without an answer.
    """
    failures = 0
    try:
        while launch_cost(spans, clock()) < budget:
            try:
                call.get(timeout=MODAL.poll_seconds)
            except TimeoutError:
                failures = 0
            except NO_ANSWER:
                failures += 1
                if failures == MODAL.attempts:
                    raise
                pause(MODAL.poll_seconds)
            else:
                return
        msg = f"the launch has used its budget of {budget} USD: the stage is canceled"
        raise RuntimeError(msg)
    except BaseException:
        stop_call(call, pause=pause)
        raise


def drive(
    run: Callable[[str], None],
    requires: Mapping[str, Sequence[str]],
    directory: str,
    launch_id: str,
    *,
    volume: modal.Volume,
    root: Path,
) -> None:
    """Run the stages of one origin (`run_graph`) and keep its run log whole (`merge_run_log`).

    The run log is written before the first stage, so that every stage reads
    the lines of an earlier launch, and after the last one, whether the stages
    passed or failed.

    Raises
    ------
    RuntimeError
        If the launch was driven before. Modal starts a driver that crashed
        again: it would count the cost from zero, and start again the stages
        that still run.
    """
    started = root / "launches" / directory / f"{launch_id}.started"
    if started.exists():
        msg = f"the launch {launch_id} was started before: check `modal app list` and launch again"
        raise RuntimeError(msg)
    started.parent.mkdir(parents=True, exist_ok=True)
    started.touch()
    merge_run_log(root, directory)
    volume.commit()
    try:
        run_graph(run, requires)
    finally:
        volume.reload()
        merge_run_log(root, directory)
        volume.commit()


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
        The call that runs the stages of the origin and returns when they ended.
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


# A container runs one stage and stops: it is not billed while it waits for another one.
@app.function(
    image=image,
    gpu=GPU.gpu,
    cpu=GPU.cpus,
    memory=GPU.memory_mib,
    timeout=GPU.timeout_seconds,
    single_use_containers=True,
    volumes={GPU.volume: volume},
)
def run_stage_gpu(
    origin: int, panel: str, stage: str, commit: str, launch_id: str, force: bool, directory: str
) -> None:
    """Run one stage in the container with a GPU and the Volume of the study (`execute`)."""
    execute(
        origin,
        panel,
        stage,
        commit,
        launch_id,
        force=force,
        directory=directory,
        volume=volume,
        container=GPU,
    )


@app.function(
    image=image,
    cpu=CPU.cpus,
    memory=CPU.memory_mib,
    timeout=CPU.timeout_seconds,
    single_use_containers=True,
    volumes={CPU.volume: volume},
)
def run_stage_cpu(
    origin: int, panel: str, stage: str, commit: str, launch_id: str, force: bool, directory: str
) -> None:
    """Run one stage in the container without a GPU, with the Volume of the study (`execute`)."""
    execute(
        origin,
        panel,
        stage,
        commit,
        launch_id,
        force=force,
        directory=directory,
        volume=volume,
        container=CPU,
    )


def call_stage(
    spans: dict[str, list[float]],
    budget: float,
    origin: int,
    panel: str,
    commit: str,
    launch_id: str,
    force: bool,
    directory: str,
    stage: str,
) -> None:
    """Run one stage in the container of its kind, within the budget of the launch.

    Raises
    ------
    RuntimeError
        If the launch has used its budget: the stage does not start, or it is
        canceled (`wait_within_budget`).
    """
    cpu = stage in MODAL.cpu_stages
    if launch_cost(spans, monotonic()) >= budget:
        msg = f"the launch has used its budget of {budget} USD: {stage} does not start"
        raise RuntimeError(msg)
    spans[stage] = [(CPU if cpu else GPU).usd_per_hour, monotonic()]
    function = run_stage_cpu if cpu else run_stage_gpu
    try:
        wait_within_budget(
            function.spawn(origin, panel, stage, commit, launch_id, force, directory),
            spans,
            budget,
        )
    finally:
        spans[stage].append(monotonic())


# The driver is not preempted: Modal would start it again, and it would start again the
# stages that still run in the containers of its first life.
@app.function(
    image=image,
    cpu=0.5,
    memory=1_024,
    timeout=MODAL.driver_timeout_seconds,
    nonpreemptible=True,
    volumes={GPU.volume: volume},
)
def run_origin(
    origin: int,
    panel: str,
    requires: dict[str, list[str]],
    commit: str,
    launch_id: str,
    force: bool,
    directory: str,
    budget: float,
) -> None:
    """Run the stages of one origin, each in a container of its own (`drive`).

    This driver runs on Modal and not on the local machine, so the run and the
    count of its cost go on when the local process stops.
    """
    spans: dict[str, list[float]] = {}
    try:
        drive(
            partial(call_stage, spans, budget, origin, panel, commit, launch_id, force, directory),
            requires,
            directory,
            launch_id,
            volume=volume,
            root=Path(GPU.volume),
        )
    finally:
        print(f"the launch cost at most {launch_cost(spans, monotonic()):.2f} USD of {budget}")


def start_and_wait(
    origin: int,
    panel: str,
    requires: dict[str, list[str]],
    commit: str,
    launch_id: str,
    force: bool,
    directory: str,
    budget: float,
) -> None:
    """Start the driver of an origin (`run_origin`) and wait for it.

    The driver is spawned and not called, so stopping the local process does
    not cancel it.
    """
    run_origin.spawn(origin, panel, requires, commit, launch_id, force, directory, budget).get()


@app.local_entrypoint()
def main(
    origin: int = 62,
    panel: str = "top_15k",
    stages: str = "",
    force: bool = False,
    budget: float = 2.0,
) -> None:
    """Run the stages of one origin in Modal and download its tables (`launch`).

    The panels of the versions 1 and 2 are refused: the download would replace
    their committed tables. So is code that is not committed, except for a
    rehearsal: ``score`` refuses stages that ran at another commit than the one
    of the last stage. A stage that is not requested counts as passed. The
    launch stops when its cost, counted at the limits of its containers,
    reaches ``budget`` USD.
    """
    if panel in ("top_1k", "top_5k"):
        msg = f"the tables of the {panel} panel are committed: a run would replace them"
        raise ValueError(msg)
    import run

    commit = run.current_commit()
    if "-dirty-" in commit and panel != "smoke":
        msg = f"commit the code before a run whose tables are kept: it is at {commit}"
        raise RuntimeError(msg)
    requested = ordered_stages(stages, tuple(run.STAGES))
    # The command line gives a str: a panel that is not in `run.PANELS` raises a KeyError here.
    directory = run.config_for(origin, panel).results.as_posix()  # ty: ignore[invalid-argument-type]
    launch(
        start_and_wait,
        volume,
        directory,
        origin,
        panel,
        {
            stage: [need for need in run.REQUIRES[stage] if need in requested]
            for stage in requested
        },
        commit,
        f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
        force,
        directory,
        budget,
    )
