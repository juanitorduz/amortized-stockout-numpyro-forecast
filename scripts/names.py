"""Names and settings of the Modal launcher of the study (``modal_run.py``).

Each group is a ``NamedTuple`` whose defaults are the values, and the launcher
reads its instances, so ``ty`` reports a misspelled name.
"""

from typing import NamedTuple


class Modal(NamedTuple):
    """Names of the objects of the study on Modal, and the driver of an origin."""

    app: str = "amortized-stockout"
    # Holds outputs/, results/ and launches/. A Volume of version 2, which many containers
    # can write at once. The Volume of version 2 of the study, amortized-stockout-study, stays.
    volume: str = "amortized-stockout-study-v3"
    driver_timeout_seconds: int = 21_600  # 6 hours: the driver waits for every stage of an origin
    poll_seconds: float = 30.0  # between two readings of the cost of a launch
    attempts: int = 10  # calls in a row that Modal may leave without an answer
    # The stages that run in the container without a GPU (`CPU`). The others run in `GPU`.
    cpu_stages: tuple[str, ...] = ("panel", "nixtla", "lightgbm", "score")
    # GPU containers of one launch at once. The plan of the workspace allows 10 GPUs, so three
    # origins can run together. A stage that finds no free container waits for one.
    gpu_containers: int = 3


class Rates(NamedTuple):
    """Prices of Modal in USD per hour on 2027-01-01 (``modal billing rates``)."""

    gpu: float = 0.74  # one L4
    cpu_core: float = 0.0473
    memory_gib: float = 0.008


class Container(NamedTuple):
    """A container that runs one stage. The defaults are the GPU container of version 2."""

    gpu: str | None = "L4"
    # Request and limit. Modal bills the use above a request, so the limits bound the cost.
    cpus: tuple[float, float] = (8.0, 24.0)
    memory_mib: tuple[int, int] = (32_768, 49_152)
    timeout_seconds: int = 7_200  # 2 hours per stage
    project: str = "/project"  # src/, scripts/ and pyproject.toml: the working directory
    volume: str = "/study"  # where the Volume is mounted: the working directory of every stage
    # One JAX process on the GPU (`run.JAX_WORKERS`). With several, XLA's command buffers
    # crash in libcuda (https://github.com/openxla/xla/issues/51747): the rehearsal saw it once.
    jax_workers: int = 1
    # One process per fit of the `lightgbm` stage, four threads each (`run.LIGHTGBM_WORKERS`).
    lightgbm_workers: int = 8
    # A program that fails unless JAX and torch both see the GPU.
    preflight: str = (
        "import jax, torch; "
        "assert jax.default_backend() != 'cpu', jax.default_backend(); "
        "assert torch.cuda.is_available()"
    )

    @property
    def environment(self) -> dict[str, str]:
        """Return what every process adds to its environment.

        With a GPU, JAX runs on it and takes its memory as it needs it: with
        the default, the first JAX process reserves most of the GPU, and torch
        cannot use it. Without one, JAX runs on the CPU.
        """
        return {
            "JAX_PLATFORMS": "cuda,cpu" if self.gpu else "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "JAX_WORKERS": str(self.jax_workers),
            "LIGHTGBM_WORKERS": str(self.lightgbm_workers),
            "PYTHONPATH": self.project,
        }

    @property
    def usd_per_hour(self) -> float:
        """Return the most an hour of this container can cost: its limits at the rates."""
        return (
            (RATES.gpu if self.gpu else 0.0)
            + self.cpus[1] * RATES.cpu_core
            + self.memory_mib[1] / 1_024 * RATES.memory_gib
        )


MODAL = Modal()
RATES = Rates()
GPU = Container()
# The eight LightGBM fits use the 32 cores, and `score` holds every forecast in memory.
CPU = Container(gpu=None, cpus=(32.0, 32.0), memory_mib=(65_536, 65_536))
