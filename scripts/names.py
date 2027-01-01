"""Names and settings of the Modal launcher of the study (``modal_run.py``).

Each group is a ``NamedTuple`` whose defaults are the values, and the launcher
reads its one instance, so ``ty`` reports a misspelled name.
"""

from typing import NamedTuple


class Modal(NamedTuple):
    """Names of the objects of the study on Modal."""

    app: str = "amortized-stockout"
    volume: str = "amortized-stockout-study"  # holds outputs/, results/ and launches/


class Container(NamedTuple):
    """The container that runs the stages of one origin, sized for the ``top_5k`` panel."""

    gpu: str = "L4"
    # Request and limit. Modal bills the use above a request, so the limits bound the cost.
    cpus: tuple[float, float] = (8.0, 24.0)  # the LightGBM fits use the limit
    memory_mib: tuple[int, int] = (32_768, 49_152)
    timeout_seconds: int = 14_400  # 4 hours per launch
    project: str = "/project"  # src/, scripts/ and pyproject.toml: the working directory
    volume: str = "/study"  # where the Volume is mounted: the working directory of every stage
    # One JAX process on the GPU (`run.JAX_WORKERS`). With several, XLA's command buffers
    # crash in libcuda (https://github.com/openxla/xla/issues/51747): the rehearsal saw it once.
    jax_workers: int = 1
    lightgbm_workers: int = 6  # LightGBM fits at once, four threads each (`run.LIGHTGBM_WORKERS`)
    # A program that fails unless JAX and torch both see the GPU.
    preflight: str = (
        "import jax, torch; "
        "assert jax.default_backend() != 'cpu', jax.default_backend(); "
        "assert torch.cuda.is_available()"
    )

    @property
    def environment(self) -> dict[str, str]:
        """Return what every process adds to its environment.

        JAX runs on the GPU and takes its memory as it needs it: with the
        default, the first JAX process reserves most of the GPU, and neither
        torch nor a second JAX process can use it.
        """
        return {
            "JAX_PLATFORMS": "cuda,cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "JAX_WORKERS": str(self.jax_workers),
            "LIGHTGBM_WORKERS": str(self.lightgbm_workers),
            "PYTHONPATH": self.project,
        }


MODAL = Modal()
CONTAINER = Container()
