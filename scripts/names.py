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
    """The container that runs the stages of one origin."""

    gpu: str = "B200"
    cpus: float = 64.0  # for the stages that run on the CPU
    memory_mib: int = 1_048_576  # 1 TiB: twice the 512 GiB the notebook of the 50K panel needed
    timeout_seconds: int = 86_400  # 24 hours, the longest run that Modal allows
    project: str = "/project"  # src/, scripts/ and pyproject.toml: the working directory
    volume: str = "/study"  # where the Volume is mounted: the working directory of every stage
    # A program that fails unless JAX and torch both see the GPU.
    preflight: str = (
        "import jax, torch; "
        "assert jax.default_backend() != 'cpu', jax.default_backend(); "
        "assert torch.cuda.is_available()"
    )

    @property
    def environment(self) -> dict[str, str]:
        """Return what every process adds to its environment: JAX on the GPU, ``src`` on the path."""
        return {"JAX_PLATFORMS": "cuda,cpu", "PYTHONPATH": self.project}


MODAL = Modal()
CONTAINER = Container()
