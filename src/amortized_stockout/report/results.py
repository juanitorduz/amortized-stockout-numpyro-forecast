"""A finished run's saved outputs, loaded once."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from amortized_stockout.config import PRESETS, Config, Paths
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.io import load_npz
from amortized_stockout.model.priors import PriorKind

AMORTIZERS: tuple[tuple[PriorKind, int], ...] = (
    ("hierarchical", 0),
    ("hierarchical", 1),
    ("mixture", 0),
)
"""``(prior, replicate)`` of the trained amortizers whose sidecars are loaded."""


def project_root(start: Path | None = None) -> Path:
    """The repository root: the first directory upwards that holds ``pyproject.toml``."""
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        if (directory / "pyproject.toml").exists():
            return directory
    msg = f"No pyproject.toml above {here}."
    raise FileNotFoundError(msg)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Results:
    """Every table-like output of one run (steps 1-6 of the pipeline).

    Attributes
    ----------
    cfg, paths
        The preset and its output locations.
    data_summary
        Sizes of the panel and the splits.
    path_comparison
        The panel fit with the path filtered vs sampled.
    panel_losses
        ELBO traces of the two panel fits.
    panel_recovery
        Panel fit vs the generator truth, both paths (synthetic data only).
    prior_check
        Prior predictive statistics and marginals of the two priors.
    training
        Amortizer sidecars keyed ``"<prior>_r<replicate>"``.
    sbc
        Simulation-based checks per amortizer and context length.
    scores
        Stratified scores of every method, split and context length.
    availability
        Scores by test-day availability.
    bootstrap
        Paired bootstraps, final minus other.
    recovery
        Cold series' posteriors vs the generator truth (synthetic data only).
    evaluation
        Timings, sizes and the evaluated success criteria.
    """

    cfg: Config
    paths: Paths
    data_summary: dict[str, Any]
    path_comparison: dict[str, Any]
    panel_losses: dict[str, np.ndarray]
    panel_recovery: pl.DataFrame | None
    prior_check: dict[str, Any]
    training: dict[str, dict[str, Any]]
    sbc: dict[str, Any]
    scores: pl.DataFrame
    availability: pl.DataFrame
    bootstrap: pl.DataFrame
    recovery: pl.DataFrame | None
    evaluation: dict[str, Any]

    @classmethod
    def load(cls, preset: str = "final", output_dir: str | Path | None = None) -> Results:
        """Load the outputs of ``preset`` (default: ``<repository>/outputs``).

        Raises
        ------
        FileNotFoundError
            If the run has not finished (``make all PRESET=<preset>`` writes them).
        """
        cfg = PRESETS[preset]
        root = Path(output_dir) if output_dir is not None else project_root() / "outputs"
        paths = Paths(root=root / cfg.name)
        if not paths.evaluation_meta.exists():
            msg = (
                f"No finished run in {paths.root}: run `make all PRESET={preset}` "
                "(the evaluation writes evaluation.json last)."
            )
            raise FileNotFoundError(msg)

        def optional(path: Path) -> pl.DataFrame | None:
            return pl.read_parquet(path) if path.exists() else None

        return cls(
            cfg=cfg,
            paths=paths,
            data_summary=_json(paths.data_summary),
            path_comparison=_json(paths.path_comparison),
            panel_losses=load_npz(paths.panel_losses),
            panel_recovery=optional(paths.panel_recovery),
            prior_check=_json(paths.prior_check),
            training={
                f"{prior}_r{replicate}": _json(paths.estimator_meta(prior, replicate))
                for prior, replicate in AMORTIZERS
                if paths.estimator_meta(prior, replicate).exists()
            },
            sbc=_json(paths.sbc),
            scores=pl.read_parquet(paths.scores_table),
            availability=pl.read_parquet(paths.by_availability),
            bootstrap=pl.read_parquet(paths.bootstrap),
            recovery=optional(paths.amortizer_recovery),
            evaluation=_json(paths.evaluation_meta),
        )

    @property
    def contexts(self) -> list[int]:
        """Evaluated context lengths, day 0 first."""
        return [0, *self.cfg.eval_contexts]

    def panel(self, split: str) -> Panel:
        """A saved panel (``train``, ``cold_known``, ``cold_new``)."""
        return load_panel(self.paths.panel(split))

    def panel_posterior(self) -> dict[str, np.ndarray]:
        """Per-series posterior draws of the panel fit."""
        return load_npz(self.paths.panel_posterior)

    def forecasts(self, split: str, k: int) -> dict[str, np.ndarray]:
        """Context, test window and forecast quantiles of one split and context length."""
        return load_npz(self.paths.forecasts(split, k))
