"""Simulation-based diagnostics of an amortizer on held-out simulated windows.

Wraps BayesFlow's diagnostics (posterior contraction, posterior z-score,
calibration error, and the recovery / rank-ECDF / z-score-contraction
figures) and adds the identified product ``log_scale + log(level_last)`` as a
derived quantity, so the prior-driven split between scale and level can be
read next to the quantity the data actually pin down.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Float

from amortized_stockout.typing import typechecked

DERIVED_NAME: str = "log_demand_last"
"""``log_scale + log(level_last)``, the identified combination of scale and level."""


@typechecked
def add_derived(
    draws: Float[np.ndarray, " n n_samples n_targets"],
    targets: Float[np.ndarray, " n n_targets"],
    names: list[str],
) -> tuple[Float[np.ndarray, " n n_samples n_plus"], Float[np.ndarray, " n n_plus"], list[str]]:
    """Append ``log_scale + log(max(level_last, 1e-3))`` to draws and targets."""
    i_scale, i_level = names.index("log_scale"), names.index("level_last")

    def derived(x: np.ndarray) -> np.ndarray:
        return x[..., i_scale] + np.log(np.maximum(x[..., i_level], 1e-3))

    return (
        np.concatenate([draws, derived(draws)[..., None]], axis=-1),
        np.concatenate([targets, derived(targets)[..., None]], axis=-1),
        [*names, DERIVED_NAME],
    )


def sbc_diagnostics(
    draws: Float[np.ndarray, " n n_samples n_targets"],
    targets: Float[np.ndarray, " n n_targets"],
    names: list[str],
    *,
    figure_dir: Path | None = None,
    tag: str = "",
) -> dict[str, dict[str, float]]:
    """Per-variable contraction, z-score and calibration error, with optional figures.

    Parameters
    ----------
    draws
        Posterior draws per simulated window.
    targets
        Ground-truth inference vectors.
    names
        Variable names (layout of the last axis).
    figure_dir
        Where to save the recovery, calibration and z-score/contraction
        figures; ``None`` skips them.
    tag
        Suffix of the figure file names.

    Returns
    -------
    dict
        ``{"contraction": {...}, "z_score": {...}, "calibration_error": {...}}``
        keyed by variable name (medians over windows for contraction and
        z-score, as BayesFlow aggregates them).
    """
    from bayesflow.diagnostics import metrics as bf_metrics
    from bayesflow.diagnostics import plots as bf_plots

    draws, targets, names = add_derived(draws, targets, names)

    def per_variable(result: dict) -> dict[str, float]:
        return {
            name: float(v)
            for name, v in zip(result["variable_names"], np.ravel(result["values"]), strict=True)
        }

    out = {
        "contraction": per_variable(
            bf_metrics.posterior_contraction(draws, targets, variable_names=names)
        ),
        "z_score": per_variable(bf_metrics.posterior_z_score(draws, targets, variable_names=names)),
        "calibration_error": per_variable(
            bf_metrics.calibration_error(draws, targets, variable_names=names)
        ),
    }
    if figure_dir is not None:
        suffix = f"_{tag}" if tag else ""
        show = [
            names.index(n)
            for n in (
                "log_scale",
                "level_last",
                DERIVED_NAME,
                "logit_floor",
                "log_b_avail",
                "log_sigma",
                "slope_last",
                "log_drift_scale",
                "logit_phi_trend",
            )
            if n in names
        ]
        shown = [names[i] for i in show]
        fig = bf_plots.recovery(draws[..., show], targets[..., show], variable_names=shown)
        fig.savefig(figure_dir / f"sbc_recovery{suffix}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        fig = bf_plots.calibration_ecdf(
            draws, targets, variable_names=names, stacked=True, difference=True
        )
        fig.savefig(figure_dir / f"sbc_calibration{suffix}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        fig = bf_plots.z_score_contraction(draws, targets, variable_names=names)
        fig.savefig(figure_dir / f"sbc_z_contraction{suffix}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    return out
