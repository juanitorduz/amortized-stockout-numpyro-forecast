"""Step 9: the panel model fitted four ways for the applications notebook.

The random walk filtered by dynestyx (the production model), the same random
walk sampled through its innovations, the filtered fit with availability
ignored, and the filtered fit with the example's availability-curve prior;
see `amortized_stockout.applications.study`. Needs step 1's panel.
"""

from __future__ import annotations

import logging

import polars as pl

from amortized_stockout.applications.study import SMOKE_STUDY, Study, StudyConfig, fit_study
from amortized_stockout.data.panel import load_panel
from common import parse, setup

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 9."""
    args = parse("Fit the panel model four ways for the applications.")
    cfg, paths = setup(args)
    study_cfg = SMOKE_STUDY if cfg.name == "smoke" else StudyConfig()
    panel = load_panel(paths.panel("train"))
    truth = pl.read_parquet(paths.truth_frame) if paths.truth_frame.exists() else None
    study = fit_study(
        Study.directory(paths.root), panel, cfg.panel_feature_names, study_cfg, truth_frame=truth
    )
    for name, fit in study.fits.items():
        log.info(
            "%s: %d steps, %.1f ms/step, final loss %.1f",
            name,
            len(fit.losses),
            fit.ms_per_step,
            float(fit.losses[-500:].mean()),
        )


if __name__ == "__main__":
    main()
