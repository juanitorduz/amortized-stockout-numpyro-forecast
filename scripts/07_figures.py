"""Step 7: the figures of a finished run (`amortized_stockout.report.figures`).

Reads only saved outputs; the walkthrough notebook draws the same figures
with the same functions.
"""

from __future__ import annotations

import logging

from amortized_stockout.report import figures
from amortized_stockout.report.results import Results
from common import parse, setup

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 7."""
    args = parse("Draw the figures.")
    cfg, paths = setup(args)
    results = Results.load(args.preset, args.output_dir)
    k = cfg.headline_context
    drawn = {name: draw(results) for name, draw in figures.ALL_FIGURES.items()}
    drawn["panel_examples"] = figures.panel_examples(results.panel("cold_known"))
    drawn["sbc_overview"] = figures.sbc_overview(results, k)
    drawn["bootstrap_forest"] = figures.bootstrap_forest(results, k)
    drawn["scores_by_availability"] = figures.scores_by_availability(results, k)
    drawn["example_forecasts"] = figures.example_forecasts(results, "cold_known", k)
    for name, fig in drawn.items():
        figures.save(fig, paths.figures / f"{name}.png")
        log.info("wrote %s", paths.figures / f"{name}.png")


if __name__ == "__main__":
    main()
