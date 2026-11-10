"""Step 8: a generated markdown summary of every saved result.

The tables behind ``RESULTS.md`` (`amortized_stockout.report.tables`): the
panel fit (filtered vs sampled path), the cold-start scores at every context
length, strata, the breakdown by test-day availability, the paired
bootstraps against the final system, the pre-registered criteria, the
simulation-based checks and the amortizers' training.
"""

from __future__ import annotations

import logging

from amortized_stockout.report import tables
from amortized_stockout.report.results import Results
from common import parse, setup

log = logging.getLogger(__name__)


def section(title: str, body: str) -> list[str]:
    """A markdown section."""
    return [f"## {title}", "", body, ""]


def main() -> None:
    """Run step 8."""
    args = parse("Write the generated summary.")
    cfg, paths = setup(args)
    results = Results.load(args.preset, args.output_dir)
    k = cfg.headline_context
    lines = [
        f"# Generated summary ({cfg.name})",
        "",
        f"{cfg.n_forecast_samples} forecast samples per series; final = ensemble of "
        f"{cfg.n_replicates} amortizer replicates. Scaled scores divide by the series' "
        "training-window mean (floored at one unit).",
        "",
        *section("Data", tables.markdown(tables.data_overview(results))),
        *section("Pre-registered success criteria", tables.markdown(tables.criteria(results))),
        *section(
            "Panel fit: path filtered (dynestyx) vs sampled",
            tables.markdown(tables.path_comparison(results)),
        ),
        *section(
            "Scaled sales CRPS by context length",
            tables.markdown(tables.scores_by_context(results)),
        ),
        *section(
            "Scaled counterfactual-demand CRPS by context length",
            tables.markdown(tables.scores_by_context(results, "demand_crps_scaled")),
        ),
        *section(
            "90% coverage by context length",
            tables.markdown(tables.scores_by_context(results, "coverage")),
        ),
    ]
    for context in results.contexts:
        lines += section(
            f"All scores at k = {context}", tables.markdown(tables.scores(results, context))
        )
    lines += [
        *section(
            f"Strata at k = {k} (scaled sales CRPS)", tables.markdown(tables.strata(results, k))
        ),
        *section(
            f"By test-day availability at k = {k}",
            tables.markdown(tables.by_availability(results, k)),
        ),
    ]
    for target in ("sales", "demand", "sales|severe stockout", "sales|in stock"):
        for context in results.contexts:
            frame = tables.bootstrap(results, k=context, target=target)
            if frame.height:
                lines += section(
                    f"Paired bootstraps, final - other: {target}, k = {context}",
                    tables.markdown(frame),
                )
    lines += [
        *section("Simulation-based checks", tables.markdown(tables.sbc(results))),
        *section("Amortizer training", tables.markdown(tables.training(results))),
        *section("Prior predictive check", tables.markdown(tables.prior_check(results))),
        *section(
            f"Recovery of the cold series at k = {k}", tables.markdown(tables.recovery(results, k))
        ),
    ]
    paths.summary.write_text("\n".join(lines))
    log.info("wrote %s", paths.summary)


if __name__ == "__main__":
    main()
