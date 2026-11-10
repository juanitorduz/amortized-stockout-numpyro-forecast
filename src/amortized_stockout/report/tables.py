"""Tables of a finished run, as polars frames (and their markdown rendering)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from amortized_stockout.config import SPLITS
from amortized_stockout.report.results import Results
from amortized_stockout.report.style import METHODS, context_label

if TYPE_CHECKING:
    from IPython.display import Markdown

SCORE_COLUMNS: dict[str, str] = {
    "crps_scaled": "sales CRPS / scale",
    "demand_crps_scaled": "demand CRPS / scale",
    "coverage": "90% coverage",
    "width": "90% width",
    "seconds": "seconds",
}
"""Score columns of the stratified table and their display names."""


def by_method_order(
    frame: pl.DataFrame, column: str = "method", *, within: tuple[str, ...] = ("split",)
) -> pl.DataFrame:
    """Rows sorted by ``within`` columns, then the fixed method order (unknown methods last)."""
    rank = {m: i for i, m in enumerate(METHODS)}
    keys = [c for c in within if c in frame.columns]
    return (
        frame.with_columns(
            pl.col(column)
            .replace_strict(rank, default=len(METHODS), return_dtype=pl.Int64)
            .alias("_rank")
        )
        .sort([*keys, "_rank"], maintain_order=True)
        .drop("_rank")
    )


def data_overview(results: Results) -> pl.DataFrame:
    """Sizes of the panel and the cold-start splits."""
    d = results.data_summary
    rows = [
        ("panel series (training)", f"{d['n_train']} in {d['n_train_stores']} stores"),
        ("cold series, known stores", str(d["n_cold_known"])),
        ("cold series, new stores", f"{d['n_cold_new']} in {d['n_cold_new_stores']} stores"),
        ("training days / horizon", f"{d['t_train']} / {d['horizon']}"),
        ("median training-window mean sales", f"{d['scale_median']:.1f}"),
        ("share of days with a severe stockout", f"{d['share_days_severe_stockout']:.1%}"),
        ("share of days fully in stock", f"{d['share_days_in_stock']:.1%}"),
        ("hidden true demand available", "yes" if d["has_true_demand"] else "no"),
    ]
    return pl.DataFrame(rows, schema=["quantity", "value"], orient="row")


def path_comparison(results: Results) -> pl.DataFrame:
    """The panel fit with the path filtered vs sampled: cost, bound, recovery, test scores."""
    comparison = results.path_comparison
    recovery = results.panel_recovery
    rows = []
    for path in ("kalman", "latent"):
        if path not in comparison:
            continue
        m = comparison[path]
        row = {
            "path": path,
            "SVI steps": m["num_steps"],
            "ms / step": m["ms_per_step"],
            "fit seconds": m["seconds_fit"],
            "latent dimensions": m["latent_dimensions"],
            "final -ELBO": m["final_loss"],
            "test CRPS / scale": m["scores"]["crps_scaled"],
            "test 90% coverage": m["scores"]["coverage"],
        }
        rec = m.get("recovery", {})
        row["init_level rank corr."] = rec.get("init_level", {}).get("rank_correlation")
        row["init_level 90% coverage"] = rec.get("init_level", {}).get("coverage_90")
        if recovery is not None:
            sub = recovery.filter(pl.col("path") == path)
            for name in ("drift_scale", "tau_trend"):
                hit = sub.filter(pl.col("parameter") == name)
                row[f"{name} / truth"] = (
                    float(hit["posterior_mean"][0] / hit["truth_mean"][0]) if hit.height else None
                )
        rows.append(row)
    return pl.DataFrame(rows)


def scores(
    results: Results, k: int, *, stratum: str = "all", methods: tuple[str, ...] = METHODS
) -> pl.DataFrame:
    """Scores of the given methods at context length ``k``, one row per split and method."""
    frame = results.scores.filter(
        (pl.col("k") == k) & (pl.col("stratum") == stratum) & pl.col("method").is_in(methods)
    )
    return by_method_order(frame.select("split", "method", "n_series", *SCORE_COLUMNS)).rename(
        SCORE_COLUMNS
    )


def scores_by_context(
    results: Results, column: str = "crps_scaled", methods: tuple[str, ...] = METHODS
) -> pl.DataFrame:
    """One score against the context length: a row per split and method, a column per ``k``."""
    frame = results.scores.filter(
        (pl.col("stratum") == "all") & pl.col("method").is_in(methods)
    ).with_columns(pl.col("k").map_elements(context_label, return_dtype=pl.String).alias("context"))
    wide = frame.pivot(
        on="context", index=["split", "method"], values=column, aggregate_function="first"
    )
    order = [context_label(k) for k in results.contexts]
    present = [c for c in order if c in wide.columns]
    return by_method_order(wide.select("split", "method", *present))


def strata(results: Results, k: int) -> pl.DataFrame:
    """Scaled sales CRPS by stratum at context length ``k``."""
    frame = results.scores.filter(pl.col("k") == k)
    wide = frame.pivot(
        on="stratum", index=["split", "method"], values="crps_scaled", aggregate_function="first"
    )
    return by_method_order(wide)


def by_availability(
    results: Results, k: int, *, methods: tuple[str, ...] = METHODS
) -> pl.DataFrame:
    """Scaled CRPS, median bias and coverage by the test day's availability."""
    frame = results.availability.filter((pl.col("k") == k) & pl.col("method").is_in(methods))
    return by_method_order(
        frame.select(
            "split",
            "method",
            "availability",
            "share_of_days",
            "crps_scaled",
            "median_bias_scaled",
            "coverage",
        ),
        within=("split", "availability"),
    )


def bootstrap(
    results: Results,
    *,
    k: int,
    target: str = "sales",
    others: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Paired bootstraps of ``final - other`` (negative: the final system is better)."""
    frame = results.bootstrap.filter((pl.col("k") == k) & (pl.col("target") == target))
    if others is not None:
        frame = frame.filter(pl.col("reference").is_in(others))
    frame = frame.select(
        "split",
        pl.col("reference").alias("other"),
        "n_series",
        "mean_diff",
        "ci_low",
        "ci_high",
        "share_series_better",
    ).with_columns(
        (pl.col("ci_high") < 0).alias("final better"),
        (pl.col("ci_low") > 0).alias("final worse"),
    )
    return by_method_order(frame, column="other")


def criteria(results: Results) -> pl.DataFrame:
    """The pre-registered success criteria and their verdicts per split."""
    evaluated = results.evaluation["criteria"]
    names = {
        "1_beats_v1_at_headline_k": "1. scaled CRPS below v1 at the headline k",
        "2_stockout_days_vs_v2": "2. stockout days better than v2, in-stock days not worse",
        "3_coverage_in_range": "3. 90% coverage within the target range at every k",
        "4_beats_reference_and_baselines": "4. better than reference VI and baselines at every k",
    }
    rows = []
    for key, title in names.items():
        verdicts = evaluated.get(key, {})
        rows.append(
            {
                "criterion": title,
                **{split: _verdict(verdicts.get(split, {}).get("pass")) for split in SPLITS},
            }
        )
    return pl.DataFrame(rows)


def _verdict(value: object) -> str:
    if value is None:
        return "not evaluated"
    return "pass" if value else "fail"


def sbc(results: Results) -> pl.DataFrame:
    """Simulation-based checks: worst calibration error and contraction of key quantities."""
    rows = []
    for amortizer, by_k in results.sbc.items():
        for k_label, diagnostics in by_k.items():
            contraction = diagnostics["contraction"]
            rows.append(
                {
                    "amortizer": amortizer,
                    "k": int(k_label.removeprefix("k=")),
                    "max calibration error": diagnostics["max_calibration_error"]["all"],
                    "contraction: log demand at origin": contraction["log_demand_last"],
                    "contraction: log scale": contraction["log_scale"],
                    "contraction: level at origin": contraction["level_last"],
                    "contraction: availability floor": contraction["logit_floor"],
                }
            )
    return pl.DataFrame(rows)


def prior_check(results: Results) -> pl.DataFrame:
    """Prior predictive vs panel: quantiles over series of three sales summaries."""
    check = results.prior_check
    quantiles = check["quantiles"]
    rows = []
    for source in ("panel_last_window", "hierarchical", "mixture"):
        for statistic, values in check[source].items():
            rows.append(
                {
                    "source": source,
                    "statistic": statistic,
                    **{f"q{round(100 * q):02d}": v for q, v in zip(quantiles, values, strict=True)},
                }
            )
    return pl.DataFrame(rows).sort("statistic", maintain_order=True)


def training(results: Results) -> pl.DataFrame:
    """Size, cost and final losses of every trained amortizer."""
    rows = []
    for name, meta in results.training.items():
        history = meta["history"]
        rows.append(
            {
                "amortizer": name,
                "simulated windows": meta["n_sim"],
                "parameters": meta["n_parameters"],
                "simulate (s)": meta["seconds_simulate"],
                "train (s)": meta["seconds_train"],
                "epochs": len(history["loss"]),
                "final loss": history["loss"][-1],
                "final validation loss": history.get("val_loss", [np.nan])[-1],
            }
        )
    return pl.DataFrame(rows)


def recovery(results: Results, k: int, *, methods: tuple[str, ...] = METHODS) -> pl.DataFrame:
    """Cold series' posteriors against the generator truth at context length ``k``."""
    if results.recovery is None:
        return pl.DataFrame()
    frame = results.recovery.filter((pl.col("k") == k) & pl.col("method").is_in(methods)).select(
        "split",
        "method",
        "parameter",
        "n",
        "rank_correlation",
        "slope",
        "z_mean",
        "z_sd",
        "coverage_90",
    )
    return by_method_order(frame, within=("split", "parameter"))


def fmt(value: object, digits: int = 3) -> str:
    """Format one table cell."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float | np.floating):
        return "-" if not np.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def markdown(frame: pl.DataFrame, digits: int = 3) -> str:
    """A polars frame as a markdown table."""

    def cell(value: object) -> str:
        return fmt(value, digits).replace("|", "\\|")

    header = "| " + " | ".join(cell(c) for c in frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.iter_rows()]
    return "\n".join([header, rule, *rows])


def show(frame: pl.DataFrame, digits: int = 3) -> Markdown:
    """Display a table in a notebook (rendered markdown, floats rounded to ``digits``)."""
    from IPython.display import Markdown

    return Markdown(markdown(frame, digits))
