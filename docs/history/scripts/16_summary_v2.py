"""v2 step 6: collect the v2 outputs into ``outputs/<preset>/summary_v2.md``.

Besides the saved tables it computes two context numbers from the synthetic
truth: the variance decomposition of the coefficients into between-store and
within-store parts (how much a store context could tell a new product at
most) and the demand on partial-stockout days relative to the series mean
(how endogenous the stockouts are, which is what biases a pooled
availability curve toward "no effect").
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl

from amortized_stockout.config import Paths
from amortized_stockout.data import schema
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation.coldstart import STOCKOUT_THRESHOLD
from common import parse, read_json, setup

log = logging.getLogger(__name__)


def table(frame: pl.DataFrame, columns: list[str], digits: int = 3) -> str:
    """Render selected columns of a frame as a Markdown table."""
    header = "| " + " | ".join(columns) + " |\n|" + "|".join("---" for _ in columns) + "|\n"
    rows = []
    for row in frame.select(columns).iter_rows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return header + "\n".join(rows) + "\n"


def store_variance_decomposition(truth: pl.DataFrame) -> pl.DataFrame:
    """Between-store and within-store sd of every coefficient in the generator truth."""
    rows = []
    for name in schema.PANEL_FEATURE_NAMES:
        col = f"b_{name}"
        by_store = truth.group_by(schema.COL_STORE).agg(
            pl.col(col).mean().alias("store_mean"), pl.col(col).var(ddof=1).alias("store_var")
        )
        between = float(np.std(by_store["store_mean"].to_numpy(), ddof=1))
        within = float(np.sqrt(np.nanmean(by_store["store_var"].to_numpy())))
        rows.append(
            {
                "coefficient": col,
                "between_store_sd": between,
                "within_store_sd": within,
                "share_variance_explained_by_store": between**2 / (between**2 + within**2),
            }
        )
    return pl.DataFrame(rows)


def path_comparison_section(paths: Paths) -> str:
    """The Kalman-filtered and the sampled-path panel fit side by side."""
    comparison = read_json(paths.path_comparison)
    fits = {k: v for k, v in comparison.items() if k in ("kalman", "latent")}
    if len(fits) < 2:
        return ""
    lines = [
        "\n## Kalman filter (dynestyx) vs sampled path, same model, mean-field SVI\n\n",
        "| quantity | " + " | ".join(fits) + " |\n|---|" + "---|" * len(fits) + "\n",
    ]

    def row(label: str, values: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(values) + " |\n")

    row("SVI steps", [str(f["num_steps"]) for f in fits.values()])
    row("wall time incl. compile (s)", [f"{f['seconds_fit']:.0f}" for f in fits.values()])
    row("ms per step incl. compile", [f"{f['ms_per_step']:.1f}" for f in fits.values()])
    row("latent dimensions", [str(f["latent_dimensions"]) for f in fits.values()])
    row("guide parameters", [str(f["guide_parameters"]) for f in fits.values()])
    row(
        "final negative ELBO (bounds -log p(sales))",
        [f"{f['final_loss']:.0f}" for f in fits.values()],
    )
    for name, transform in (
        ("u_drift_scale", "exp"),
        ("u_tau_trend", "exp"),
        ("u_phi_trend", "sigmoid"),
        ("u_b_avail", "exp"),
        ("u_floor", "sigmoid"),
        ("seasonal_scale", "identity"),
        ("tau_init_level", "identity"),
    ):
        values = []
        for f in fits.values():
            mean, sd = f["globals"][name]
            value = {
                "exp": np.exp(mean),
                "sigmoid": 1.0 / (1.0 + np.exp(-mean)),
                "identity": mean,
            }[transform]
            values.append(f"{value:.4f}" + (f" (sd {sd:.3f})" if transform == "identity" else ""))
        label = name.removeprefix("u_") if transform != "identity" else name
        row(f"`{label}` (posterior mean)", values)
    row(
        "per-series sd of `init_level` means",
        [f"{f['init_level_series_sd']:.3f}" for f in fits.values()],
    )
    row("panel test CRPS (units)", [f"{f['scores']['crps']:.3f}" for f in fits.values()])
    row("panel test 90% coverage", [f"{f['scores']['coverage']:.3f}" for f in fits.values()])
    if all("recovery" in f for f in fits.values()):
        params = list(next(iter(fits.values()))["recovery"])
        for param in params:
            row(
                f"recovery `{param}`: rank corr / median z / 90% cov.",
                [
                    "{:.2f} / {:.2f} / {:.2f}".format(
                        f["recovery"][param]["rank_correlation"] or float("nan"),
                        f["recovery"][param]["z_mean"],
                        f["recovery"][param]["coverage_90"],
                    )
                    for f in fits.values()
                ],
            )
    return "".join(lines)


def stockout_endogeneity(paths: Paths) -> dict[str, float]:
    """True demand on partial/full stockout days relative to each series' mean demand."""
    panel = load_panel(paths.panel("train"))
    if not panel.has_true_demand:
        return {}
    demand = panel.values(schema.COL_TRUE_DEMAND)[: panel.t_train]
    avail = panel.values(schema.COL_AVAILABILITY)[: panel.t_train]
    rel = demand / np.maximum(demand.mean(axis=0, keepdims=True), 1e-6)
    partial = (avail < 0.9) & (avail >= STOCKOUT_THRESHOLD)
    severe = avail < STOCKOUT_THRESHOLD
    return {
        "relative_demand_partial_stockout_days": float(rel[partial].mean()),
        "relative_demand_severe_stockout_days": float(rel[severe].mean()),
        "relative_demand_in_stock_days": float(rel[avail >= 0.9].mean()),
        "share_partial_days": float(partial.mean()),
        "share_severe_days": float(severe.mean()),
    }


def main() -> None:
    """Run v2 step 6."""
    cfg, paths = setup(parse("Summarize the v2 outputs."))
    out: list[str] = [f"# v2 summary ({cfg.name} preset)\n"]

    data = read_json(paths.root / "data_summary.json")
    out.append("## Data and splits\n")
    out.append("```json\n" + "\n".join(f"{k}: {v}" for k, v in data.items()) + "\n```\n")

    panel = read_json(paths.panel_metrics)
    out.append("## Panel fit (hierarchical, path filtered by dynestyx, mean-field SVI)\n")
    out.append(
        f"- {panel['n_series']} series, {panel['n_stores']} stores, {panel['num_steps']} steps, "
        f"{panel['seconds_fit']:.0f}s, final loss {panel['final_loss']:.0f}\n"
    )
    out.append("- test-window scores (sale units):\n")
    for method, s in panel["scores"].items():
        out.append(
            f"  - {method}: CRPS {s['crps']:.3f}, 90% coverage {s['coverage']:.3f}, "
            f"width {s['width']:.2f}\n"
        )
    hyper = np.load(paths.hyperposterior)
    out.append("- hyperposterior (mean ± sd of the draws):\n")
    for name in sorted(hyper.files):
        a = hyper[name]
        if name == "store_ids" or a.ndim > 2 or a.size > 5000:
            continue
        mean, sd = np.round(a.mean(0), 3).ravel(), np.round(a.std(0), 3).ravel()
        out.append(f"  - `{name}`: {mean.tolist()} ± {sd.tolist()}\n")
    if paths.panel_recovery.exists():
        rec = pl.read_parquet(paths.panel_recovery)
        out.append("\nRecovery against the generator truth (series with ≥ 1 unit/day):\n\n")
        out.append(
            table(
                rec,
                [
                    "parameter",
                    "n",
                    "truth_mean",
                    "posterior_mean",
                    "slope",
                    "rank_correlation",
                    "z_mean",
                    "z_sd",
                    "coverage_90",
                ],
            )
        )
        out.append(
            f"\nMean correlation of posterior-mean weekly profile with the true profile: "
            f"{rec['seasonal_profile_correlation'][0]:.3f}\n"
        )

    if paths.path_comparison.exists():
        out.append(path_comparison_section(paths))

    if paths.truth_frame.exists():
        truth = pl.read_parquet(paths.truth_frame)
        out.append("\n## What a store context could tell a new product (generator truth)\n\n")
        out.append(
            table(
                store_variance_decomposition(truth),
                [
                    "coefficient",
                    "between_store_sd",
                    "within_store_sd",
                    "share_variance_explained_by_store",
                ],
            )
        )
        endo = stockout_endogeneity(paths)
        if endo:
            out.append("\n## Stockout endogeneity (true demand relative to the series mean)\n\n")
            out.append(
                "```json\n" + "\n".join(f"{k}: {v:.3f}" for k, v in endo.items()) + "\n```\n"
            )

    out.append("\n## Amortizers\n")
    for kind in ("store", "nostore", "store_latent"):
        if not paths.estimator_meta(kind).exists():
            continue
        meta = read_json(paths.estimator_meta(kind))
        out.append(
            f"- **{kind}**: {meta['n_sim']} windows (k in [{meta['k_min']}, {meta['k_max']}], "
            f"burn-in {meta['burn_in']}), {meta['n_parameters']} parameters, simulated in "
            f"{meta['seconds_simulate']:.0f}s, trained in {meta['seconds_train']:.0f}s, "
            f"final loss {meta['history']['loss'][-1]:.3f}\n"
        )
        sbc = read_json(paths.sbc_metrics(kind))
        names = ["log_scale", "level_last", "log_sigma", "log_b_avail", "logit_floor", "seasonal_0"]
        names += [f"b_{n}" for n in cfg.feature_names]
        for block in ("mixed_k", *[f"k={k}" for k in cfg.eval_contexts]):
            if block not in sbc:
                continue
            d = sbc[block]["all"]
            parts = [
                f"{n}: c={d['contraction'][n]:.2f}, cal={d['calibration_error'][n]:.3f}"
                for n in names
                if n in d["contraction"]
            ]
            out.append(f"  - {block}: " + "; ".join(parts) + "\n")
            if "new_store" in sbc[block]:
                dn, dk = sbc[block]["new_store"], sbc[block]["known_store"]
                out.append(
                    "    - contraction known vs new store: "
                    + "; ".join(
                        f"{n}: {dk['contraction'][n]:.2f} vs {dn['contraction'][n]:.2f}"
                        for n in ("level_last", *[f"b_{n}" for n in cfg.feature_names])
                    )
                    + "\n"
                )

    if paths.coldstart_scores_v2.exists():
        scores = pl.read_parquet(paths.coldstart_scores_v2)
        boots = pl.read_parquet(paths.coldstart_bootstrap_v2)
        out.append("\n## Cold-start scores (stratum = all)\n")
        for split in ("cold_known", "cold_new"):
            out.append(f"\n### {split}\n\n")
            part = scores.filter((pl.col("split") == split) & (pl.col("stratum") == "all")).sort(
                "k", "method"
            )
            out.append(
                table(
                    part,
                    [
                        "k",
                        "method",
                        "crps",
                        "crps_scaled",
                        "coverage",
                        "width",
                        "demand_crps_scaled",
                        "seconds_cold",
                        "seconds_warm",
                    ],
                )
            )
            out.append(
                "\nPaired bootstrap vs the reference (negative = better than reference):\n\n"
            )
            out.append(
                table(
                    boots.filter(pl.col("split") == split).sort("k", "target", "method"),
                    [
                        "k",
                        "target",
                        "method",
                        "reference",
                        "mean_diff_crps_scaled",
                        "ci_low",
                        "ci_high",
                        "share_series_better",
                    ],
                    digits=4,
                )
            )
        strata = scores.filter(
            (pl.col("stratum") != "all")
            & pl.col("method").is_in(
                ["amortized_store", "amortized_store_latent_path", "svi_hierarchical"]
            )
        ).sort("split", "k", "stratum", "method")
        out.append("\n### Strata (store-aware amortizer and VI reference)\n\n")
        out.append(
            table(
                strata,
                [
                    "split",
                    "k",
                    "stratum",
                    "method",
                    "n_series",
                    "crps_scaled",
                    "coverage",
                    "demand_crps_scaled",
                ],
            )
        )

    if paths.coldstart_series_scores_v2.exists():
        series = pl.read_parquet(paths.coldstart_series_scores_v2)
        known = series.filter(pl.col("split") == "cold_known")
        store = known.filter(pl.col("method") == "amortized_store")
        control = known.filter(pl.col("method") == "amortized_store_as_new")
        if not store.is_empty() and not control.is_empty():
            paired = store.join(
                control.select("series_id", "k", pl.col("crps_scaled").alias("crps_control")),
                on=["series_id", "k"],
            ).with_columns(
                (pl.col("crps_scaled") - pl.col("crps_control")).alias("gain"),
                pl.when(pl.col("siblings") >= 3)
                .then(pl.lit("3+"))
                .otherwise(pl.col("siblings").cast(pl.Utf8))
                .alias("siblings_group"),
            )
            summary = (
                paired.group_by("k", "siblings_group")
                .agg(
                    pl.len().alias("n"),
                    pl.col("gain").mean().alias("mean_gain"),
                    (pl.col("gain").std(ddof=1) / pl.len().sqrt()).alias("se"),
                    (pl.col("gain") < 0).mean().alias("share_better"),
                )
                .sort("k", "siblings_group")
            )
            out.append(
                "\n## Store context gain, paired on known-store series (store - global context)\n\n"
            )
            out.append(
                table(
                    summary,
                    ["k", "siblings_group", "n", "mean_gain", "se", "share_better"],
                    digits=4,
                )
            )

    if paths.amortizer_recovery_v2.exists():
        rec = pl.read_parquet(paths.amortizer_recovery_v2)
        out.append("\n## Amortized posterior vs generator truth (cold series, ≥ 1 unit/day)\n\n")
        out.append(
            table(
                rec.sort("method", "split", "k", "parameter"),
                [
                    "method",
                    "split",
                    "k",
                    "parameter",
                    "n",
                    "slope",
                    "rank_correlation",
                    "z_mean",
                    "z_sd",
                    "coverage_90",
                ],
            )
        )

    if paths.evaluation_meta_v2.exists():
        meta = read_json(paths.evaluation_meta_v2)
        out.append("\n## Evaluation metadata\n\n")
        out.append("```json\n" + "\n".join(f"{k}: {v}" for k, v in meta.items()) + "\n```\n")

    path = paths.root / "summary_v2.md"
    path.write_text("".join(out))
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
