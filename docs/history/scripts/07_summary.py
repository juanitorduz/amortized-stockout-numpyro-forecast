"""Step 7: collect every saved output into Markdown tables (``outputs/<preset>/summary.md``).

Also computes the stratified posterior contraction of the availability
parameters on the held-out simulated windows: ``floor`` and ``b_avail`` can
only be learned from windows that contain a stockout day, so their overall
contraction hides two very different regimes.
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl

from amortized_stockout.amortized.dataset import SimulatedSet, inference_variable_names
from amortized_stockout.amortized.estimator import load_estimator, sample_posterior
from amortized_stockout.config import Config, Paths
from amortized_stockout.evaluation.coldstart import STOCKOUT_THRESHOLD
from common import parse, read_json, setup

log = logging.getLogger(__name__)
KINDS = ("base", "population", "population_endogenous")


def table(frame: pl.DataFrame, columns: list[str], digits: int = 3) -> str:
    """Render selected columns of a frame as a Markdown table."""
    header = "| " + " | ".join(columns) + " |\n|" + "|".join("---" for _ in columns) + "|\n"
    rows = []
    for row in frame.select(columns).iter_rows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return header + "\n".join(rows) + "\n"


def stratified_contraction(cfg: Config, paths: Paths, kind: str) -> dict[str, dict[str, float]]:
    """Contraction of floor and b_avail on simulated windows with / without a stockout day."""
    test = SimulatedSet.load(str(paths.simulated_test(kind)))
    names = inference_variable_names(cfg.n_cov, cfg.feature_names)
    estimator = load_estimator(paths.estimator(kind))
    draws = sample_posterior(estimator, test.summary_variables, num_samples=250, seed=cfg.seed)
    stockout = test.covariates[:, :, 0].min(axis=1) < STOCKOUT_THRESHOLD
    out: dict[str, dict[str, float]] = {}
    for name in ("logit_floor", "log_b_avail", "log_demand_last_proxy"):
        if name == "log_demand_last_proxy":
            i_s, i_l = names.index("log_scale"), names.index("level_last")
            post = draws[..., i_s] + np.log(np.maximum(draws[..., i_l], 1e-3))
            prior = test.inference_variables[:, i_s] + np.log(
                np.maximum(test.inference_variables[:, i_l], 1e-3)
            )
        else:
            i = names.index(name)
            post, prior = draws[..., i], test.inference_variables[:, i]
        prior_var = float(prior.var())
        contraction = 1.0 - post.var(axis=1) / prior_var
        out[name] = {
            "with_stockout": float(np.median(contraction[stockout])),
            "without_stockout": float(np.median(contraction[~stockout])),
            "share_windows_with_stockout": float(stockout.mean()),
        }
    return out


def main() -> None:
    """Run step 7."""
    cfg, paths = setup(parse("Summarize the outputs."))
    parts: list[str] = []
    data = read_json(paths.root / "data_summary.json")
    parts.append("## Data\n\n" + "\n".join(f"- {k}: {v}" for k, v in data.items()) + "\n")
    panel = read_json(paths.panel_metrics)
    parts.append(
        "## Panel model (warm reference on the training series' test window)\n\n"
        f"- {panel['n_series']} series, {panel['n_stores']} stores, "
        f"{panel['t_train']} training days, "
        f"{panel['num_steps']} SVI steps in {panel['seconds_fit']:.0f} s\n"
        + table(
            pl.DataFrame([{"method": m, **v} for m, v in panel["scores"].items()]),
            ["method", "crps", "coverage", "mae_median", "width"],
        )
    )
    rows = []
    strat = {}
    for kind in KINDS:
        if not paths.sbc_metrics(kind).exists():
            continue
        sbc = read_json(paths.sbc_metrics(kind))
        meta = read_json(paths.estimator_meta(kind))
        for name in sbc["contraction"]:
            rows.append(
                {
                    "amortizer": kind,
                    "variable": name,
                    "contraction": sbc["contraction"][name],
                    "z_score": sbc["z_score"][name],
                    "calibration_error": sbc["calibration_error"][name],
                }
            )
        strat[kind] = stratified_contraction(cfg, paths, kind)
        parts.append(
            f"## Amortizer `{kind}`\n\n- prior: {meta['prior']}, "
            f"availability: {meta['availability']}, "
            f"{meta['n_sim']} simulated windows of {meta['context_length']} days "
            f"(burn-in {meta['burn_in']}), "
            f"{meta['n_parameters']:,} parameters, trained in {meta['seconds_train']:.0f} s "
            f"({len(meta['history']['loss'])} epochs, final validation loss "
            f"{meta['history'].get('val_loss', [float('nan')])[-1]:.2f})\n"
        )
    if rows:
        sbc_frame = pl.DataFrame(rows)
        parts.append(
            "## Simulation-based diagnostics (held-out simulated windows)\n\n"
            + table(
                sbc_frame.pivot(on="amortizer", index="variable", values="contraction"),
                ["variable", *[k for k in KINDS if k in strat]],
            )
            + "\nMedian posterior contraction per variable and amortizer. Calibration error "
            "(median absolute deviation between nominal and empirical interval coverage) "
            f"ranges {sbc_frame['calibration_error'].min():.3f}-"
            f"{sbc_frame['calibration_error'].max():.3f}; posterior z-scores range "
            f"{sbc_frame['z_score'].min():.2f} to {sbc_frame['z_score'].max():.2f}.\n\n"
            "Contraction of the availability parameters by stockout presence in the window:\n\n"
            + table(
                pl.DataFrame(
                    [
                        {"amortizer": kind, "variable": v, **d}
                        for kind, dd in strat.items()
                        for v, d in dd.items()
                    ]
                ),
                [
                    "amortizer",
                    "variable",
                    "with_stockout",
                    "without_stockout",
                    "share_windows_with_stockout",
                ],
            )
        )
    scores = pl.read_parquet(paths.coldstart_scores)
    cols = [
        "method",
        "n_series",
        "crps",
        "crps_scaled",
        "coverage",
        "mae_median",
        "width",
        "demand_crps_scaled",
        "seconds_cold",
        "seconds_warm",
    ]
    for stratum in ("all", "stockout_in_context", "no_stockout_in_context"):
        sub = scores.filter(pl.col("stratum") == stratum).sort("crps_scaled")
        parts.append(
            f"## Cold-start scores, cold-test series, stratum `{stratum}`\n\n" + table(sub, cols)
        )
    boot = pl.read_parquet(paths.coldstart_bootstrap)
    parts.append(
        "## Paired bootstrap vs `amortized_base` "
        "(scaled CRPS difference; negative is better than the reference)\n\n"
        + table(
            boot,
            [
                "method",
                "target",
                "mean_diff_crps_scaled",
                "ci_low",
                "ci_high",
                "share_series_better",
            ],
        )
    )
    if paths.coldstart_scores_validation.exists():
        val = (
            pl.read_parquet(paths.coldstart_scores_validation)
            .filter(pl.col("stratum") == "all")
            .sort("crps_scaled")
        )
        parts.append(
            "## Cold-validation series (amortizers and baselines only)\n\n"
            + table(val, ["method", "n_series", "crps_scaled", "coverage", "demand_crps_scaled"])
        )
    warm = read_json(paths.warm_vs_cold)
    if warm:
        parts.append(
            "## Warm vs cold on the panel's training series\n\n"
            f"- {warm['n_series']} series; panel refit {warm['panel_fit_seconds']:.0f} s "
            f"({warm['panel_num_steps']} steps) vs amortized "
            f"{warm['amortized_seconds_warm']:.2f} s warm "
            f"/ {warm['amortized_seconds_cold']:.1f} s cold for the whole batch\n"
            + table(
                pl.DataFrame(
                    [
                        {
                            "method": "panel_model (76 days + pooling)",
                            "crps_scaled": warm["panel_model_crps_scaled"],
                            **warm["panel_model"],
                        },
                        {
                            "method": "amortized_base (last 14 days)",
                            "crps_scaled": warm["amortized_base_crps_scaled"],
                            **warm["amortized_base_cold_context"],
                        },
                    ]
                ),
                ["method", "crps", "crps_scaled", "coverage", "mae_median", "width"],
            )
        )
    (paths.root / "summary.md").write_text("\n".join(parts))
    log.info("wrote %s", paths.root / "summary.md")


if __name__ == "__main__":
    main()
