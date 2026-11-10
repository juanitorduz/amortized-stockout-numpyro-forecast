"""Step 5: figures from the saved evaluation outputs.

Produces: cold-start score bars (scaled CRPS and coverage by method, with
stockout strata), forecast fans for a few cold-test series (observed sales
with the amortized sales forecast and the counterfactual demand forecast
against the hidden true demand), the amortized vs mean-field-VI posterior of
the availability factor for a stockout-heavy series, and the training
histories.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from amortized_stockout.amortized.dataset import split_targets
from amortized_stockout.io import load_npz
from amortized_stockout.model.availability import availability_factor
from amortized_stockout.model.series import unconstrained_to_params
from common import parse, read_json, setup

log = logging.getLogger(__name__)
BANDS = ((0.05, 0.95, 0.25), (0.25, 0.75, 0.45))


def fan(ax: plt.Axes, x: np.ndarray, samples: np.ndarray, color: str, label: str) -> None:
    """Draw median and central 50% / 90% bands of ``samples`` (``(n_samples, horizon)``)."""
    for lo, hi, alpha in BANDS:
        ax.fill_between(
            x,
            np.quantile(samples, lo, axis=0),
            np.quantile(samples, hi, axis=0),
            color=color,
            alpha=alpha,
            lw=0,
        )
    ax.plot(x, np.median(samples, axis=0), color=color, lw=1.5, label=label)


def score_bars(scores: pl.DataFrame, path: Path) -> None:
    """Scaled CRPS and coverage per method, one bar group per stratum."""
    strata = ["all", "stockout_in_context", "no_stockout_in_context"]
    methods = scores.filter(pl.col("stratum") == "all").sort("crps_scaled")["method"].to_list()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    width = 0.25
    for ax, metric in zip(axes, ["crps_scaled", "coverage"], strict=True):
        for j, stratum in enumerate(strata):
            sub = scores.filter(pl.col("stratum") == stratum)
            values = [
                sub.filter(pl.col("method") == m)[metric][0]
                if m in sub["method"].to_list()
                else np.nan
                for m in methods
            ]
            ax.bar(
                np.arange(len(methods)) + (j - 1) * width,
                values,
                width,
                label=stratum,
                color=f"C{j}",
            )
        ax.set_xticks(np.arange(len(methods)), methods, rotation=35, ha="right", fontsize=8)
        ax.set(title=metric)
        if metric == "coverage":
            ax.axhline(0.9, color="gray", ls=":")
        else:
            ax.set_yscale("log")
    axes[0].legend()
    fig.suptitle("Cold-start scores on the held-out series (conditional on realized availability)")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def forecast_fans(fc: dict[str, np.ndarray], path: Path, *, n_show: int = 4) -> None:
    """Context, test sales, amortized sales forecast, counterfactual demand vs true demand."""
    stockout = fc["stockout_in_context"].astype(bool)
    order = np.argsort(fc["availability_context"].min(axis=1))  # most stockout-affected first
    idx = [i for i in order if stockout[i]][: n_show // 2] + [
        i for i in order[::-1] if not stockout[i]
    ][: n_show - n_show // 2]
    k, h = fc["y_context"].shape[1], fc["y_test"].shape[1]
    x_ctx, x_fc = np.arange(-k, 0), np.arange(0, h)
    method = (
        "sales__amortized_population"
        if "sales__amortized_population" in fc
        else "sales__amortized_base"
    )
    demand_key = method.replace("sales__", "demand__")
    fig, axes = plt.subplots(
        len(idx), 1, figsize=(12, 2.8 * len(idx)), sharex=True, layout="constrained"
    )
    for ax, i in zip(np.atleast_1d(axes), idx, strict=True):
        ax.plot(x_ctx, fc["y_context"][i], color="black", lw=1.5, label="observed sales (context)")
        ax.plot(
            x_fc, fc["y_test"][i], color="black", lw=1.5, ls="--", label="observed sales (test)"
        )
        fan(ax, x_fc, fc[method][i], "C0", "amortized sales forecast | realized availability")
        fan(
            ax,
            x_fc,
            fc[demand_key][i],
            "C1",
            "amortized counterfactual expected demand (availability = 1)",
        )
        if fc["demand_test"].size:
            ax.plot(x_fc, fc["demand_test"][i], color="C3", lw=1.2, label="hidden true demand")
        ax.axvline(-0.5, color="gray", ls=":")
        twin = ax.twinx()
        twin.plot(
            np.concatenate([x_ctx, x_fc]),
            np.concatenate([fc["availability_context"][i], fc["availability_test"][i]]),
            color="C2",
            lw=0.9,
            alpha=0.7,
            ls="-.",
        )
        twin.set(ylim=(0, 1.05), ylabel="availability (green, dash-dot)")
        twin.grid(False)
        ax.set(title=f"series {fc['series_ids'][i]}", ylabel="sales")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left")
    fig.supxlabel("day relative to the forecast origin")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def factor_posteriors(fc: dict[str, np.ndarray], path: Path) -> None:
    """Posterior availability-factor curves (amortized vs VI) on stockout-heavy series."""
    stockout = fc["stockout_in_context"].astype(bool)
    candidates = [i for i in np.argsort(fc["availability_context"].min(axis=1)) if stockout[i]][:3]
    grid = np.linspace(0, 1, 101)
    pairs = [(m, m.replace("theta__", "")) for m in fc if m.startswith("theta__")]
    fig, axes = plt.subplots(
        1, len(candidates), figsize=(5 * len(candidates), 4), layout="constrained", sharey=True
    )
    for ax, i in zip(np.atleast_1d(axes), candidates, strict=True):
        for color, (key, label) in zip(["C0", "C1", "C2", "C3", "C4"], pairs, strict=False):
            theta, _ = split_targets(fc[key][i])
            params = unconstrained_to_params(theta)
            curves = np.asarray(
                availability_factor(
                    grid[None, :],
                    np.asarray(params.b_avail)[:, None],
                    np.asarray(params.floor)[:, None],
                )
            )
            fan(ax, grid, curves, color, label)
        ax.set(title=f"series {fc['series_ids'][i]}", xlabel="availability", ylabel="factor")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Posterior availability factor on stockout-heavy cold-start series")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def histories(meta: dict[str, dict], path: Path) -> None:
    """Training and validation losses of every amortizer."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for kind, m in meta.items():
        ax.plot(m["history"]["loss"], label=f"{kind} train")
        if "val_loss" in m["history"]:
            ax.plot(m["history"]["val_loss"], ls="--", label=f"{kind} validation")
    ax.set(
        xlabel="epoch", ylabel="negative log posterior (standardized)", title="Amortizer training"
    )
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run step 5."""
    _, paths = setup(parse("Make the figures."))
    scores = pl.read_parquet(paths.coldstart_scores)
    score_bars(scores, paths.figures / "coldstart_scores.png")
    fc = load_npz(paths.coldstart_forecasts)
    examples = (
        load_npz(paths.coldstart_forecasts_validation)
        if paths.coldstart_forecasts_validation.exists()
        else fc
    )
    forecast_fans(examples, paths.figures / "coldstart_forecast_fans.png")
    meta = {
        k: read_json(paths.estimator_meta(k))
        for k in ("base", "population", "population_endogenous")
        if paths.estimator_meta(k).exists()
    }
    if meta:
        factor_posteriors(fc, paths.figures / "coldstart_factor_posteriors.png")
        histories(meta, paths.figures / "amortizer_training.png")
    log.info("figures written to %s", paths.figures)


if __name__ == "__main__":
    main()
