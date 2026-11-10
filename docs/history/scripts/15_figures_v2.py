"""v2 step 5: figures of the cold-start evaluation.

- ``coldstart_by_k.png``: scaled CRPS of every method against the context
  length, per split (day 0 included).
- ``store_context_gain.png``: the paired store-vs-global gain on known-store
  series, by number of panel siblings.
- ``cold_examples.png``: context, truth and forecast bands of a few cold
  series at ``k = 14`` (store-aware amortizer and the VI reference).
- ``amortizer_recovery.png``: posterior means against the generator truth of
  the cold series (demand at the origin and the holiday effect).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from amortized_stockout.config import Paths
from common import parse, setup

log = logging.getLogger(__name__)
METHODS = {
    "amortized_store": ("amortized (store context)", "C0", "-"),
    "amortized_store_as_new": ("amortized (store model, global context)", "C0", "--"),
    "amortized_nostore": ("amortized (no store context)", "C1", "-"),
    "amortized_store_latent_path": ("amortized (store; prior from sampled-path fit)", "C4", "--"),
    "svi_hierarchical": ("per-series mean-field VI", "C2", "-"),
    "seasonal_naive_availability_adjusted": ("seasonal naive (availability-adjusted)", "C7", ":"),
    "day0_hierarchical_store": ("day 0: hierarchical predictive (store)", "C0", "-"),
    "day0_hierarchical_global": ("day 0: hierarchical predictive (global)", "C1", "-"),
    "day0_latent_path_store": ("day 0: predictive from sampled-path fit", "C4", "-"),
    "store_siblings": ("day 0: store siblings", "C7", ":"),
}


def by_k_figure(scores: pl.DataFrame, path: Path) -> None:
    """Scaled CRPS against the context length, per split."""
    splits = scores["split"].unique().sort().to_list()
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4.2), sharey=True)
    for ax, split in zip(np.atleast_1d(axes), splits, strict=True):
        part = scores.filter((pl.col("split") == split) & (pl.col("stratum") == "all"))
        for method, (label, color, style) in METHODS.items():
            rows = part.filter(pl.col("method") == method).sort("k")
            if rows.is_empty():
                continue
            marker = "s" if method.startswith("day0") or method == "store_siblings" else "o"
            ax.plot(
                rows["k"].to_numpy(),
                rows["crps_scaled"].to_numpy(),
                marker=marker,
                color=color,
                ls=style,
                label=label,
            )
        ax.set(title=split.replace("_", " "), xlabel="context length k (days)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set(ylabel="scaled CRPS (sales), lower is better")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Cold-start forecast skill against the context length")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def store_gain_figure(series_scores: pl.DataFrame, path: Path) -> None:
    """Paired store-vs-global CRPS difference on known-store series, by panel siblings."""
    known = series_scores.filter(pl.col("split") == "cold_known")
    store = known.filter(pl.col("method") == "amortized_store")
    control = known.filter(pl.col("method") == "amortized_store_as_new")
    if store.is_empty() or control.is_empty():
        return
    paired = store.join(
        control.select("series_id", "k", pl.col("crps_scaled").alias("crps_control")),
        on=["series_id", "k"],
    ).with_columns(
        (pl.col("crps_scaled") - pl.col("crps_control")).alias("gain"),
        pl.when(pl.col("siblings") >= 3)
        .then(pl.lit("3+"))
        .otherwise(pl.col("siblings").cast(pl.Utf8))
        .alias("sibling_group"),
    )
    ks = paired["k"].unique().sort().to_list()
    fig, axes = plt.subplots(1, len(ks), figsize=(4.5 * len(ks), 4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), ks, strict=True):
        part = paired.filter(pl.col("k") == k)
        groups = sorted(part["sibling_group"].unique().to_list())
        data = [part.filter(pl.col("sibling_group") == g)["gain"].to_numpy() for g in groups]
        ax.boxplot(
            data,
            tick_labels=[f"{g}\n(n={len(d)})" for g, d in zip(groups, data, strict=True)],
            showfliers=False,
        )
        ax.axhline(0.0, color="gray", ls=":")
        ax.set(title=f"k = {k}", xlabel="panel siblings of the store")
    np.atleast_1d(axes)[0].set(ylabel="scaled CRPS: store context - global context")
    fig.suptitle(
        "Store context gain on known-store series (paired, negative = store context helps)"
    )
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def examples_figure(paths: Paths, split: str, k: int, path: Path, n_examples: int = 4) -> None:
    """Context, truth and forecast bands of a few cold series."""
    file = paths.coldstart_forecasts_v2(split, k)
    if not file.exists():
        return
    with np.load(file) as data:
        y_context, y_test = data["y_context"], data["y_test"]
        demand = data.get("demand_test", None)
        avail = data["availability_test"]
        store = data["sales__amortized_store"]
        svi = data["sales__svi_hierarchical"]
        dem_store = data.get("demand__amortized_store")
    rng = np.random.default_rng(0)
    # Prefer series with a stockout day in the test window: that is where demand ≠ sales.
    candidates = np.flatnonzero(avail.min(axis=1) < 0.5)
    if len(candidates) < n_examples:
        candidates = np.arange(y_test.shape[0])
    picks = rng.choice(candidates, size=min(n_examples, len(candidates)), replace=False)
    fig, axes = plt.subplots(1, len(picks), figsize=(4.6 * len(picks), 3.8), sharey=False)
    kk, h = y_context.shape[1], y_test.shape[1]
    t_ctx, t_fc = np.arange(-kk, 0), np.arange(h)
    for ax, i in zip(np.atleast_1d(axes), picks, strict=True):
        ax.plot(t_ctx, y_context[i], color="k", lw=1, label="context sales")
        ax.plot(t_fc, y_test[i], color="k", lw=1.5, marker=".", label="test sales")
        if demand is not None:
            ax.plot(t_fc, demand[i], color="C3", lw=1, ls="--", label="true demand")
        for samples, color, label in (
            (store, "C0", "amortized (store)"),
            (svi, "C2", "mean-field VI"),
        ):
            lo, mid, hi = np.quantile(samples[i], [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(t_fc, lo, hi, color=color, alpha=0.18)
            ax.plot(t_fc, mid, color=color, lw=1.2, label=label)
        if dem_store is not None:
            ax.plot(
                t_fc,
                np.median(dem_store[i], axis=0),
                color="C0",
                lw=1,
                ls=":",
                label="amortized demand",
            )
        stock = avail[i] < 0.5
        if stock.any():
            ax.scatter(
                t_fc[stock],
                np.zeros(stock.sum()),
                marker="x",
                color="C3",
                s=30,
                label="stockout day",
            )
        ax.axvline(-0.5, color="gray", ls=":")
        ax.set(title=f"series {i}", xlabel="day (0 = first forecast day)")
    np.atleast_1d(axes)[0].set(ylabel="sales")
    np.atleast_1d(axes)[0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle(f"{split.replace('_', ' ')}, k = {k}: 90% bands")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def recovery_figure(recovery: pl.DataFrame, path: Path) -> None:
    """Slope and coverage of the amortized posterior against the generator truth, per k."""
    part = recovery.filter(pl.col("method") == "amortized_store")
    if part.is_empty():
        return
    quantities = part["parameter"].unique().sort().to_list()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for split, marker in (("cold_known", "o"), ("cold_new", "s")):
        for k in sorted(part["k"].unique().to_list()):
            rows = part.filter((pl.col("split") == split) & (pl.col("k") == k))
            if rows.is_empty():
                continue
            x = [quantities.index(q) for q in rows["parameter"].to_list()]
            axes[0].scatter(x, rows["slope"].to_numpy(), marker=marker, label=f"{split}, k={k}")
            axes[1].scatter(
                x, rows["coverage_90"].to_numpy(), marker=marker, label=f"{split}, k={k}"
            )
    axes[0].axhline(1.0, color="gray", ls=":")
    axes[1].axhline(0.9, color="gray", ls=":")
    axes[0].set(title="regression slope of posterior mean on truth (1 = no shrinkage)")
    axes[1].set(title="90% interval coverage of the truth")
    for ax in axes:
        ax.set_xticks(range(len(quantities)), quantities, rotation=30, ha="right", fontsize=8)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Store-aware amortizer: recovery of the cold series' generator truth")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def kalman_gain_figure(boots: pl.DataFrame, recovery: pl.DataFrame | None, path: Path) -> None:
    """Downstream effect of the Kalman filter: sampled-path prior minus Kalman prior, by k."""
    part = boots.filter(pl.col("method") == "amortized_store_latent_path")
    if part.is_empty():
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    styles = {"cold_known": "o", "cold_new": "s"}
    for j, target in enumerate(("sales", "demand")):
        for split, marker in styles.items():
            rows = part.filter((pl.col("split") == split) & (pl.col("target") == target)).sort("k")
            if rows.is_empty():
                continue
            k = rows["k"].to_numpy() + (0.4 if split == "cold_new" else 0.0) + 0.8 * j
            mean = rows["mean_diff_crps_scaled"].to_numpy()
            err = np.stack([mean - rows["ci_low"].to_numpy(), rows["ci_high"].to_numpy() - mean])
            axes[0].errorbar(
                k,
                mean,
                yerr=err,
                fmt=marker,
                color=f"C{j}",
                capsize=3,
                label=f"{target}, {split.replace('_', ' ')}",
            )
    axes[0].axhline(0.0, color="gray", ls=":")
    axes[0].set(
        xlabel="context length k (days)",
        ylabel="scaled CRPS difference (95% CI)",
        title="sampled-path prior minus Kalman prior (positive = Kalman better)",
    )
    axes[0].legend(fontsize=8)
    if recovery is not None:
        level = recovery.filter(pl.col("parameter") == "log_demand_origin")
        for method, color, label in (
            ("amortized_store", "C0", "Kalman prior"),
            ("amortized_store_latent_path", "C4", "sampled-path prior"),
        ):
            for split, marker in styles.items():
                rows = level.filter((pl.col("method") == method) & (pl.col("split") == split))
                rows = rows.sort("k")
                if rows.is_empty():
                    continue
                axes[1].plot(
                    rows["k"].to_numpy(),
                    rows["coverage_90"].to_numpy(),
                    marker=marker,
                    color=color,
                    ls="-" if split == "cold_known" else "--",
                    label=f"{label}, {split.replace('_', ' ')}",
                )
        axes[1].axhline(0.9, color="gray", ls=":")
        axes[1].set(
            xlabel="context length k (days)",
            ylabel="90% interval coverage",
            title="demand level at the forecast origin vs generator truth",
        )
        axes[1].legend(fontsize=8)
    fig.suptitle("What integrating the path out (dynestyx Kalman filter) buys at cold start")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run v2 step 5."""
    _cfg, paths = setup(parse("Figures of the v2 cold-start evaluation."))
    scores = pl.read_parquet(paths.coldstart_scores_v2)
    series_scores = pl.read_parquet(paths.coldstart_series_scores_v2)
    by_k_figure(scores, paths.figures / "coldstart_by_k.png")
    store_gain_figure(series_scores, paths.figures / "store_context_gain.png")
    for split in ("cold_known", "cold_new"):
        examples_figure(paths, split, 14, paths.figures / f"cold_examples_{split}.png")
    recovery = (
        pl.read_parquet(paths.amortizer_recovery_v2)
        if paths.amortizer_recovery_v2.exists()
        else None
    )
    kalman_gain_figure(
        pl.read_parquet(paths.coldstart_bootstrap_v2), recovery, paths.figures / "kalman_gain.png"
    )
    if paths.amortizer_recovery_v2.exists():
        recovery_figure(
            pl.read_parquet(paths.amortizer_recovery_v2), paths.figures / "amortizer_recovery.png"
        )
    log.info("figures written to %s", paths.figures)


if __name__ == "__main__":
    main()
