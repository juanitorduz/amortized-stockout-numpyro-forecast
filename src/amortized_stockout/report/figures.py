"""Figures of a finished run.

Every function reads saved outputs (`Results`) and returns a
`matplotlib.figure.Figure` built without pyplot's global state, so the same
call displays inline in a notebook and saves from a script
(``fig.savefig(path)``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.special import expit

from amortized_stockout.config import SPLITS
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.evaluation.scoring import AVAILABILITY_BUCKETS
from amortized_stockout.model.observation import availability_factor
from amortized_stockout.model.panel_model import PRIORS
from amortized_stockout.report.results import Results
from amortized_stockout.report.style import (
    COLORS,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    RC,
    SPLIT_TITLES,
    STOCKOUT,
    context_label,
    label,
)

LINE_METHODS: tuple[str, ...] = (
    "final",
    "v1",
    "v2",
    "reference_vi",
    "mixture_prior",
    "seasonal_naive_adjusted",
    "seasonal_naive",
)
"""Methods drawn in the by-context figure."""


def styled[**P](func: Callable[P, Figure]) -> Callable[P, Figure]:
    """Draw the figure under the shared style (`amortized_stockout.report.style.RC`)."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Figure:
        with mpl.rc_context(RC):
            return func(*args, **kwargs)

    return wrapper


def new_figure(width: float, height: float) -> Figure:
    """A constrained-layout figure without pyplot's global state."""
    return Figure(figsize=(width, height), layout="constrained")


def shade_stockouts(ax: Axes, days: np.ndarray, availability: np.ndarray) -> None:
    """Shade each day by the share of it that was out of stock."""
    for t, missing in zip(days, 1.0 - availability, strict=True):
        if missing > 0.05:
            ax.axvspan(t - 0.5, t + 0.5, color=STOCKOUT, alpha=0.3 * missing, lw=0, zorder=0)


def legend_below(fig: Figure, ax: Axes, ncol: int) -> None:
    """One legend under the figure, from the handles of ``ax``."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol)


# --- data and model ---


@styled
def panel_examples(panel: Panel, *, n: int = 4, title: str = "") -> Figure:
    """Sales, hidden true demand and stockouts of the largest series with sold-out days.

    Parameters
    ----------
    panel
        A saved panel (synthetic data carry the true demand).
    n
        Series to show (an even number fills the grid).
    title
        Figure title.
    """
    sales = panel.values(schema.COL_SALES).T
    availability = panel.values(schema.COL_AVAILABILITY).T
    demand = panel.values(schema.COL_TRUE_DEMAND).T if panel.has_true_demand else None
    has_stockout = (availability < 0.5).any(axis=1)
    order = np.argsort(-panel.scale())
    picks = [i for i in order if has_stockout[i]][:n]
    days = np.arange(panel.duration) - panel.t_train
    fig = new_figure(14, 2.6 * ((n + 1) // 2))
    axes = fig.subplots((n + 1) // 2, 2, sharex=True).ravel()
    for ax, i in zip(axes, picks, strict=False):
        shade_stockouts(ax, days, availability[i])
        ax.plot(days, sales[i], color=INK, lw=1.2, label="sales")
        if demand is not None:
            ax.plot(days, demand[i], color=INK, lw=1.0, ls=":", label="true demand (hidden)")
        ax.axvline(-0.5, color=INK_MUTED, lw=0.8)
        ax.set(title=panel.series_ids[i], ylabel="units")
    for ax in axes[-2:]:
        ax.set_xlabel("day relative to the forecast origin (test window from 0)")
    legend_below(fig, axes[0], 2)
    fig.suptitle(title or "Panel series: shaded red = share of the day out of stock")
    return fig


@styled
def availability_curves(results: Results, *, n_prior: int = 4_000, seed: int = 0) -> Figure:
    """The availability factor: the example's prior against the curves the panel learned.

    Left: the factor ``f(a)`` under the example's prior (median and 90% band;
    what the final system's new-series prior uses) and the panel's per-series
    posterior-mean curves (what the mixture prior carries). Right: the floor
    ``f(0)`` under both.
    """
    posterior = results.panel_posterior()
    floor_learned = posterior["floor"].mean(axis=0)
    b_learned = posterior["b_avail"].mean(axis=0)
    rng = np.random.default_rng(seed)
    floor_prior = expit(rng.normal(PRIORS["floor"][0], PRIORS["floor"][1], n_prior))
    b_prior = np.exp(rng.normal(PRIORS["b_avail"][0], PRIORS["b_avail"][1], n_prior))
    grid = np.linspace(0.0, 1.0, 101)
    curves_prior = np.asarray(
        availability_factor(grid[None, :], b_prior[:, None], floor_prior[:, None])
    )
    curves_learned = np.asarray(
        availability_factor(grid[None, :], b_learned[:, None], floor_learned[:, None])
    )
    fig = new_figure(13, 4.2)
    left, right = fig.subplots(1, 2, width_ratios=(1.4, 1))
    for curve in curves_learned:
        left.plot(grid, curve, color=COLORS["mixture"], lw=0.4, alpha=0.18)
    left.plot(
        grid,
        np.median(curves_learned, axis=0),
        color=COLORS["mixture"],
        lw=2.4,
        label="panel posterior, per series (median in bold)",
    )
    lo, mid, hi = np.quantile(curves_prior, [0.05, 0.5, 0.95], axis=0)
    left.fill_between(grid, lo, hi, color=COLORS["hierarchical"], alpha=0.15, lw=0)
    left.plot(
        grid, mid, color=COLORS["hierarchical"], lw=2.4, ls="--", label="example prior (90% band)"
    )
    left.set(
        xlabel="availability a (sales-weighted share of the day in stock)",
        ylabel="factor f(a) on expected demand",
        title="Availability factor",
        ylim=(0, 1.02),
    )
    left.legend(loc="lower right")
    bins = np.geomspace(1e-3, 1.0, 40)
    right.hist(
        floor_prior,
        bins=bins,
        density=True,
        color=COLORS["hierarchical"],
        alpha=0.35,
        label=f"example prior (median {np.median(floor_prior):.3f})",
    )
    right.hist(
        floor_learned,
        bins=bins,
        density=True,
        color=COLORS["mixture"],
        alpha=0.6,
        label=f"panel posterior means (median {np.median(floor_learned):.3f})",
    )
    right.set(
        xscale="log",
        xlabel="floor f(0)",
        ylabel="density",
        title="The floor: sales on a sold-out day",
    )
    right.legend(loc="upper left")
    return fig


@styled
def path_comparison(results: Results) -> Figure:
    """The panel fit with the path filtered vs sampled: loss, per-series recovery, dynamics."""
    losses = results.panel_losses
    recovery = results.panel_recovery
    fig = new_figure(15, 4)
    axes = fig.subplots(1, 3)
    floor = min(float(trace.min()) for trace in losses.values())
    for name, trace in losses.items():
        axes[0].plot(trace, color=COLORS[name], lw=0.7, label=label(name))
    axes[0].set(
        ylim=(floor - 0.02 * abs(floor), floor + 0.25 * abs(floor)),
        xlabel="SVI step",
        ylabel="negative ELBO",
        title="SVI loss (both bound -log p(sales))",
    )
    axes[0].legend()
    if recovery is None or "latent" not in losses:
        return fig
    shared = ("drift_scale", "tau_trend", "phi_trend")
    per_series = [p for p in recovery["parameter"].unique(maintain_order=True) if p not in shared]
    x = np.arange(len(per_series))
    for i, name in enumerate(("kalman", "latent")):
        rows = {
            r["parameter"]: r for r in recovery.filter(pl.col("path") == name).iter_rows(named=True)
        }
        axes[1].bar(
            x + (i - 0.5) * 0.38,
            [np.nan_to_num(rows[p]["rank_correlation"]) for p in per_series],
            width=0.36,
            color=COLORS[name],
            label=label(name),
        )
        axes[2].bar(
            np.arange(len(shared)) + (i - 0.5) * 0.38,
            [rows[p]["posterior_mean"] / rows[p]["truth_mean"] for p in shared],
            width=0.36,
            color=COLORS[name],
            label=label(name),
        )
    axes[1].set_xticks(x, per_series, rotation=30, ha="right")
    axes[1].set(title="per-series parameters: rank correlation with the truth")
    axes[2].axhline(1.0, color=INK_SECONDARY, lw=0.8, ls=":")
    axes[2].set_xticks(np.arange(len(shared)), list(shared))
    axes[2].set(yscale="log", title="shared dynamics: posterior mean / generator mean")
    axes[2].legend()
    return fig


@styled
def prior_marginals(results: Results, names: tuple[str, ...] | None = None) -> Figure:
    """Marginals of the two new-series priors on the unconstrained scale (5-25-50-75-95%)."""
    marginals = results.prior_check["marginals"]
    sources = [s for s in ("hierarchical", "mixture") if s in marginals]
    names = names or (
        "log_scale",
        "init_level",
        "log_sigma",
        "logit_floor",
        "log_b_avail",
        "logit_phi_trend",
        "b_discount_magnitude",
        "b_holiday_flag",
    )
    names = tuple(n for n in names if n in marginals[sources[0]])
    cols = 4
    rows = (len(names) + cols - 1) // cols
    fig = new_figure(14, 1.7 * rows + 0.6)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax, name in zip(axes, names, strict=False):
        for j, source in enumerate(sources):
            q05, q25, q50, q75, q95 = marginals[source][name]
            y = len(sources) - 1 - j
            ax.plot([q05, q95], [y, y], color=COLORS[source], lw=1.4)
            ax.plot([q25, q75], [y, y], color=COLORS[source], lw=6, solid_capstyle="butt")
            ax.plot(q50, y, "o", color="white", markeredgecolor=COLORS[source], markersize=6)
        ax.set(title=name, ylim=(-0.8, len(sources) - 0.2), yticks=[])
        ax.grid(axis="y", visible=False)
    for ax in axes[len(names) :]:
        ax.set_visible(False)
    for source in sources:
        axes[0].plot([], [], color=COLORS[source], lw=6, label=label(source))
    legend_below(fig, axes[0], len(sources))
    return fig


# --- the amortizer ---


@styled
def training_curves(results: Results) -> Figure:
    """Training and validation loss of every amortizer."""
    fig = new_figure(8, 3.6)
    ax = fig.subplots()
    shades = {
        "hierarchical_r0": COLORS["final"],
        "hierarchical_r1": COLORS["final_r1"],
        "mixture_r0": COLORS["mixture_prior"],
    }
    first = next(iter(results.training.values()))
    for name, meta in results.training.items():
        history = meta["history"]
        epochs = np.arange(1, len(history["loss"]) + 1)
        color = shades.get(name, INK_MUTED)
        ax.plot(epochs, history["loss"], color=color, lw=1.8, label=f"{name}: training")
        if "val_loss" in history:
            ax.plot(
                epochs,
                history["val_loss"],
                color=color,
                lw=1.2,
                ls="--",
                label=f"{name}: validation",
            )
    ax.set(
        xlabel="epoch",
        ylabel="negative log posterior density (flow loss)",
        title=(
            f"Amortizer training ({first['n_sim']:,} simulated windows, "
            f"contexts of {first['k_min']}-{first['k_max']} days)"
        ),
    )
    ax.legend(ncol=2, fontsize=8)
    return fig


@styled
def sbc_overview(results: Results, k: int) -> Figure:
    """Per-variable calibration error and contraction on held-out simulations at context ``k``."""
    key = f"k={k}"
    groups = [g for g in ("final", "mixture_prior") if key in results.sbc.get(g, {})]
    variables = list(results.sbc[groups[0]][key]["calibration_error"])
    y = np.arange(len(variables))[::-1]
    fig = new_figure(12, 0.28 * len(variables) + 1.5)
    axes = fig.subplots(1, 2, sharey=True)
    for i, group in enumerate(groups):
        diagnostics = results.sbc[group][key]
        offset = (i - (len(groups) - 1) / 2) * 0.3
        for ax, metric in zip(axes, ("calibration_error", "contraction"), strict=True):
            values = [diagnostics[metric][v] for v in variables]
            ax.plot(values, y + offset, "o", color=COLORS[group], markersize=5, label=label(group))
    axes[0].set(title=f"calibration error ({context_label(k)}; 0 is perfect)", xlabel="error")
    axes[1].set(
        title="posterior contraction (1: the data pin it down)",
        xlabel="contraction",
        xlim=(-0.05, 1.05),
    )
    axes[0].set_yticks(y, variables)
    axes[0].legend(loc="lower right")
    return fig


# --- cold start ---


@styled
def scores_by_context(results: Results) -> Figure:
    """Scaled CRPS (sales, demand) and 90% coverage against the context length."""
    table = results.scores
    contexts = results.contexts
    columns = (
        ("crps_scaled", "sales CRPS / training mean"),
        ("demand_crps_scaled", "counterfactual demand CRPS / training mean"),
        ("coverage", "90% interval coverage (sales)"),
    )
    fig = new_figure(11, 10)
    axes = fig.subplots(len(columns), len(SPLITS), sharex=True)
    low, high = results.evaluation["criteria"].get("coverage_range", [0.85, 0.95])
    for j, split in enumerate(SPLITS):
        rows = table.filter((pl.col("split") == split) & (pl.col("stratum") == "all"))
        for i, (column, title) in enumerate(columns):
            ax = axes[i, j]
            for method in LINE_METHODS:
                sub = rows.filter(pl.col("method") == method).sort("k")
                if not sub.height or sub[column].is_nan().all():
                    continue
                ax.plot(
                    sub["k"].to_numpy(),
                    sub[column].to_numpy(),
                    marker="o",
                    color=COLORS[method],
                    label=label(method),
                    lw=2.6 if method == "final" else 1.4,
                    zorder=3 if method == "final" else 2,
                )
            if column == "coverage":
                ax.axhspan(low, high, color=GRID, alpha=0.6, lw=0, zorder=0)
                ax.axhline(0.9, color=INK_MUTED, lw=0.8, ls=":")
            ax.set(title=f"{SPLIT_TITLES[split]}: {title}")
            ax.set_xticks(contexts, [context_label(k).removeprefix("k = ") for k in contexts])
        axes[-1, j].set_xlabel("days of context k")
    legend_below(fig, axes[0, 0], 4)
    return fig


@styled
def bootstrap_forest(
    results: Results,
    k: int,
    others: tuple[str, ...] = ("v1", "v2", "reference_vi", "mixture_prior", "final_r0", "final_r1"),
) -> Figure:
    """Paired differences ``final - other`` with 95% intervals (left of zero: final better)."""
    frame = results.bootstrap.filter(pl.col("k") == k)
    fig = new_figure(12, 0.45 * len(others) + 1.6)
    axes = fig.subplots(1, len(SPLITS), sharey=True)
    y = np.arange(len(others))[::-1]
    for ax, split in zip(axes, SPLITS, strict=True):
        for target, offset, filled in (("sales", 0.12, True), ("demand", -0.12, False)):
            rows = {
                r["reference"]: r
                for r in frame.filter(
                    (pl.col("split") == split) & (pl.col("target") == target)
                ).iter_rows(named=True)
            }
            for yi, other in zip(y, others, strict=True):
                if other not in rows:
                    continue
                r = rows[other]
                color = COLORS.get(other, INK_MUTED)
                ax.plot([r["ci_low"], r["ci_high"]], [yi + offset] * 2, color=color, lw=1.6)
                ax.plot(
                    r["mean_diff"],
                    yi + offset,
                    "o",
                    color=color,
                    markerfacecolor=color if filled else "white",
                    markersize=6,
                )
        ax.axvline(0.0, color=INK_SECONDARY, lw=0.8)
        ax.set(
            title=f"{SPLIT_TITLES[split]}, {context_label(k)}", xlabel="final - other (scaled CRPS)"
        )
    axes[0].set_yticks(y, [label(o) for o in others])
    axes[0].plot([], [], "o", color=INK_SECONDARY, label="sales")
    axes[0].plot(
        [], [], "o", color=INK_SECONDARY, markerfacecolor="white", label="counterfactual demand"
    )
    axes[0].legend(loc="lower left")
    return fig


@styled
def scores_by_availability(
    results: Results,
    k: int,
    methods: tuple[str, ...] = (
        "final",
        "mixture_prior",
        "v1",
        "v2",
        "reference_vi",
        "seasonal_naive_adjusted",
    ),
) -> Figure:
    """Scaled CRPS and median bias by the test day's realized availability."""
    frame = results.availability.filter(pl.col("k") == k)
    methods = tuple(m for m in methods if m in frame["method"].unique().to_list())
    buckets = [b for b, _, _ in AVAILABILITY_BUCKETS]
    fig = new_figure(12, 6.5)
    axes = fig.subplots(2, len(SPLITS))
    width = 0.8 / len(methods)
    x = np.arange(len(buckets))
    for j, split in enumerate(SPLITS):
        rows = frame.filter(pl.col("split") == split)
        for i, method in enumerate(methods):
            sub = {
                r["availability"]: r
                for r in rows.filter(pl.col("method") == method).iter_rows(named=True)
            }
            for row, column in enumerate(("crps_scaled", "median_bias_scaled")):
                axes[row, j].bar(
                    x + (i - (len(methods) - 1) / 2) * width,
                    [sub.get(b, {}).get(column, np.nan) for b in buckets],
                    width=width * 0.92,
                    color=COLORS[method],
                    label=label(method),
                )
        share = {
            r["availability"]: r["share_of_days"]
            for r in rows.unique("availability").iter_rows(named=True)
        }
        ticks = [f"{b}\n({100 * share.get(b, 0):.0f}% of days)" for b in buckets]
        axes[0, j].set(
            title=f"{SPLIT_TITLES[split]}: sales CRPS / training mean ({context_label(k)})"
        )
        axes[1, j].set(title=f"{SPLIT_TITLES[split]}: median bias / training mean")
        axes[1, j].axhline(0.0, color=INK_SECONDARY, lw=0.8)
        for row in range(2):
            axes[row, j].set_xticks(x, ticks)
    legend_below(fig, axes[0, 0], 3)
    return fig


@styled
def example_forecasts(results: Results, split: str, k: int, *, n: int = 6) -> Figure:
    """Context, test window and forecasts of a few cold series (half with a sold-out test day)."""
    data = results.forecasts(split, k)
    q = data["quantiles"].tolist()
    lo, mid, hi = q.index(0.05), q.index(0.5), q.index(0.95)
    severe = data["availability_test"].min(axis=1) < 0.5
    order = np.argsort(-data["training_scale"])
    picks = [i for i in order if severe[i]][: n // 2] + [i for i in order if not severe[i]][
        : n - n // 2
    ]
    context = data["y_context"].shape[1]
    horizon = data["y_test"].shape[1]
    t_ctx, t_test = np.arange(-context, 0), np.arange(horizon)
    fig = new_figure(15, 6.5)
    axes = fig.subplots(2, (n + 1) // 2).ravel()
    for ax, i in zip(axes, picks, strict=False):
        availability = np.concatenate(
            [data["availability_context"][i], data["availability_test"][i]]
        )
        shade_stockouts(ax, np.arange(-context, horizon), availability)
        ax.plot(t_ctx, data["y_context"][i], color=INK, lw=1.2, label="sales")
        ax.plot(t_test, data["y_test"][i], color=INK, lw=1.2)
        if "demand_test" in data:
            ax.plot(t_test, data["demand_test"][i], color=INK, lw=1.0, ls=":", label="true demand")
        sales = data["final|sales"][:, i]
        ax.fill_between(
            t_test,
            sales[lo],
            sales[hi],
            color=COLORS["final"],
            alpha=0.22,
            lw=0,
            label="final: 90% interval",
        )
        ax.plot(t_test, sales[mid], color=COLORS["final"], label="final: median")
        if "reference_vi|sales" in data:
            ax.plot(
                t_test,
                data["reference_vi|sales"][mid, i],
                color=COLORS["reference_vi"],
                lw=1.4,
                label="reference VI: median",
            )
        ax.axvline(-0.5, color=INK_MUTED, lw=0.8)
        ax.set(title=str(data["series_ids"][i]))
    legend_below(fig, axes[0], 5)
    fig.suptitle(
        f"{SPLIT_TITLES[split]}, {context_label(k)}: forecasts given realized availability "
        "(shaded red: share of the day out of stock)"
    )
    return fig


@styled
def coldstart_recovery(results: Results) -> Figure:
    """Rank correlation of the cold series' posterior means with the generator truth, by k."""
    frame = results.recovery
    fig = new_figure(13, 4)
    axes = fig.subplots(1, len(SPLITS), sharey=True)
    if frame is None:
        return fig
    params = frame["parameter"].unique(maintain_order=True).to_list()
    methods = [
        m
        for m in ("final", "reference_vi", "mixture_prior")
        if m in frame["method"].unique().to_list()
    ]
    for ax, split in zip(axes, SPLITS, strict=True):
        rows = frame.filter(pl.col("split") == split)
        ks = sorted(rows["k"].unique().to_list())
        width = 0.8 / (len(methods) * len(ks))
        x = np.arange(len(params))
        for i, method in enumerate(methods):
            for j, k in enumerate(ks):
                sub = {
                    r["parameter"]: r
                    for r in rows.filter(
                        (pl.col("method") == method) & (pl.col("k") == k)
                    ).iter_rows(named=True)
                }
                offset = (i * len(ks) + j - (len(methods) * len(ks) - 1) / 2) * width
                ax.bar(
                    x + offset,
                    [sub.get(p, {}).get("rank_correlation", np.nan) for p in params],
                    width=width * 0.9,
                    color=COLORS[method],
                    alpha=0.45 + 0.55 * (j + 1) / len(ks),
                    label=f"{label(method)}, {context_label(k)}",
                )
        ax.set_xticks(x, params, rotation=20, ha="right")
        ax.set(title=f"{SPLIT_TITLES[split]}: rank correlation with the generator truth")
    legend_below(fig, axes[0], 3)
    return fig


ALL_FIGURES: dict[str, Callable[[Results], Figure]] = {
    "path_comparison": path_comparison,
    "availability_curves": availability_curves,
    "prior_marginals": prior_marginals,
    "training_curves": training_curves,
    "scores_by_context": scores_by_context,
    "coldstart_recovery": coldstart_recovery,
}
"""Figures that take only the results (the context-dependent ones are drawn separately)."""


def save(fig: Figure, path: str | Path) -> None:
    """Write a figure to ``path`` (format from the suffix) at the shared resolution."""
    fig.savefig(path, dpi=RC["savefig.dpi"], bbox_inches="tight")
