"""Tables and figures of the applications notebook (each reads a `Study` or an `Analysis`)."""

from __future__ import annotations

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from scipy.stats import spearmanr

from amortized_stockout.applications import decisions
from amortized_stockout.applications.analysis import OVERAGE, UNDERAGE, Analysis
from amortized_stockout.applications.study import Study
from amortized_stockout.data import schema
from amortized_stockout.evaluation import baselines, metrics
from amortized_stockout.model.panel_model import PRIORS, SALES_WEIGHTED_AVAILABILITY
from amortized_stockout.report.figures import legend_below, new_figure, shade_stockouts, styled
from amortized_stockout.report.style import INK, INK_MUTED, INK_SECONDARY, STOCKOUT

FIT_LABELS: dict[str, str] = {
    "kalman": "random walk filtered (dynestyx Kalman)",
    "latent": "random walk sampled (innovations)",
    "kalman_naive": "filtered, availability ignored",
    "kalman_example_prior": "filtered, example's availability prior",
}
FIT_COLORS: dict[str, str] = {
    "kalman": "#2a78d6",
    "latent": "#eb6834",
    "kalman_naive": "#8a8984",
    "kalman_example_prior": "#9d4edd",
}
CURVATURE_PRIOR: dict[str, tuple[float, float, str]] = {
    "kalman": SALES_WEIGHTED_AVAILABILITY["b_avail"],
    "kalman_example_prior": PRIORS["b_avail"],
}
"""The availability-curvature prior of each filtered fit (`StudyConfig`'s default)."""
POLICY_COLORS: dict[str, str] = {
    "filtered model, updated daily": "#2a78d6",
    "filtered model, two-week forecast": "#7fb0ea",
    "same model ignoring availability": "#8a8984",
    "seasonal naive on sales": "#eda100",
}
QUANTILES: tuple[float, float, float] = (0.05, 0.5, 0.95)


# --- tables ---


def data_overview(analysis: Analysis) -> pl.DataFrame:
    """Size of the panel and how much demand the stockouts hide."""
    panel, t = analysis.panel, analysis.t_train
    availability, sales, demand = analysis.availability, analysis.sales, analysis.true_demand
    stockout = availability < decisions.STOCKOUT
    hidden = np.where(stockout, demand - sales, 0.0)
    return pl.DataFrame(
        {
            "quantity": [
                "series (store x product)",
                "stores",
                "training days",
                "test days",
                "series-days with a stockout (availability < 0.9)",
                "share of true demand lost to stockouts (training window)",
                "median availability on stockout days",
            ],
            "value": [
                f"{panel.n_series:,}",
                f"{panel.n_stores:,}",
                f"{t}",
                f"{analysis.horizon}",
                f"{stockout.mean():.1%}",
                f"{hidden[:t].sum() / demand[:t].sum():.1%}",
                f"{np.median(availability[stockout]):.2f}",
            ],
        }
    )


def _test_scores(study: Study, name: str) -> tuple[float, float]:
    """Test-window sales CRPS (scaled by the training mean) and 90% coverage of one fit."""
    panel = study.panel
    y_test = panel.values(schema.COL_SALES)[panel.t_train :].T  # (series, horizon)
    scale = np.maximum(panel.scale(), 1.0)
    forecast = study.fits[name].forecast_sales
    samples = np.swapaxes(np.swapaxes(forecast, 0, 2), 1, 2)  # (series, draws, horizon)
    crps = metrics.crps(samples, y_test).mean(axis=1) / scale
    return float(crps.mean()), float(metrics.coverage(samples, y_test).mean())


def fit_comparison(
    study: Study, fits: tuple[str, ...] = ("kalman", "latent", "kalman_naive")
) -> pl.DataFrame:
    """Fits of the panel: cost, evidence bound, recovered dynamics and test-window accuracy."""
    panel = study.panel
    y_test = panel.values(schema.COL_SALES)[panel.t_train :].T  # (series, horizon)
    scale = np.maximum(panel.scale(), 1.0)
    recovery = study.recovery
    rows = []
    for name in fits:
        if name not in study.fits:
            continue
        fit = study.fits[name]
        crps, coverage = _test_scores(study, name)
        row: dict[str, object] = {
            "fit": FIT_LABELS[name],
            "SVI steps": len(fit.losses),
            "ms / step": fit.ms_per_step,
            "minutes": fit.seconds / 60.0,
            "latent variables": fit.latent_dimensions,
            "final -ELBO": round(float(fit.losses[-500:].mean())),
            "test sales CRPS / scale": crps,
            "test 90% coverage": coverage,
        }
        if recovery is not None:
            sub = {
                r["parameter"]: r
                for r in recovery.filter(pl.col("fit") == name).iter_rows(named=True)
            }
            for parameter in ("drift_scale", "tau_trend"):
                hit = sub.get(parameter)
                row[f"{parameter} / truth"] = (
                    hit["posterior_mean"] / hit["truth_mean"] if hit else None
                )
            hit = sub.get("init_level")
            row["initial level: rank corr."] = hit["rank_correlation"] if hit else None
            row["initial level: 90% coverage"] = hit["coverage_90"] if hit else None
        rows.append(row)
    naive = baselines.seasonal_naive_samples(
        panel.values(schema.COL_SALES)[: panel.t_train].T,
        panel.horizon,
        n_samples=500,
        rng=np.random.default_rng(0),
    )
    rows.append(
        {
            "fit": "seasonal naive (no model)",
            "test sales CRPS / scale": float(
                (metrics.crps(naive, y_test).mean(axis=1) / scale).mean()
            ),
            "test 90% coverage": float(metrics.coverage(naive, y_test).mean()),
        }
    )
    return pl.DataFrame(rows)


def daily_update(analysis: Analysis, days: int = 7) -> pl.DataFrame:
    """Day-by-day updates against filtering the whole window at once."""
    check = analysis.daily_update_check(days)
    rows = {
        "days updated one at a time": f"{check['days updated']:.0f}",
        "largest state-mean difference from re-filtering": f"{check['max |mean difference|']:.1e}",
        "largest covariance difference from re-filtering": f"{check['max |cov difference|']:.1e}",
        "one daily update (all series, all draws)": (
            f"{1000 * check['seconds per daily update (all series, all draws)']:.0f} ms"
        ),
        "series x posterior draws": f"{check['series']:.0f} x {check['draws']:.0f}",
    }
    return pl.DataFrame({"quantity": list(rows), "value": list(rows.values())})


def forecast_by_horizon(analysis: Analysis) -> pl.DataFrame:
    """Demand CRPS (scaled) of daily-updated vs two-week forecasts, per test day."""
    accuracy = analysis.forecast_accuracy_by_horizon
    return pl.DataFrame(
        {"test day": np.arange(1, analysis.horizon + 1), **{k: v for k, v in accuracy.items()}}
    )


def ordering(analysis: Analysis) -> pl.DataFrame:
    """Each ordering policy at the newsvendor service level, against the true demand."""
    table = decisions.ordering_table(
        analysis.ordering_policies, analysis.test_demand, underage=UNDERAGE, overage=OVERAGE
    )
    units = ("lost units", "wasted units", "cost")
    return table.with_columns(pl.col(c).round(0).cast(pl.Int64) for c in units)


LOST_SALES_LABELS: dict[str, str] = {
    "kalman": "model: expected demand minus sales",
    "kalman_example_prior": "model, example's availability prior",
    "heuristic": "heuristic: in-stock mean x share out of stock",
}


def lost_sales(analysis: Analysis) -> pl.DataFrame:
    """Lost units over the training window: totals and per-series agreement with the truth."""
    estimates = analysis.lost_sales
    truth = estimates["truth"]
    rows = []
    for name in (*analysis.prior_fits, "heuristic"):
        value = estimates[name]
        interval = None
        if value.ndim == 2:  # posterior draws
            lo, hi = np.quantile(value.sum(axis=1), [0.05, 0.95])
            interval = f"{lo:,.0f} - {hi:,.0f}"
            value = value.mean(axis=0)
        rows.append(
            {
                "estimate": LOST_SALES_LABELS[name],
                "total lost units": round(float(value.sum())),
                "90% interval (parameter uncertainty)": interval,
                "true total": round(float(truth.sum())),
                "per-series correlation with truth": float(np.corrcoef(value, truth)[0, 1]),
                "per-series mean absolute error": float(np.abs(value - truth).mean()),
            }
        )
    return pl.DataFrame(rows)


def availability_prior(analysis: Analysis) -> pl.DataFrame:
    """The two availability-curve priors: curvature, fitted curve, evidence and consequences."""
    study = analysis.study
    curves = analysis.availability_curves
    grid = curves["grid"]
    truth = analysis.lost_sales["truth"].sum()
    rows = []
    for fit in analysis.prior_fits:
        centre, prior_scale, _ = CURVATURE_PRIOR[fit]
        curvature = study.fits[fit].params["b_avail"].mean(axis=0)
        curve = np.median(curves[fit], axis=0)
        crps, _ = _test_scores(study, fit)
        rows.append(
            {
                "fit": FIT_LABELS[fit],
                "curvature prior (median, 90%)": (
                    f"{np.exp(centre):.2f} ({np.exp(centre - 1.645 * prior_scale):.2f}"
                    f" - {np.exp(centre + 1.645 * prior_scale):.2f})"
                ),
                "fitted curvature (median series)": float(np.median(curvature)),
                "f(0.5)": float(np.interp(0.5, grid, curve)),
                "f(0.75)": float(np.interp(0.75, grid, curve)),
                "final -ELBO": round(float(study.fits[fit].losses[-500:].mean())),
                "test sales CRPS / scale": crps,
                "lost units (training) / truth": float(analysis.lost_sales[fit].mean(axis=0).sum())
                / float(truth),
            }
        )
    return pl.DataFrame(rows)


def availability_value(analysis: Analysis, top: int = 10) -> pl.DataFrame:
    """Series that would gain most from being in stock over the next two weeks."""
    value = analysis.availability_value
    draws, truth = value["model"], value["truth"]
    mean = draws.mean(axis=0)
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
    order = np.argsort(-mean)[:top]
    ids = analysis.panel.series_ids
    return pl.DataFrame(
        {
            "series": [ids[i] for i in order],
            "expected extra units": mean[order],
            "90% interval": [f"{lo[i]:.1f} - {hi[i]:.1f}" for i in order],
            "realized lost units (truth)": truth[order],
        }
    )


def availability_value_agreement(analysis: Analysis) -> pl.DataFrame:
    """How well the expected gain ranks the series by their realized lost units."""
    value = analysis.availability_value
    mean, truth = value["model"].mean(axis=0), value["truth"]
    top = np.argsort(-mean)[: len(mean) // 10]
    return pl.DataFrame(
        {
            "quantity": [
                "rank correlation, expected gain vs realized lost units",
                "share of realized lost units in the top 10% of series by expected gain",
                "expected total gain (units)",
                "realized total lost units",
            ],
            "value": [
                f"{spearmanr(mean, truth)[0]:.2f}",
                f"{truth[top].sum() / truth.sum():.0%}",
                f"{mean.sum():,.0f}",
                f"{truth.sum():,.0f}",
            ],
        }
    )


def alerts(analysis: Analysis) -> pl.DataFrame:
    """Alert rates of each rule on injected, normal and genuine-stockout test days."""
    frames = [
        decisions.alert_summary(
            alarm, analysis.phantom, analysis.availability, days=slice(analysis.t_train, None)
        ).with_columns(pl.lit(rule).alias("rule"))
        for rule, alarm in analysis.alert_rules.items()
    ]
    wide = pl.concat(frames).pivot(on="rule", index=["days", "n"], values="alert rate")
    return wide


# --- figures ---


@styled
def elbo_traces(study: Study) -> Figure:
    """Negative ELBO of the filtered and the sampled fit (both bound -log p(sales))."""
    fig = new_figure(8, 3.6)
    ax = fig.subplots()
    traces = {name: study.fits[name].losses for name in ("kalman", "latent") if name in study.fits}
    floor = min(float(t.min()) for t in traces.values())
    for name, trace in traces.items():
        ax.plot(trace, color=FIT_COLORS[name], lw=0.7, label=FIT_LABELS[name])
    ax.set(
        ylim=(floor - 0.02 * abs(floor), floor + 0.3 * abs(floor)),
        xlabel="SVI step",
        ylabel="negative ELBO",
        title="Same model, same data: the bound with the path filtered vs sampled",
    )
    ax.legend()
    return fig


@styled
def dynamics(study: Study) -> Figure:
    """The fitted random-walk scales relative to the generator's, per fit (log scale)."""
    fig = new_figure(8, 3.6)
    ax = fig.subplots()
    if study.recovery is None:
        return fig
    parameters = ("drift_scale", "tau_trend", "phi_trend")
    x = np.arange(len(parameters))
    for i, name in enumerate(("kalman", "latent")):
        rows = {
            r["parameter"]: r
            for r in study.recovery.filter(pl.col("fit") == name).iter_rows(named=True)
        }
        ax.bar(
            x + (i - 0.5) * 0.38,
            [rows[p]["posterior_mean"] / rows[p]["truth_mean"] for p in parameters],
            width=0.36,
            color=FIT_COLORS[name],
            label=FIT_LABELS[name],
        )
    ax.axhline(1.0, color=INK_SECONDARY, lw=0.8, ls=":")
    ax.set_xticks(x, ["level drift scale", "slope innovation scale", "slope damping"])
    ax.set(
        yscale="log",
        ylabel="posterior mean / generator mean",
        title="How much the level is allowed to move",
    )
    ax.legend()
    return fig


@styled
def availability_curve(analysis: Analysis) -> Figure:
    """Fitted availability factor per prior (median series, 10-90% across series) vs the truth."""
    curves = analysis.availability_curves
    grid = curves["grid"]
    empirical = analysis.empirical_availability_curve
    fig = new_figure(8, 5)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color=INK_SECONDARY, lw=0.8, ls=":", label="f(a) = a")
    for fit in analysis.prior_fits:
        lo, mid, hi = np.quantile(curves[fit], [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(grid, lo, hi, color=FIT_COLORS[fit], alpha=0.18, lw=0)
        ax.plot(grid, mid, color=FIT_COLORS[fit], lw=2, label=f"fitted: {FIT_LABELS[fit]}")
    ax.plot(
        empirical["availability"],
        empirical["ratio"],
        "o",
        color=INK,
        markersize=6,
        label="sales / true demand per availability bin (hidden truth)",
    )
    ax.set(
        xlabel="sales-weighted availability a",
        ylabel="share of demand sold f(a)",
        xlim=(0, 1.01),
        ylim=(0, 1.05),
        title="How much demand a partly empty shelf lets through",
    )
    ax.legend(loc="lower right")
    return fig


@styled
def level_paths(analysis: Analysis, *, n: int = 4) -> Figure:
    """Expected demand over the training window: filtered vs sampled random walk vs the truth."""
    t = analysis.t_train
    days = np.arange(t)
    paths = analysis.demand_paths
    truth = analysis.true_demand[:t]
    sales = analysis.sales[:t]
    # Well-selling series with several stockouts, where the true demand moved most.
    stockout_days = (analysis.availability[:t] < decisions.STOCKOUT).sum(axis=0)
    eligible = (analysis.scale >= np.median(analysis.scale)) & (stockout_days >= 6)
    movement = np.abs(truth[-14:].mean(axis=0) - truth[:14].mean(axis=0)) / analysis.scale
    picks = np.argsort(-np.where(eligible, movement, -np.inf))[:n]
    fig = new_figure(14, 2.8 * ((n + 1) // 2))
    axes = fig.subplots((n + 1) // 2, 2, sharex=True).ravel()
    for ax, s in zip(axes, picks, strict=False):
        shade_stockouts(ax, days, analysis.availability[:t, s])
        ax.plot(days, sales[:, s], color=INK_MUTED, lw=0.9, label="sales")
        ax.plot(days, truth[:, s], color=INK, lw=1.4, ls=":", label="true demand (hidden)")
        for name in ("latent", "kalman"):
            if name not in paths:
                continue
            lo, mid, hi = np.quantile(paths[name][:, s], QUANTILES, axis=0)
            ax.fill_between(days, lo, hi, color=FIT_COLORS[name], alpha=0.18, lw=0)
            ax.plot(
                days,
                mid,
                color=FIT_COLORS[name],
                lw=1.8,
                label=f"expected demand: {FIT_LABELS[name]}",
            )
        ax.set(title=analysis.panel.series_ids[s], ylabel="units")
    for ax in axes[-2:]:
        ax.set_xlabel("training day (shaded: stockout, darker = less available)")
    legend_below(fig, axes[0], 2)
    fig.suptitle("Expected demand on past days (90% bands): smoothed state vs sampled path")
    return fig


@styled
def forecast_horizon(analysis: Analysis) -> Figure:
    """Demand CRPS per test day: forecasts updated daily vs one forecast from the origin."""
    accuracy = analysis.forecast_accuracy_by_horizon
    colors = {"updated daily": "#2a78d6", "two-week forecast from the origin": "#7fb0ea"}
    fig = new_figure(8, 3.6)
    ax = fig.subplots()
    days = np.arange(1, analysis.horizon + 1)
    for name, values in accuracy.items():
        ax.plot(days, values, marker="o", color=colors.get(name, INK_MUTED), label=name)
    ax.set(
        xlabel="test day",
        ylabel="demand CRPS / training mean",
        title="Filtering each new day keeps the forecast fresh",
    )
    ax.legend()
    return fig


@styled
def ordering_tradeoff(analysis: Analysis) -> Figure:
    """Lost vs wasted units as the service level varies, per ordering policy."""
    ratios = np.linspace(0.5, 0.95, 10)
    curves = decisions.ordering_curves(analysis.ordering_policies, analysis.test_demand, ratios)
    target = decisions.critical_ratio(UNDERAGE, OVERAGE)
    fig = new_figure(8, 5)
    ax = fig.subplots()
    for name in analysis.ordering_policies:
        sub = curves.filter(pl.col("policy") == name).sort("service_level")
        color = POLICY_COLORS.get(name, INK_MUTED)
        ax.plot(
            sub["waste_units"], sub["lost_units"], marker="o", markersize=4, color=color, label=name
        )
        point = decisions.order_outcome(
            decisions.order_quantities(analysis.ordering_policies[name], target),
            analysis.test_demand,
        )
        ax.plot(
            point.waste.sum(),
            point.lost.sum(),
            "o",
            markersize=10,
            color=color,
            markeredgecolor="white",
        )
    ax.set(
        xlabel="wasted units (ordered, not demanded)",
        ylabel="lost units (demanded, not ordered)",
        title=f"Two weeks of orders for every series (large dots: service level {target:.2f})",
    )
    ax.legend()
    return fig


@styled
def lost_sales_scatter(analysis: Analysis) -> Figure:
    """Estimated vs true lost units per series over the training window."""
    estimates = analysis.lost_sales
    truth = estimates["truth"]
    names = (*analysis.prior_fits, "heuristic")
    colors = {**FIT_COLORS, "heuristic": "#eda100"}
    pairs = [
        (
            LOST_SALES_LABELS[name],
            estimates[name].mean(axis=0) if estimates[name].ndim == 2 else estimates[name],
            colors[name],
        )
        for name in names
    ]
    fig = new_figure(5 * len(pairs), 4.6)
    axes = fig.subplots(1, len(pairs), sharex=True, sharey=True)
    top = max(float(truth.max()), max(float(v.max()) for _, v, _ in pairs))
    for ax, (title, value, color) in zip(axes, pairs, strict=True):
        ax.plot([0, top], [0, top], color=INK_SECONDARY, lw=0.8, ls=":")
        ax.scatter(truth, value, s=12, color=color, alpha=0.7, edgecolor="none")
        ax.set(title=title, xlabel="true lost units (hidden demand minus sales)")
    axes[0].set_ylabel("estimated lost units")
    return fig


@styled
def availability_value_scatter(analysis: Analysis) -> Figure:
    """Expected extra units if always in stock (next two weeks) vs the lost units that happened."""
    value = analysis.availability_value
    mean = value["model"].mean(axis=0)
    lo, hi = np.quantile(value["model"], [0.05, 0.95], axis=0)
    truth = value["truth"]
    fig = new_figure(8, 5)
    ax = fig.subplots()
    top = max(float(hi.max()), float(truth.max()))
    ax.plot([0, top], [0, top], color=INK_SECONDARY, lw=0.8, ls=":")
    ax.vlines(truth, lo, hi, color="#2a78d6", alpha=0.25, lw=1)
    ax.scatter(truth, mean, s=14, color="#2a78d6", edgecolor="none")
    ax.set(
        xlabel="realized lost units over the test window (truth)",
        ylabel="expected extra units if always in stock (model)",
        title="Which products would gain most from better availability",
    )
    return fig


@styled
def phantom_examples(analysis: Analysis, *, n: int = 4) -> Figure:
    """Series with an injected phantom-inventory event: sales, forecast band and alerts."""
    t0 = analysis.t_train - 14
    days = np.arange(t0, analysis.sales.shape[0])
    injected = np.flatnonzero(analysis.phantom.mask.any(axis=0))[:n]
    monitor = analysis.monitor
    alarm, predictive_lo, predictive_hi = monitor["alert"], monitor["lo"], monitor["hi"]
    fig = new_figure(14, 2.8 * ((n + 1) // 2))
    axes = fig.subplots((n + 1) // 2, 2, sharex=True).ravel()
    for ax, s in zip(axes, injected, strict=False):
        shade_stockouts(ax, days, analysis.availability[t0:, s])
        ax.fill_between(
            days,
            predictive_lo[t0:, s],
            predictive_hi[t0:, s],
            color="#2a78d6",
            alpha=0.18,
            lw=0,
            label="forecast from the day before (90%)",
        )
        ax.plot(days, analysis.phantom.sales[t0:, s], color=INK, lw=1.2, label="recorded sales")
        hit = analysis.phantom.mask[t0:, s]
        ax.plot(
            days[hit],
            analysis.phantom.sales[t0:, s][hit],
            "s",
            color=STOCKOUT,
            markersize=7,
            label="phantom inventory (injected)",
        )
        flagged = alarm[t0:, s]
        ax.plot(
            days[flagged],
            analysis.phantom.sales[t0:, s][flagged],
            "o",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=INK,
            label="alert",
        )
        ax.axvline(analysis.t_train - 0.5, color=INK_MUTED, lw=0.8)
        ax.set(title=analysis.panel.series_ids[s], ylabel="units")
    for ax in axes[-2:]:
        ax.set_xlabel("day (test window right of the line)")
    legend_below(fig, axes[0], 4)
    return fig
