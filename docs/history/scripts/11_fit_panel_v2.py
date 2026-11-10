"""v2 step 1: fit the hierarchical panel model, filtered and with a sampled path.

The same model (`make_hierarchical_panel_model`) is fitted twice with
mean-field SVI and the one-cycle optimizer:

- ``kalman`` (kept): dynestyx's Kalman filter integrates the level/slope path
  out (``cfg.svi`` steps, backend ``cfg.kalman_backend``);
- ``latent`` (comparison, when ``cfg.svi_latent`` is set): the path is sampled
  day by day with ``numpyro_forecast.innovations`` / ``markov_series`` as in
  the example (``cfg.svi_latent`` steps).

Both negative ELBOs bound the same ``-log p(sales)``, so their losses are
comparable. Each fit is checked against the synthetic generator's per-series
truth (`evaluation.recovery`) and scored on the test window; the filtered
fit's per-series posterior and hyperposterior feed the hierarchical
predictive prior, the sampled-path fit's hyperposterior feeds the ablation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from numpyro import handlers
from numpyro_forecast.typing import ForecastModel

from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.evaluation import metrics
from amortized_stockout.evaluation.recovery import panel_recovery, panel_truth
from amortized_stockout.io import save_npz
from amortized_stockout.model.kalman import KalmanBackend
from amortized_stockout.model.panel_fit import (
    SVIConfig,
    draw_panel_posterior,
    fit_panel,
    hyperposterior,
    kalman_panel_forecast,
    kalman_terminal_states,
    panel_forecast,
    seasonal_naive,
    series_posterior,
    terminal_states,
)
from amortized_stockout.model.panel_model import PanelPath, make_hierarchical_panel_model
from common import parse, setup, write_json

log = logging.getLogger(__name__)
REPORTED_GLOBALS = (
    "u_drift_scale",
    "u_tau_trend",
    "u_phi_trend",
    "u_b_avail",
    "u_floor",
    "seasonal_scale",
    "tau_init_level",
    "tau_sigma",
)
LABELS = {"kalman": "dynestyx Kalman filter", "latent": "sampled path (innovations)"}
GLOBAL_DYNAMICS = ("drift_scale", "tau_trend", "phi_trend")


@dataclass(frozen=True)
class PathFit:
    """Everything one fitted path produces."""

    losses: np.ndarray
    series_posterior: dict[str, np.ndarray]
    hyper: dict[str, np.ndarray]
    recovery: pl.DataFrame | None
    forecast: np.ndarray
    level_last: np.ndarray
    slope_last: np.ndarray
    metrics: dict[str, object]
    scores: dict[str, float]


def recovery_figure(recovery: pl.DataFrame, path: Path) -> None:
    """Rank correlation and z-score summary per parameter."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    names = recovery["parameter"].to_list()
    x = np.arange(len(names))
    axes[0].bar(x, np.nan_to_num(recovery["rank_correlation"].to_numpy()), color="C0")
    axes[0].axhline(1.0, color="gray", ls=":")
    axes[0].set(title="rank correlation of posterior mean with truth")
    axes[1].bar(x, recovery["z_sd"].to_numpy(), color="C1", label="robust sd of z")
    axes[1].bar(
        x, recovery["z_mean"].to_numpy(), color="C3", alpha=0.6, width=0.4, label="median of z"
    )
    axes[1].axhline(1.0, color="gray", ls=":")
    axes[1].axhline(0.0, color="gray", ls=":")
    axes[1].legend()
    axes[1].set(title="posterior z-scores (median 0, sd 1 = calibrated)")
    for ax in axes:
        ax.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    fig.suptitle("Panel fit vs generator truth (dynestyx Kalman filter)")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def comparison_figure(
    losses: dict[str, np.ndarray], recoveries: dict[str, pl.DataFrame], path: Path
) -> None:
    """Loss traces, per-series recovery and global dynamics of the two fits side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), layout="constrained")
    floor = min(float(trace.min()) for trace in losses.values())
    for i, (name, trace) in enumerate(losses.items()):
        axes[0].plot(trace, color=f"C{i}", lw=0.6, label=LABELS[name])
    axes[0].set(
        ylim=(0.98 * floor, 1.12 * floor),
        xlabel="SVI step",
        ylabel="negative ELBO",
        title="SVI loss (both bound -log p(sales))",
    )
    axes[0].legend()
    if recoveries:
        first = next(iter(recoveries.values()))
        per_series = [p for p in first["parameter"].to_list() if p not in GLOBAL_DYNAMICS]
        x = np.arange(len(per_series))
        width = 0.8 / len(recoveries)
        for i, (name, rec) in enumerate(recoveries.items()):
            rows = rec.filter(pl.col("parameter").is_in(per_series))
            axes[1].bar(
                x + (i - 0.5) * width,
                np.nan_to_num(rows["rank_correlation"].to_numpy()),
                width=width,
                color=f"C{i}",
                label=LABELS[name],
            )
        axes[1].set_xticks(x, per_series, rotation=30, ha="right", fontsize=8)
        axes[1].set(title="per-series parameters: rank corr. of posterior mean with truth")
        axes[1].legend(fontsize=8)
        xg = np.arange(len(GLOBAL_DYNAMICS))
        for i, (name, rec) in enumerate(recoveries.items()):
            rows = {r["parameter"]: r for r in rec.iter_rows(named=True)}
            ratio = [rows[p]["posterior_mean"] / rows[p]["truth_mean"] for p in GLOBAL_DYNAMICS]
            axes[2].bar(
                xg + (i - 0.5) * width, ratio, width=width, color=f"C{i}", label=LABELS[name]
            )
        axes[2].axhline(1.0, color="gray", ls=":")
        axes[2].set(yscale="log", title="shared dynamics: posterior mean / generator mean")
        axes[2].set_xticks(xg, list(GLOBAL_DYNAMICS))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def latent_dimensions(model: ForecastModel, covariates: jax.Array, y: jax.Array) -> int:
    """Number of scalar latent variables the guide has to approximate."""
    trace = handlers.trace(handlers.seed(model, 0)).get_trace(covariates, y)
    return int(
        sum(
            np.prod(site["value"].shape)
            for site in trace.values()
            if site["type"] == "sample" and not site.get("is_observed", False)
        )
    )


def fit_one(
    path: PanelPath,
    svi_cfg: SVIConfig,
    *,
    panel: Panel,
    covariates: jax.Array,
    y_train: jax.Array,
    truth: dict[str, np.ndarray] | None,
    backend: KalmanBackend,
    feature_names: tuple[str, ...],
    key: jax.Array,
) -> PathFit:
    """Fit, draw, forecast and check one path."""
    key_fit, key_draw, key_fc = jax.random.split(key, 3)
    model = make_hierarchical_panel_model(
        series_to_store=jnp.asarray(panel.store_index, dtype=jnp.int32),
        n_stores=panel.n_stores,
        n_series=panel.n_series,
        n_cov=len(feature_names),
        path=path,
        kalman_backend=backend,
    )
    covariates_train = covariates[:, : panel.t_train, :]
    t0 = time.perf_counter()
    fit = fit_panel(key_fit, model, covariates_train, y_train, svi_cfg)
    seconds = time.perf_counter() - t0
    posterior = draw_panel_posterior(key_draw, fit, svi_cfg)
    if path == "kalman":
        forecast_scaled = kalman_panel_forecast(
            key_fc, posterior, covariates[:, panel.t_train :, :], t_train=panel.t_train
        )
        level_last, slope_last = kalman_terminal_states(key_draw, posterior)
    else:
        forecast_scaled = panel_forecast(
            key_fc, model, posterior, y_train, covariates, batch_size=svi_cfg.batch_size
        )
        level_last, slope_last = terminal_states(posterior)
    scale = panel.scale()
    forecast = np.maximum(
        np.transpose(np.asarray(forecast_scaled) * scale[None, None, :], (2, 0, 1)), 0.0
    )
    y_test = panel.values(schema.COL_SALES)[panel.t_train :].T
    scores = metrics.summarize(forecast, y_test)
    series_post = series_posterior(posterior)
    hyper = hyperposterior(posterior)
    recovery = (
        panel_recovery(series_post, truth, feature_names, dow0=panel.dow0)
        if truth is not None
        else None
    )
    final = float(fit.losses[-500:].mean())
    n_latent = latent_dimensions(model, covariates_train, y_train)
    row: dict[str, object] = {
        "path": path,
        "num_steps": svi_cfg.num_steps,
        "seconds_fit": seconds,
        "ms_per_step": 1000.0 * seconds / svi_cfg.num_steps,
        "final_loss": final,
        "min_loss": float(fit.losses.min()),
        "latent_dimensions": n_latent,
        "guide_parameters": int(sum(np.size(v) for v in fit.params.values())),
        "scores": scores,
        "globals": {
            name: [float(np.mean(hyper[name])), float(np.std(hyper[name]))]
            for name in REPORTED_GLOBALS
        },
        "init_level_series_sd": float(series_post["init_level"].mean(0).std()),
    }
    if recovery is not None:
        row["recovery"] = {
            r["parameter"]: {k: r[k] for k in ("rank_correlation", "z_mean", "z_sd", "coverage_90")}
            for r in recovery.iter_rows(named=True)
        }
        row["seasonal_profile_correlation"] = float(recovery["seasonal_profile_correlation"][0])
    log.info(
        "path=%s: %d steps in %.0fs (%.1f ms/step), final loss %.1f, %d latent dims, CRPS %.3f",
        path,
        svi_cfg.num_steps,
        seconds,
        1000.0 * seconds / svi_cfg.num_steps,
        final,
        n_latent,
        scores["crps"],
    )
    return PathFit(
        losses=np.asarray(fit.losses),
        series_posterior=series_post,
        hyper=hyper,
        recovery=recovery,
        forecast=forecast,
        level_last=level_last,
        slope_last=slope_last,
        metrics=row,
        scores=scores,
    )


def main() -> None:
    """Run v2 step 1."""
    cfg, paths = setup(parse("Fit the hierarchical panel model (v2)."))
    panel = load_panel(paths.panel("train"))
    scale = panel.scale()
    sales = panel.values(schema.COL_SALES)
    y_train = jnp.asarray(sales[: panel.t_train] / scale, dtype=jnp.float32)
    covariates = jnp.asarray(panel.inputs(cfg.panel_feature_names), dtype=jnp.float32)
    truth = (
        panel_truth(pl.read_parquet(paths.truth_frame), panel)
        if paths.truth_frame.exists()
        else None
    )
    backend: KalmanBackend = "cuthbert" if cfg.kalman_backend == "cuthbert" else "cd_dynamax"
    runs: list[tuple[PanelPath, SVIConfig]] = [("kalman", cfg.svi)]
    if cfg.svi_latent is not None:
        runs.append(("latent", cfg.svi_latent))
    fits: dict[str, PathFit] = {
        path: fit_one(
            path,
            svi_cfg,
            panel=panel,
            covariates=covariates,
            y_train=y_train,
            truth=truth,
            backend=backend,
            feature_names=cfg.panel_feature_names,
            key=jax.random.PRNGKey(cfg.seed),
        )
        for path, svi_cfg in runs
    }

    kept = fits["kalman"]
    y_test = sales[panel.t_train :].T
    rng = np.random.default_rng(cfg.seed)
    naive_point = seasonal_naive(sales[: panel.t_train], panel.horizon).T
    residuals = (sales[7 : panel.t_train] - sales[: panel.t_train - 7]).T
    idx = rng.integers(0, residuals.shape[1], size=(panel.n_series, 500, panel.horizon))
    naive = np.maximum(
        naive_point[:, None, :] + np.take_along_axis(residuals[:, None, :], idx, axis=2), 0.0
    )
    naive_scores = metrics.summarize(naive, y_test)

    save_npz(
        paths.panel_posterior,
        {
            "scale": scale,
            "series_ids": np.asarray(panel.series_ids),
            "level_last": kept.level_last,
            "slope_last": kept.slope_last,
            **kept.series_posterior,
        },
    )
    store_ids = np.asarray(panel.store_ids, dtype=np.int64)
    save_npz(paths.hyperposterior, {"store_ids": store_ids, **kept.hyper})
    save_npz(
        paths.panel_forecast,
        {"forecast": kept.forecast.astype(np.float32), "y_test": y_test},
    )
    write_json(
        paths.panel_metrics,
        {
            "n_series": panel.n_series,
            "n_stores": panel.n_stores,
            "t_train": panel.t_train,
            "horizon": panel.horizon,
            "num_steps": cfg.svi.num_steps,
            "kalman_backend": backend,
            "seconds_fit": kept.metrics["seconds_fit"],
            "final_loss": kept.metrics["final_loss"],
            "scores": {"panel_model": kept.scores, "seasonal_naive": naive_scores},
        },
    )
    if kept.recovery is not None:
        kept.recovery.write_parquet(paths.panel_recovery)
        recovery_figure(kept.recovery, paths.figures / "panel_recovery.png")
        log.info(
            "\n%s",
            kept.recovery.select(
                "parameter", "n", "slope", "rank_correlation", "z_mean", "z_sd", "coverage_90"
            ),
        )
    save_npz(paths.panel_losses, {path: fit.losses for path, fit in fits.items()})
    comparison: dict[str, object] = {path: fit.metrics for path, fit in fits.items()}
    comparison["seasonal_naive_scores"] = naive_scores
    if "latent" in fits:
        latent = fits["latent"]
        save_npz(paths.hyperposterior_latent, {"store_ids": store_ids, **latent.hyper})
        if latent.recovery is not None:
            latent.recovery.write_parquet(paths.panel_recovery_latent)
        comparison_figure(
            {name: fit.losses for name, fit in fits.items()},
            {name: fit.recovery for name, fit in fits.items() if fit.recovery is not None},
            paths.figures / "path_comparison.png",
        )
    write_json(paths.path_comparison, comparison)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(kept.losses, lw=0.6)
    ax.set(yscale="log", xlabel="SVI step", ylabel="loss", title="Panel ELBO loss (Kalman filter)")
    fig.savefig(paths.figures / "panel_elbo.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
