"""Step 2: fit the hierarchical panel model, with the path filtered and (for comparison) sampled.

The same model (`make_panel_model`) is fitted twice with mean-field SVI and
the one-cycle optimizer:

- ``kalman`` (the system): dynestyx's Kalman filter integrates the
  level/slope path out (``cfg.svi``);
- ``latent`` (diagnostic, when ``cfg.svi_latent`` is set): the path is
  sampled day by day with ``numpyro_forecast.innovations`` /
  ``markov_series`` as in the example.

Both negative ELBOs bound the same ``-log p(sales)``, so their losses are
comparable. Each fit is checked against the generator's per-series truth and
scored on the panel series' test window. The filtered fit's posterior feeds
the new-series priors (step 3).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from numpyro import handlers
from numpyro_forecast.typing import ForecastModel

from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.evaluation import baselines, metrics
from amortized_stockout.evaluation.recovery import panel_recovery, panel_truth
from amortized_stockout.io import save_npz
from amortized_stockout.model.kalman import KalmanBackend
from amortized_stockout.model.panel_fit import (
    SVIConfig,
    draw_panel_posterior,
    fit_panel,
    forecast_panel,
    hyperposterior,
    series_posterior,
    terminal_states,
)
from amortized_stockout.model.panel_model import PanelPath, make_panel_model
from common import parse, setup, write_json

log = logging.getLogger(__name__)

REPORTED_GLOBALS: tuple[str, ...] = (
    "u_drift_scale",
    "u_phi_trend",
    "u_tau_trend",
    "mu_sigma",
    "tau_sigma",
    "tau_init_level",
    "seasonal_scale",
)


@dataclass(frozen=True)
class PathFit:
    """Everything one fitted path produces."""

    losses: np.ndarray
    series_posterior: dict[str, np.ndarray]
    hyper: dict[str, np.ndarray]
    level_last: np.ndarray
    slope_last: np.ndarray
    recovery: pl.DataFrame | None
    metrics: dict[str, object]


def latent_dimensions(model: ForecastModel, covariates: jax.Array, y: jax.Array) -> int:
    """Number of scalar latent variables the guide approximates."""
    trace = handlers.trace(handlers.seed(model, 0)).get_trace(covariates, y)
    return int(
        sum(
            np.prod(site["value"].shape)
            for site in trace.values()
            if site["type"] == "sample" and not site.get("is_observed", False)
        )
    )


def fit_path(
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
    k_fit, k_draw, k_state, k_fc = jax.random.split(key, 4)
    model = make_panel_model(
        jnp.asarray(panel.store_index, dtype=jnp.int32),
        panel.n_stores,
        panel.n_series,
        len(feature_names),
        path=path,
        kalman_backend=backend,
    )
    covariates_train = covariates[:, : panel.t_train, :]
    t0 = time.perf_counter()
    fit = fit_panel(k_fit, model, covariates_train, y_train, svi_cfg)
    seconds = time.perf_counter() - t0
    posterior = draw_panel_posterior(k_draw, fit, svi_cfg)
    level_last, slope_last = terminal_states(k_state, posterior)
    forecast_scaled = forecast_panel(
        k_fc, model, posterior, y_train, covariates, batch_size=svi_cfg.batch_size
    )
    scale = panel.scale()
    forecast = np.maximum(np.transpose(forecast_scaled * scale[None, None, :], (2, 0, 1)), 0.0)
    y_test = panel.values(schema.COL_SALES)[panel.t_train :].T
    scores = metrics.summarize(forecast, y_test)
    scores["crps_scaled"] = float(
        (metrics.crps(forecast, y_test).mean(axis=1) / np.maximum(scale, 1.0)).mean()
    )
    series_post = series_posterior(posterior)
    hyper = hyperposterior(posterior)
    recovery = (
        panel_recovery(series_post, truth, feature_names, dow0=panel.dow0)
        if truth is not None
        else None
    )
    final = float(fit.losses[-500:].mean())
    row: dict[str, object] = {
        "path": path,
        "num_steps": svi_cfg.num_steps,
        "seconds_fit": seconds,
        "ms_per_step": 1000.0 * seconds / svi_cfg.num_steps,
        "final_loss": final,
        "latent_dimensions": latent_dimensions(model, covariates_train, y_train),
        "scores": scores,
        "globals": {
            name: [float(np.mean(hyper[name])), float(np.std(hyper[name]))]
            for name in REPORTED_GLOBALS
        },
        "level_last_series_sd": float(level_last.mean(0).std()),
    }
    if recovery is not None:
        row["recovery"] = {
            r["parameter"]: {
                k: r[k] for k in ("rank_correlation", "slope", "z_mean", "z_sd", "coverage_90")
            }
            for r in recovery.iter_rows(named=True)
        }
        row["seasonal_profile_correlation"] = float(recovery["seasonal_profile_correlation"][0])
    log.info(
        "path=%s: %d steps in %.0fs (%.1f ms/step), final loss %.1f, scaled CRPS %.3f",
        path,
        svi_cfg.num_steps,
        seconds,
        row["ms_per_step"],
        final,
        scores["crps_scaled"],
    )
    return PathFit(
        losses=np.asarray(fit.losses),
        series_posterior=series_post,
        hyper=hyper,
        level_last=level_last,
        slope_last=slope_last,
        recovery=recovery,
        metrics=row,
    )


def main() -> None:
    """Run step 2."""
    cfg, paths = setup(parse("Fit the hierarchical panel model."))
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
    runs: list[tuple[PanelPath, SVIConfig]] = [("kalman", cfg.svi)]
    if cfg.svi_latent is not None:
        runs.append(("latent", cfg.svi_latent))
    fits = {
        path: fit_path(
            path,
            svi_cfg,
            panel=panel,
            covariates=covariates,
            y_train=y_train,
            truth=truth,
            backend=cfg.kalman_backend,
            feature_names=cfg.panel_feature_names,
            key=jax.random.PRNGKey(cfg.seed),
        )
        for path, svi_cfg in runs
    }
    kept = fits["kalman"]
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
    save_npz(paths.hyperposterior, kept.hyper)
    save_npz(paths.panel_losses, {path: fit.losses for path, fit in fits.items()})
    recoveries = [
        fit.recovery.with_columns(pl.lit(path).alias("path"))
        for path, fit in fits.items()
        if fit.recovery is not None
    ]
    if recoveries:
        pl.concat(recoveries).write_parquet(paths.panel_recovery)
        log.info("\n%s", recoveries[0].select("parameter", "rank_correlation", "z_mean", "z_sd"))

    rng = np.random.default_rng(cfg.seed)
    naive = baselines.seasonal_naive_samples(
        sales[: panel.t_train].T, panel.horizon, n_samples=500, rng=rng
    )
    y_test = sales[panel.t_train :].T
    naive_scores = metrics.summarize(naive, y_test)
    naive_scores["crps_scaled"] = float(
        (metrics.crps(naive, y_test).mean(axis=1) / np.maximum(scale, 1.0)).mean()
    )
    write_json(
        paths.path_comparison,
        {
            "n_series": panel.n_series,
            "n_stores": panel.n_stores,
            "t_train": panel.t_train,
            "horizon": panel.horizon,
            "kalman_backend": cfg.kalman_backend,
            **{path: fit.metrics for path, fit in fits.items()},
            "seasonal_naive_scores": naive_scores,
        },
    )


if __name__ == "__main__":
    main()
