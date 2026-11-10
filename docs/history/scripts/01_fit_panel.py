"""Step 1: fit the hierarchical panel model on the training series with SVI.

Fits `make_panel_model` with the one-cycle optimizer, draws the posterior,
forecasts the test window, scores it against the seasonal naive (the warm
reference), and saves the per-series posterior sites the population prior is
built from.
"""

from __future__ import annotations

import logging
import time

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amortized_stockout.data import schema
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation import metrics
from amortized_stockout.io import save_npz
from amortized_stockout.model.panel_fit import (
    draw_panel_posterior,
    fit_panel,
    panel_forecast,
    seasonal_naive,
    series_posterior,
    terminal_states,
)
from amortized_stockout.model.panel_model import make_panel_model
from common import parse, setup, write_json

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 1."""
    cfg, paths = setup(parse("Fit the panel model."))
    panel = load_panel(paths.panel("train"))
    scale = panel.scale()
    sales = panel.values(schema.COL_SALES)
    y_train = jnp.asarray(sales[: panel.t_train] / scale, dtype=jnp.float32)
    covariates = jnp.asarray(panel.inputs(cfg.panel_feature_names), dtype=jnp.float32)
    covariates_train = covariates[:, : panel.t_train, :]
    model = make_panel_model(
        series_to_store=jnp.asarray(panel.store_index, dtype=jnp.int32),
        n_stores=panel.n_stores,
        n_series=panel.n_series,
        n_cov=len(cfg.panel_feature_names),
    )
    key = jax.random.PRNGKey(cfg.seed)
    key_fit, key_draw, key_fc = jax.random.split(key, 3)
    log.info(
        "fitting %d series x %d days, %d SVI steps",
        panel.n_series,
        panel.t_train,
        cfg.svi.num_steps,
    )
    t0 = time.perf_counter()
    fit = fit_panel(key_fit, model, covariates_train, y_train, cfg.svi)
    seconds_fit = time.perf_counter() - t0
    log.info("fit done in %.1fs, final loss %.1f", seconds_fit, fit.losses[-1])
    posterior = draw_panel_posterior(key_draw, fit, cfg.svi)
    forecast_scaled = panel_forecast(
        key_fc, model, posterior, y_train, covariates, batch_size=cfg.svi.batch_size
    )
    # (sample, horizon, series) scaled -> (series, sample, horizon) in sale units.
    forecast = np.transpose(np.asarray(forecast_scaled) * scale[None, None, :], (2, 0, 1))
    forecast = np.maximum(forecast, 0.0)
    y_test = sales[panel.t_train :].T
    rng = np.random.default_rng(cfg.seed)
    naive_point = seasonal_naive(sales[: panel.t_train], panel.horizon).T
    residuals = (sales[7 : panel.t_train] - sales[: panel.t_train - 7]).T
    idx = rng.integers(
        0, residuals.shape[1], size=(panel.n_series, forecast.shape[1], panel.horizon)
    )
    naive = np.maximum(
        naive_point[:, None, :] + np.take_along_axis(residuals[:, None, :], idx, axis=2), 0.0
    )
    scores = {
        "panel_model": metrics.summarize(forecast, y_test),
        "seasonal_naive": metrics.summarize(naive, y_test),
    }
    log.info("test scores: %s", scores)

    level_last, slope_last = terminal_states(posterior)
    save_npz(
        paths.panel_posterior,
        {
            "scale": scale,
            "series_ids": np.asarray(panel.series_ids),
            "level_last": level_last,
            "slope_last": slope_last,
            **series_posterior(posterior),
        },
    )
    save_npz(paths.panel_forecast, {"forecast": forecast.astype(np.float32), "y_test": y_test})
    write_json(
        paths.panel_metrics,
        {
            "n_series": panel.n_series,
            "n_stores": panel.n_stores,
            "t_train": panel.t_train,
            "horizon": panel.horizon,
            "num_steps": cfg.svi.num_steps,
            "seconds_fit": seconds_fit,
            "final_loss": float(fit.losses[-1]),
            "scores": scores,
        },
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fit.losses, color="C0")
    ax.set(yscale="log", xlabel="SVI step", ylabel="loss", title="Panel model ELBO loss")
    fig.savefig(paths.figures / "panel_elbo.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
