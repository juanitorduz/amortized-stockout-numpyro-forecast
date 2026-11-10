"""Step 3: the new-series priors from the panel fit, and a prior predictive check.

- ``hierarchical`` (the system): the panel model's posterior predictive for a
  new series in a new store (`HierarchicalPrior`).
- ``mixture`` (ablation, v1's construction): a Gaussian mixture on the
  pooled per-series posterior draws (`MixturePrior`).

The check simulates each prior over real covariate windows that end on the
forecast origin and compares summary statistics of the simulated sales with
the panel-training series' last ``k_max`` training days.
"""

from __future__ import annotations

import logging

import jax
import numpy as np
import polars as pl

from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.data import schema
from amortized_stockout.data.panel import load_panel
from amortized_stockout.io import load_npz
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.priors import MixturePrior, SeriesPrior, pooled_panel_draws
from amortized_stockout.model.series import (
    params_to_unconstrained,
    simulate_series_batch,
    unconstrained_names,
)
from common import parse, setup, write_json

log = logging.getLogger(__name__)

MIXTURE_DRAWS_PER_SERIES: int = 100
"""Posterior draws per panel series pooled into the mixture fit."""

N_CHECK: int = 4_000
"""Simulated series per prior in the predictive check."""

QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)


def sales_statistics(y: np.ndarray) -> dict[str, list[float]]:
    """Quantiles over series of per-series summaries of a ``(n, days)`` sales block."""
    mean = y.mean(axis=1)
    stats = {
        "mean_daily_sales": mean,
        "share_zero_days": (y < 0.05).mean(axis=1),
        "coefficient_of_variation": y.std(axis=1) / np.maximum(mean, 1e-3),
    }
    return {name: [float(q) for q in np.quantile(v, QUANTILES)] for name, v in stats.items()}


def main() -> None:
    """Run step 3."""
    cfg, paths = setup(parse("Build the new-series priors."))
    train = load_panel(paths.panel("train"))
    posterior = load_npz(paths.panel_posterior)
    hierarchical = HierarchicalPrior.from_hyperposterior(
        load_npz(paths.hyperposterior),
        scale=posterior["scale"],
        covariate_index=cfg.covariate_index,
        level_offset_index=cfg.level_offset_index,
    )
    hierarchical.save(paths.prior("hierarchical"))

    n_draws = posterior["floor"].shape[0]
    thin = np.linspace(0, n_draws - 1, min(n_draws, MIXTURE_DRAWS_PER_SERIES)).astype(int)
    series_names = [name for name in posterior if name not in ("scale", "series_ids")]
    pooled_params, pooled_state = pooled_panel_draws(
        {name: posterior[name][thin] for name in series_names},
        posterior["scale"],
        covariate_index=cfg.covariate_index,
        level_offset_index=cfg.level_offset_index,
        dow0=train.dow0,
    )
    mixture = MixturePrior.fit(
        pooled_params, pooled_state, n_components=cfg.mixture_components, seed=cfg.seed
    )
    mixture.save(paths.prior("mixture"))
    log.info(
        "priors: hierarchical (%d hyperposterior draws), mixture (%d components)",
        hierarchical.n_draws,
        cfg.mixture_components,
    )

    sampler = CovariateWindowSampler.from_panel(train, cfg.feature_names, cfg.k_max)
    priors: dict[str, SeriesPrior] = {"hierarchical": hierarchical, "mixture": mixture}
    names = [*unconstrained_names(cfg.n_cov, cfg.feature_names), "init_level"]
    key = jax.random.PRNGKey(cfg.seed + 3)
    check: dict[str, object] = {
        "quantiles": list(QUANTILES),
        "panel_last_window": sales_statistics(
            train.values(schema.COL_SALES)[cfg.t_train - cfg.k_max : cfg.t_train].T
        ),
    }
    marginals: dict[str, dict[str, list[float]]] = {}
    for i, (label, prior) in enumerate(priors.items()):
        k_prior, k_cov, k_sim = jax.random.split(jax.random.fold_in(key, i), 3)
        params, state0 = prior.sample(k_prior, N_CHECK)
        windows = sampler.sample(k_cov, N_CHECK)
        path = simulate_series_batch(
            jax.random.split(k_sim, N_CHECK),
            params,
            state0,
            windows.windows,
            windows.dow0,
            burn_in=cfg.simulation.burn_in,
        )
        check[label] = sales_statistics(np.asarray(path.y_raw))
        theta = np.concatenate(
            [np.asarray(params_to_unconstrained(params)), np.asarray(state0.level)[:, None]], 1
        )
        marginals[label] = {
            name: [float(q) for q in np.quantile(theta[:, j], QUANTILES)]
            for j, name in enumerate(names)
        }
    check["marginals"] = marginals
    if paths.truth_frame.exists():
        truth = pl.read_parquet(paths.truth_frame)
        check["generator_population"] = {
            "log_scale_median": float(np.median(np.log(truth["scale"].to_numpy()))),
            "phi_trend_median": float(np.median(truth["phi_trend"].to_numpy())),
            **{
                f"b_{name}_mean": float(truth[f"b_{name}"].to_numpy().mean())
                for name in cfg.feature_names
            },
        }
    write_json(paths.prior_check, check)
    for label in ("panel_last_window", *priors):
        log.info("%s: %s", label, check[label])


if __name__ == "__main__":
    main()
