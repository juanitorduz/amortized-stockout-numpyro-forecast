"""Step 2: turn the panel posterior into a population prior for new series.

Pools the per-series posterior draws of the training panel (static sites,
seasonal profile, the regression coefficients of the single-series features
and the initial level), fits a Gaussian mixture in unconstrained space, and
compares its marginals with the base prior's.
"""

from __future__ import annotations

import logging

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amortized_stockout.data.panel import load_panel
from amortized_stockout.model.priors import BasePrior, PopulationPrior, pooled_panel_draws
from amortized_stockout.model.series import params_to_unconstrained, unconstrained_names
from common import parse, setup, write_json

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 2."""
    cfg, paths = setup(parse("Build the population prior from the panel posterior."))
    with np.load(paths.panel_posterior) as data:
        series_posterior = {name: data[name] for name in data.files}
    scale = series_posterior.pop("scale")
    for name in ("series_ids", "level_last", "slope_last"):
        series_posterior.pop(name)
    params, state0 = pooled_panel_draws(
        series_posterior,
        scale,
        covariate_index=cfg.covariate_index,
        level_offset_index=cfg.level_offset_index,
        dow0=load_panel(paths.panel("train")).dow0,
    )
    log.info(
        "pooled %d draws (%d series x %d samples)",
        params.floor.shape[0],
        len(scale),
        params.floor.shape[0] // len(scale),
    )
    prior = PopulationPrior.fit(
        params, state0, n_components=cfg.population_components, seed=cfg.seed
    )
    prior.save(str(paths.population_prior))

    key = jax.random.PRNGKey(cfg.seed)
    k_base, k_pop = jax.random.split(key)
    base_params, base_state = BasePrior(n_cov=cfg.n_cov).sample(k_base, 20_000)
    pop_params, pop_state = prior.sample(k_pop, 20_000)
    names = [*unconstrained_names(cfg.n_cov, cfg.feature_names), "init_level"]
    base = np.concatenate(
        [np.asarray(params_to_unconstrained(base_params)), np.asarray(base_state.level)[:, None]],
        axis=1,
    )
    pop = np.concatenate(
        [np.asarray(params_to_unconstrained(pop_params)), np.asarray(pop_state.level)[:, None]],
        axis=1,
    )
    quantiles = [0.05, 0.5, 0.95]
    summary = {
        name: {
            "base": [float(q) for q in np.quantile(base[:, i], quantiles)],
            "population": [float(q) for q in np.quantile(pop[:, i], quantiles)],
        }
        for i, name in enumerate(names)
    }
    write_json(
        paths.root / "prior_comparison.json",
        {"quantiles": quantiles, "n_components": prior.n_components, "marginals": summary},
    )
    show = [
        "log_scale",
        "log_b_avail",
        "logit_floor",
        "log_sigma",
        "log_noise_loading",
        "init_level",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, name in zip(axes.ravel(), show, strict=True):
        i = names.index(name)
        lo, hi = np.quantile(np.concatenate([base[:, i], pop[:, i]]), [0.005, 0.995])
        bins = np.linspace(lo, hi, 60)
        ax.hist(base[:, i], bins=bins, density=True, alpha=0.5, color="C0", label="base prior")
        ax.hist(pop[:, i], bins=bins, density=True, alpha=0.5, color="C1", label="population prior")
        ax.set(title=name)
    axes[0, 0].legend()
    fig.suptitle("Base prior vs population prior (unconstrained marginals)")
    fig.savefig(paths.figures / "prior_comparison.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
