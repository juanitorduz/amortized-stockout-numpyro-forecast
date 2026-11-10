"""v2 step 2: the hierarchical predictive prior from the panel's hyperposterior.

Loads the global and store-level hyperposterior draws saved by step 1 and
wraps them as `HierarchicalPrior` (also for the sampled-path comparison fit,
when present); compares the predictive marginals of a
new series with the example's base priors and, where the synthetic truth is
available, with the generator's population values.
"""

from __future__ import annotations

import logging

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from amortized_stockout.data import schema
from amortized_stockout.io import load_npz
from amortized_stockout.model.hier_prior import NEW_STORE, HierarchicalPrior
from amortized_stockout.model.priors import BasePrior
from amortized_stockout.model.series import (
    SeriesParams,
    SeriesState,
    params_to_unconstrained,
    unconstrained_names,
)
from common import parse, setup, write_json

log = logging.getLogger(__name__)


def main() -> None:
    """Run v2 step 2."""
    cfg, paths = setup(parse("Build the hierarchical predictive prior (v2)."))
    hyper = load_npz(paths.hyperposterior)
    posterior = load_npz(paths.panel_posterior)
    store_ids = [int(s) for s in hyper.pop("store_ids")]
    prior = HierarchicalPrior.from_hyperposterior(
        hyper,
        store_ids=store_ids,
        scale=posterior["scale"],
        covariate_index=cfg.covariate_index,
        level_offset_index=cfg.level_offset_index,
    )
    prior.save(paths.hier_prior)
    log.info("prior: %d hyperposterior draws, %d stores", prior.n_draws, prior.n_stores)
    if paths.hyperposterior_latent.exists():
        # The same prior built from the sampled-path panel fit (the ablation of
        # the Kalman filter downstream).
        hyper_latent = load_npz(paths.hyperposterior_latent)
        hyper_latent.pop("store_ids")
        HierarchicalPrior.from_hyperposterior(
            hyper_latent,
            store_ids=store_ids,
            scale=posterior["scale"],
            covariate_index=cfg.covariate_index,
            level_offset_index=cfg.level_offset_index,
        ).save(paths.hier_prior_latent)

    key = jax.random.PRNGKey(cfg.seed)
    k_base, k_new, k_known = jax.random.split(key, 3)
    n = 20_000
    base_params, base_state = BasePrior(n_cov=cfg.n_cov).sample(k_base, n)
    new_params, new_state = prior.sample(k_new, n, np.full(n, NEW_STORE))
    known_params, known_state = prior.sample(
        k_known, n, np.asarray(jax.random.randint(k_known, (n,), 0, prior.n_stores))
    )
    names = [*unconstrained_names(cfg.n_cov, cfg.feature_names), "init_level"]

    def stack(params: SeriesParams, state: SeriesState) -> np.ndarray:
        return np.concatenate(
            [np.asarray(params_to_unconstrained(params)), np.asarray(state.level)[:, None]], axis=1
        )

    arrays = {
        "base": stack(base_params, base_state),
        "hierarchical_new_store": stack(new_params, new_state),
        "hierarchical_known_store": stack(known_params, known_state),
    }
    quantiles = [0.05, 0.5, 0.95]
    summary = {
        name: {k: [float(q) for q in np.quantile(v[:, i], quantiles)] for k, v in arrays.items()}
        for i, name in enumerate(names)
    }
    truth_population: dict[str, float] = {}
    if paths.truth_frame.exists():
        truth = pl.read_parquet(paths.truth_frame)
        truth_population = {
            "phi_trend_median": float(np.median(truth["phi_trend"].to_numpy())),
            "log_scale_mean": float(np.log(truth["scale"].to_numpy()).mean()),
            **{
                f"b_{name}_mean": float(truth[f"b_{name}"].to_numpy().mean())
                for name in schema.PANEL_FEATURE_NAMES
            },
        }
    write_json(
        paths.root / "prior_comparison.json",
        {"quantiles": quantiles, "marginals": summary, "generator_population": truth_population},
    )
    show = ["log_scale", "logit_floor", "log_b_avail", "log_sigma", "logit_phi_trend", "init_level"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, name in zip(axes.ravel(), show, strict=True):
        i = names.index(name)
        lo, hi = np.quantile(np.concatenate([v[:, i] for v in arrays.values()]), [0.005, 0.995])
        bins = np.linspace(lo, hi, 60)
        for j, (label, v) in enumerate(arrays.items()):
            ax.hist(v[:, i], bins=bins, density=True, alpha=0.45, color=f"C{j}", label=label)
        ax.set(title=name)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Base prior vs hierarchical predictive (unconstrained marginals)")
    fig.savefig(paths.figures / "prior_comparison.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
