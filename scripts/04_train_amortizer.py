"""Step 4: simulate from a new-series prior and train one amortizer replicate.

``--prior hierarchical`` trains the system's replicates (``--replicate 0, 1,
...``; each with its own simulation key and network initialisation, pooled
into the final ensemble at evaluation); ``--prior mixture`` the ablation.
Contexts of any length ``k_min..k_max`` are simulated with the state run up
to the forecast origin (`amortized_stockout.amortized.dataset`).
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import get_args

import jax

from amortized_stockout.amortized.dataset import (
    inference_variable_names,
    simulate_set,
    summary_channel_names,
)
from amortized_stockout.amortized.estimator import build_estimator, save_estimator, train_estimator
from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.data.panel import load_panel
from amortized_stockout.model.priors import PriorKind, load_prior
from common import parse, setup, write_json

log = logging.getLogger(__name__)

PRIOR_SEED_OFFSET: dict[str, int] = {"hierarchical": 1_000, "mixture": 2_000}


def main() -> None:
    """Run step 4."""
    args = parse(
        "Train one amortizer replicate.",
        extra=[
            ("--prior", {"choices": list(get_args(PriorKind)), "default": "hierarchical"}),
            ("--replicate", {"type": int, "default": 0}),
        ],
    )
    cfg, paths = setup(args)
    kind: PriorKind = args.prior
    replicate: int = args.replicate
    prior = load_prior(kind, paths.prior(kind))
    sampler = CovariateWindowSampler.from_panel(
        load_panel(paths.panel("train")), cfg.feature_names, cfg.k_max
    )
    key = jax.random.PRNGKey(cfg.seed + PRIOR_SEED_OFFSET[kind] + replicate)
    t0 = time.perf_counter()
    train_set = simulate_set(key, prior, sampler, cfg.simulation)
    seconds_simulate = time.perf_counter() - t0
    log.info("simulated %d windows in %.1fs", train_set.n, seconds_simulate)
    est_cfg = replace(cfg.estimator, seed=cfg.estimator.seed + 100 * replicate)
    estimator = build_estimator(est_cfg)
    t0 = time.perf_counter()
    history = train_estimator(estimator, train_set.as_bayesflow(), est_cfg)
    seconds_train = time.perf_counter() - t0
    log.info("trained in %.0fs; final loss %.3f", seconds_train, history["loss"][-1])
    save_estimator(estimator, paths.estimator(kind, replicate))
    write_json(
        paths.estimator_meta(kind, replicate),
        {
            "prior": kind,
            "replicate": replicate,
            "seed": est_cfg.seed,
            "k_min": cfg.simulation.k_min,
            "k_max": cfg.simulation.k_max,
            "burn_in": cfg.simulation.burn_in,
            "inference_variable_names": inference_variable_names(cfg.n_cov, cfg.feature_names),
            "summary_channel_names": summary_channel_names(cfg.feature_names),
            "n_sim": train_set.n,
            "n_parameters": int(estimator.count_params()),
            "seconds_simulate": seconds_simulate,
            "seconds_train": seconds_train,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
