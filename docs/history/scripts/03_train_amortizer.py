"""Step 3: simulate from the single-series model and train the BayesFlow amortizer.

``--kind`` selects the prior and the availability mechanism of the
simulator: ``base`` (the panel model's priors, availability from the
covariate pool), ``population`` (the population prior from step 2, pool
availability) or ``population_endogenous`` (population prior, availability
drawn from the simulated demand). After training, the amortizer is checked
on held-out simulations: recovery, posterior z-score and contraction, and
rank-ECDF calibration.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import jax
import matplotlib

matplotlib.use("Agg")
from amortized_stockout.amortized.dataset import (
    inference_variable_names,
    simulate_set,
    summary_channel_names,
)
from amortized_stockout.amortized.estimator import (
    build_estimator,
    sample_posterior,
    save_estimator,
    train_estimator,
)
from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation.sbc import sbc_diagnostics
from amortized_stockout.model.priors import BasePrior, PopulationPrior
from common import parse, setup, write_json

log = logging.getLogger(__name__)
KIND_SEED_OFFSET = {"base": 100, "population": 200, "population_endogenous": 300}


def main() -> None:
    """Run step 3."""
    args = parse(
        "Train an amortizer.",
        extra=[
            (
                "--kind",
                {"choices": ["base", "population", "population_endogenous"], "default": "base"},
            )
        ],
    )
    cfg, paths = setup(args)
    kind = args.kind
    prior = (
        BasePrior(n_cov=cfg.n_cov)
        if kind == "base"
        else PopulationPrior.load(str(paths.population_prior))
    )
    sim_cfg = cfg.simulation_for(kind)
    train_panel = load_panel(paths.panel("train"))
    sampler = CovariateWindowSampler.from_panel(
        train_panel, cfg.feature_names, sim_cfg.context_length
    )
    log.info("covariate pool: %d windows of %d days", sampler.pool.shape[0], sampler.duration)

    key = jax.random.PRNGKey(cfg.seed + KIND_SEED_OFFSET[kind])
    k_train, k_test = jax.random.split(key)
    t0 = time.perf_counter()
    train_set = simulate_set(k_train, prior, sampler, sim_cfg)
    seconds_simulate = time.perf_counter() - t0
    test_set = simulate_set(k_test, prior, sampler, replace(sim_cfg, n_sim=cfg.n_sim_test))
    test_set.save(str(paths.simulated_test(kind)))
    log.info("simulated %d training windows in %.1fs", train_set.n, seconds_simulate)

    estimator = build_estimator(cfg.estimator)
    t0 = time.perf_counter()
    history = train_estimator(estimator, train_set.as_bayesflow(), cfg.estimator, verbose=0)
    seconds_train = time.perf_counter() - t0
    log.info("trained in %.1fs; final loss %.3f", seconds_train, history["loss"][-1])
    save_estimator(estimator, paths.estimator(kind))

    names = inference_variable_names(cfg.n_cov, cfg.feature_names)
    draws = sample_posterior(estimator, test_set.summary_variables, num_samples=250, seed=cfg.seed)
    diagnostics = sbc_diagnostics(
        draws, test_set.inference_variables, names, figure_dir=paths.figures, tag=kind
    )
    write_json(paths.sbc_metrics(kind), diagnostics)
    write_json(
        paths.estimator_meta(kind),
        {
            "kind": kind,
            "prior": "base" if kind == "base" else "population",
            "availability": sim_cfg.availability,
            "context_length": sim_cfg.context_length,
            "burn_in": sim_cfg.burn_in,
            "n_cov": cfg.n_cov,
            "feature_names": list(cfg.feature_names),
            "inference_variable_names": names,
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
