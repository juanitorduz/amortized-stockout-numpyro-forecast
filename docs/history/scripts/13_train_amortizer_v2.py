"""v2 step 3: simulate from the hierarchical predictive and train the amortizer.

``--kind store`` trains with the store context as direct conditions,
``--kind nostore`` the ablation without it (same simulations, same
architecture), ``--kind store_latent`` the store amortizer on the prior built
from the sampled-path panel fit (the downstream ablation of the Kalman
filter). Held-out simulations give the simulation-based diagnostics:
overall (mixed context lengths), per evaluation context length (one held-out
set per ``k``) and by known vs new store. ``--sbc-only`` recomputes the
diagnostics of a saved estimator.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import jax
import matplotlib

matplotlib.use("Agg")

from amortized_stockout.amortized.dataset import inference_variable_names
from amortized_stockout.amortized.dataset_v2 import (
    SimulatedSetV2,
    SimulationConfigV2,
    simulate_set_v2,
    summary_channel_names_v2,
)
from amortized_stockout.amortized.estimator import (
    build_estimator,
    load_estimator,
    sample_posterior,
    save_estimator,
    train_estimator,
)
from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation.sbc import sbc_diagnostics
from amortized_stockout.model.hier_prior import HierarchicalPrior
from common import parse, read_json, setup, write_json

log = logging.getLogger(__name__)
KIND_SEED_OFFSET = {"store": 400, "nostore": 400, "store_latent": 400}  # shared keys


def main() -> None:
    """Run v2 step 3."""
    args = parse(
        "Train the v2 amortizer.",
        extra=[
            ("--kind", {"choices": ["store", "nostore", "store_latent"], "default": "store"}),
            ("--sbc-only", {"action": "store_true"}),
        ],
    )
    cfg, paths = setup(args)
    kind = args.kind
    with_conditions = kind in ("store", "store_latent")
    # ``store_latent``: the store amortizer trained on the prior of the panel fit
    # that samples the path instead of filtering it (the Kalman-filter ablation).
    prior = HierarchicalPrior.load(
        paths.hier_prior_latent if kind == "store_latent" else paths.hier_prior
    )
    sim_cfg = SimulationConfigV2(
        n_sim=cfg.simulation.n_sim,
        k_min=cfg.k_min,
        k_max=cfg.k_max,
        burn_in=cfg.v2_burn_in,
        new_store_share=cfg.new_store_sim_share,
    )
    train_panel = load_panel(paths.panel("train"))
    sampler = CovariateWindowSampler.from_panel(train_panel, cfg.feature_names, cfg.k_max)
    key = jax.random.PRNGKey(cfg.seed + KIND_SEED_OFFSET[kind])
    k_train, k_test, k_fixed = jax.random.split(key, 3)
    test_set = simulate_set_v2(k_test, prior, sampler, replace(sim_cfg, n_sim=cfg.n_sim_test))
    test_set.save(str(paths.simulated_test(kind)))

    if args.sbc_only:
        estimator = load_estimator(paths.estimator(kind))
        meta = read_json(paths.estimator_meta(kind))
        train_n, seconds_simulate, seconds_train, history = (
            meta["n_sim"],
            meta["seconds_simulate"],
            meta["seconds_train"],
            meta["history"],
        )
    else:
        t0 = time.perf_counter()
        train_set = simulate_set_v2(k_train, prior, sampler, sim_cfg)
        seconds_simulate = time.perf_counter() - t0
        log.info(
            "simulated %d windows (k in [%d, %d], %d%% new-store) in %.1fs",
            train_set.n,
            cfg.k_min,
            cfg.k_max,
            int(100 * sim_cfg.new_store_share),
            seconds_simulate,
        )
        estimator = build_estimator(cfg.estimator, with_conditions=with_conditions)
        t0 = time.perf_counter()
        history = train_estimator(
            estimator, train_set.as_bayesflow(with_conditions=with_conditions), cfg.estimator
        )
        seconds_train = time.perf_counter() - t0
        log.info("trained in %.1fs; final loss %.3f", seconds_train, history["loss"][-1])
        save_estimator(estimator, paths.estimator(kind))
        train_n = train_set.n

    names = inference_variable_names(cfg.n_cov, cfg.feature_names)

    def diagnose(sim: SimulatedSetV2, tag: str = "") -> dict[str, object]:
        draws = sample_posterior(
            estimator,
            sim.summary_variables,
            num_samples=250,
            seed=cfg.seed,
            conditions=sim.inference_conditions if with_conditions else None,
        )
        out = {
            "all": sbc_diagnostics(
                draws,
                sim.inference_variables,
                names,
                figure_dir=paths.figures if tag else None,
                tag=tag,
            )
        }
        for label, mask in (
            ("known_store", sim.store_index >= 0),
            ("new_store", sim.store_index < 0),
        ):
            if mask.sum() >= 50:
                out[label] = sbc_diagnostics(draws[mask], sim.inference_variables[mask], names)
        return out

    diagnostics: dict[str, object] = {"mixed_k": diagnose(test_set, tag=kind)}
    for i, k in enumerate(cfg.eval_contexts):
        fixed = simulate_set_v2(
            jax.random.fold_in(k_fixed, i),
            prior,
            sampler,
            replace(sim_cfg, n_sim=cfg.n_sim_test, fixed_context=k),
        )
        diagnostics[f"k={k}"] = diagnose(fixed)
    write_json(paths.sbc_metrics(kind), diagnostics)
    write_json(
        paths.estimator_meta(kind),
        {
            "kind": kind,
            "prior": "hierarchical (sampled-path fit)"
            if kind == "store_latent"
            else "hierarchical (Kalman-filtered fit)",
            "store_context": with_conditions,
            "k_min": cfg.k_min,
            "k_max": cfg.k_max,
            "burn_in": sim_cfg.burn_in,
            "new_store_share": sim_cfg.new_store_share,
            "n_cov": cfg.n_cov,
            "feature_names": list(cfg.feature_names),
            "inference_variable_names": names,
            "summary_channel_names": summary_channel_names_v2(cfg.feature_names),
            "n_sim": train_n,
            "n_parameters": int(estimator.count_params()),
            "seconds_simulate": seconds_simulate,
            "seconds_train": seconds_train,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
