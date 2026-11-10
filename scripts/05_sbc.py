"""Step 5: simulation-based checks of the amortizers at every evaluation context length.

For each ``k`` a held-out set of windows is simulated from the prior the
amortizer was trained on; posterior draws are compared with the simulated
truth (BayesFlow's contraction, z-score and calibration error, plus the
identified ``log_scale + log(level_last)``). The final ensemble, each of its
replicates and the mixture-prior ablation are checked; the ensemble's
figures are drawn at the headline context length.
"""

from __future__ import annotations

import logging

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")

from amortized_stockout.amortized.dataset import inference_variable_names, simulate_set
from amortized_stockout.amortized.estimator import load_estimator, sample_ensemble
from amortized_stockout.amortized.windows import CovariateWindowSampler
from amortized_stockout.data.panel import load_panel
from amortized_stockout.evaluation.sbc import sbc_diagnostics
from amortized_stockout.model.priors import PriorKind, load_prior
from common import parse, setup, write_json

log = logging.getLogger(__name__)

N_DRAWS: int = 250


def main() -> None:
    """Run step 5."""
    cfg, paths = setup(parse("Simulation-based checks of the amortizers."))
    sampler = CovariateWindowSampler.from_panel(
        load_panel(paths.panel("train")), cfg.feature_names, cfg.k_max
    )
    names = inference_variable_names(cfg.n_cov, cfg.feature_names)
    replicates = [
        load_estimator(paths.estimator("hierarchical", r)) for r in range(cfg.n_replicates)
    ]
    groups: dict[str, tuple[PriorKind, list]] = {
        "final": ("hierarchical", replicates),
        **{f"final_r{r}": ("hierarchical", [est]) for r, est in enumerate(replicates)},
        "mixture_prior": ("mixture", [load_estimator(paths.estimator("mixture", 0))]),
    }
    priors = {kind: load_prior(kind, paths.prior(kind)) for kind in ("hierarchical", "mixture")}
    key = jax.random.PRNGKey(cfg.seed + 5)
    held_out = {
        (kind, k): simulate_set(
            jax.random.fold_in(key, 100 * i + k),
            priors[kind],
            sampler,
            cfg.simulation.with_context(k, cfg.n_sim_test),
        )
        for i, kind in enumerate(priors)
        for k in cfg.eval_contexts
    }
    out: dict[str, dict[str, object]] = {}
    for label, (kind, estimators) in groups.items():
        out[label] = {}
        for k in cfg.eval_contexts:
            sim = held_out[(kind, k)]
            draws = sample_ensemble(
                estimators, sim.summary_variables, num_samples=N_DRAWS, seed=cfg.seed
            )
            draw_figures = label == "final" and k == cfg.headline_context
            diagnostics = sbc_diagnostics(
                draws,
                sim.inference_variables,
                names,
                figure_dir=paths.figures if draw_figures else None,
                tag=f"k{k}",
            )
            errors = np.asarray(list(diagnostics["calibration_error"].values()))
            diagnostics["max_calibration_error"] = {"all": float(errors.max())}
            out[label][f"k={k}"] = diagnostics
            log.info(
                "%s k=%d: max calibration error %.3f, contraction(log_demand_last) %.2f",
                label,
                k,
                errors.max(),
                diagnostics["contraction"]["log_demand_last"],
            )
    write_json(paths.sbc, out)


if __name__ == "__main__":
    main()
