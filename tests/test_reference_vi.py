"""The non-amortized reference: per-series VI with the context filtered exactly."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro import handlers

from amortized_stockout.amortized.dataset import n_inference_variables
from amortized_stockout.data import schema
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.model.reference_vi import (
    ReferenceConfig,
    fit_reference,
    make_reference_model,
)
from amortized_stockout.model.series import (
    params_to_unconstrained,
    simulate_series_batch,
    unconstrained_to_params,
)
from test_kalman import dense_gaussian

N_COV = len(schema.FEATURE_NAMES)


def test_reference_likelihood_is_the_filtered_marginal_in_sale_units(
    toy_prior: HierarchicalPrior, key: jax.Array
) -> None:
    """At fixed parameters the model's factor is the exact marginal of the context."""
    n, k, first_day = 3, 6, 4
    rng = np.random.default_rng(1)
    loc, scale = toy_prior.as_normal()
    z = jnp.asarray(loc + 0.3 * scale * rng.normal(size=(n, len(loc))), dtype=jnp.float32)
    covariates = jnp.asarray(
        np.concatenate([rng.uniform(0.3, 1.0, (n, k, 1)), rng.uniform(0, 1, (n, k, N_COV))], -1),
        dtype=jnp.float32,
    )
    dow0 = jnp.asarray([0, 3, 6])
    y = jnp.asarray(rng.uniform(1.0, 8.0, (n, k)), dtype=jnp.float32)
    model = make_reference_model(loc, scale)
    with handlers.seed(rng_seed=0), handlers.condition(data={"z": z}):
        trace = handlers.trace(model).get_trace(covariates, dow0, y, first_day)
    loglik = np.asarray(trace["f_marginal_loglik"]["value"])
    params = unconstrained_to_params(z[:, :-1])
    days = (dow0[:, None] + jnp.arange(k)[None, :]) % 7
    offset = jnp.take_along_axis(params.seasonal, days, axis=1) + jnp.einsum(
        "nkc,nc->nk", covariates[:, :, 1:], params.b
    )
    factor = availability_factor(
        covariates[:, :, 0], params.b_avail[:, None], params.floor[:, None]
    )
    series_scale = np.exp(np.asarray(params.log_scale, dtype=np.float64))
    for s in range(n):
        p = {
            "y": y[s : s + 1] / series_scale[s],
            "factor": factor[s : s + 1],
            "offset": offset[s : s + 1],
            "noise_sd": noise_sd(factor, params.sigma[:, None])[s : s + 1],
            "init_level": z[s : s + 1, -1],
            "drift_scale": params.drift_scale[s : s + 1],
            "phi": params.phi_trend[s : s + 1],
            "tau_trend": params.tau_trend[s : s + 1],
        }
        ref = dense_gaussian(p, 0, first_day).loglik - k * np.log(series_scale[s])
        assert loglik[s] == pytest.approx(ref, rel=1e-3, abs=1e-2)


def test_fit_reference_layout_and_contraction(toy_prior: HierarchicalPrior, key: jax.Array) -> None:
    """Draws come back in the amortizer's layout and a 28-day context pins the demand level."""
    n, k, first_day = 6, 28, 20
    k_prior, k_sim, k_fit = jax.random.split(key, 3)
    params, state0 = toy_prior.sample(k_prior, n)
    covariates = jnp.concatenate([jnp.ones((n, k, 1)), jnp.zeros((n, k, N_COV))], axis=-1)
    dow0 = jnp.zeros((n,), dtype=jnp.int32)
    path = simulate_series_batch(
        jax.random.split(k_sim, n), params, state0, covariates, dow0, burn_in=first_day
    )
    loc, scale = toy_prior.as_normal()
    theta, losses = fit_reference(
        k_fit,
        loc,
        scale,
        np.asarray(covariates),
        np.asarray(dow0),
        np.asarray(path.y_raw),
        first_day=first_day,
        cfg=ReferenceConfig(svi_steps=600, num_draws=100),
    )
    assert theta.shape == (n, 100, n_inference_variables(N_COV))
    assert np.isfinite(losses).all()
    # The identified quantity: log expected demand at the forecast origin (level x scale).
    log_demand = theta[..., 0] + np.log(np.maximum(theta[..., -2], 1e-3))
    truth = np.asarray(params.log_scale) + np.log(
        np.maximum(np.asarray(path.state_last.level), 1e-3)
    )
    prior_sd = np.std(np.asarray(params_to_unconstrained(toy_prior.sample(key, 4000)[0]))[:, 0])
    error = np.abs(log_demand.mean(1) - truth)
    assert np.median(error) < 0.5 * prior_sd
