"""The non-amortized reference: per-series variational inference under the same prior.

For each cold series, the posterior of its parameters given its context
under the new-series prior (`HierarchicalPrior.as_normal`), computed with
mean-field SVI and the same exact treatment of the path as the panel fit:
the context is filtered by dynestyx's Kalman filter, starting from the state
distribution at the context's first day (``(init_level, 0)`` propagated
through the unobserved days since panel day 0, `propagated_covariance`).
The observation is the panel's Gaussian one, written on the sale-unit axis
(``H_t = scale f_t [1, 0]``, noise ``scale s_t``), so the series scale is a
parameter of the likelihood rather than of a change of variables.

All series are fitted in one SVI run: their priors and the mean-field guide
factorize over series, so this equals separate fits and compiles once.
Draws come back in the amortizer's inference-vector layout
(`amortized_stockout.amortized.dataset.inference_targets`), the state drawn
from the filtered distribution at the last context day.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jaxtyping import Float, Int
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.initialization import init_to_median
from numpyro.optim import optax_to_numpyro

from amortized_stockout.model.kalman import (
    KalmanBackend,
    kalman_filter,
    local_linear_dynamics,
    propagated_covariance,
    sample_state,
    terminal_state,
)
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.model.panel_fit import make_optimizer
from amortized_stockout.model.series import SEASON_PERIOD, unconstrained_to_params
from amortized_stockout.typing import Array, Key, typechecked


@dataclass(frozen=True)
class ReferenceConfig:
    """Settings of the reference VI.

    Attributes
    ----------
    svi_steps, peak_learning_rate
        SVI length and one-cycle peak (`amortized_stockout.model.panel_fit.make_optimizer`).
    num_draws
        Posterior draws per series.
    """

    svi_steps: int = 4_000
    peak_learning_rate: float = 5e-3
    num_draws: int = 500


def make_reference_model(
    prior_loc: Float[np.ndarray, " dim"],
    prior_scale: Float[np.ndarray, " dim"],
    *,
    backend: KalmanBackend = "cd_dynamax",
) -> Callable[..., None]:
    """The batched single-series model with the context filtered exactly.

    Parameters
    ----------
    prior_loc, prior_scale
        Diagonal Normal prior on ``[unconstrained statics, initial level]``.
    backend
        dynestyx filter backend.

    Returns
    -------
    Callable
        ``model(covariates, dow0, y, first_day)`` for ``covariates (n, k,
        n_inputs)``, start weekdays ``(n,)``, sales ``(n, k)`` in sale units
        and the panel day of the first context day.
    """
    loc = jnp.asarray(prior_loc, dtype=jnp.float32)
    scale = jnp.asarray(prior_scale, dtype=jnp.float32)

    def model(
        covariates: Float[Array, " n k n_inputs"],
        dow0: Int[Array, " n"],
        y: Float[Array, " n k"],
        first_day: int,
    ) -> None:
        n, k = y.shape
        with numpyro.plate("series", n, dim=-1):
            z = jnp.asarray(numpyro.sample("z", dist.Normal(loc, scale).to_event(1)))
        params = unconstrained_to_params(z[:, :-1])
        days = (dow0[:, None] + jnp.arange(k)[None, :]) % SEASON_PERIOD
        offset = jnp.take_along_axis(params.seasonal, days, axis=1) + jnp.einsum(
            "nkc,nc->nk", covariates[:, :, 1:], params.b
        )
        factor = availability_factor(
            covariates[:, :, 0], params.b_avail[:, None], params.floor[:, None]
        )
        series_scale = jnp.exp(params.log_scale)[:, None]
        initial_cov = propagated_covariance(
            params.phi_trend, params.drift_scale, params.tau_trend, first_day + 1
        )
        with kalman_filter(backend), dsx.plate("series", n):
            dynamics = local_linear_dynamics(
                z[:, -1],
                params.drift_scale,
                params.phi_trend,
                params.tau_trend,
                series_scale * factor,
                offset,
                series_scale * noise_sd(factor, params.sigma[:, None]),
                initial_cov=initial_cov,
                backend=backend,
            )
            result = dsx.sample("f", dynamics, obs_times=jnp.arange(k, dtype=y.dtype), obs_values=y)
        state_mean, state_cov = terminal_state(result.states)
        numpyro.deterministic("state_last_mean", state_mean)
        numpyro.deterministic("state_last_cov", state_cov)

    return model


@typechecked
def fit_reference(
    key: Key,
    prior_loc: Float[np.ndarray, " dim"],
    prior_scale: Float[np.ndarray, " dim"],
    covariates: Float[np.ndarray, " n k n_inputs"],
    dow0: Int[np.ndarray, " n"],
    y: Float[np.ndarray, " n k"],
    *,
    first_day: int,
    cfg: ReferenceConfig,
    backend: KalmanBackend = "cd_dynamax",
) -> tuple[Float[np.ndarray, " n num_draws n_targets"], Float[np.ndarray, " num_steps"]]:
    """Fit the reference posterior of every series and draw it in the inference-vector layout.

    Parameters
    ----------
    key
        PRNG key.
    prior_loc, prior_scale
        The prior (`HierarchicalPrior.as_normal`).
    covariates, dow0, y
        Context inputs, start weekdays and sales (sale units).
    first_day
        Panel day of the first context day (``t_train - k``).
    cfg
        Settings.
    backend
        dynestyx filter backend.

    Returns
    -------
    tuple
        ``(theta, losses)``: draws ``(n, num_draws, n_unconstrained + 2)``
        and the ELBO trace.
    """
    model = make_reference_model(prior_loc, prior_scale, backend=backend)
    guide = AutoNormal(model, init_loc_fn=init_to_median())
    optimizer = optax_to_numpyro(make_optimizer(cfg.svi_steps, cfg.peak_learning_rate))
    args = (jnp.asarray(covariates), jnp.asarray(dow0), jnp.asarray(y), first_day)
    k_fit, k_draw, k_state = jax.random.split(key, 3)
    result = SVI(model, guide, optimizer, Trace_ELBO()).run(
        k_fit, cfg.svi_steps, *args, progress_bar=False
    )
    draws = Predictive(
        model,
        guide=guide,
        params=result.params,
        num_samples=cfg.num_draws,
        return_sites=["z", "state_last_mean", "state_last_cov"],
    )(k_draw, *args)
    n_draws, n = cfg.num_draws, y.shape[0]
    keys = jax.random.split(k_state, n_draws)
    states = jax.vmap(sample_state)(keys, draws["state_last_mean"], draws["state_last_cov"])
    theta = jnp.concatenate([draws["z"][..., :-1], states], axis=-1)  # (draws, n, targets)
    theta = np.asarray(jnp.swapaxes(theta, 0, 1))
    if theta.shape[:2] != (n, n_draws):
        msg = f"Unexpected draw shape {theta.shape}."
        raise RuntimeError(msg)
    return theta, np.asarray(result.losses)
