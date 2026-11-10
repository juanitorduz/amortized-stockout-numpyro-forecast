"""Fitting the panel model with SVI, drawing from the fit, forecasting its test window.

The optimizer is the one-cycle Adam + ``reduce_on_plateau`` chain of
*Forecasting Hierarchical Models - Part III*
(https://juanitorduz.github.io/numpyro_hierarchical_forecasting_3/), shared by
the panel fit and the reference VI; the guide is mean-field ``AutoNormal``
initialised at the prior medians.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Float
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.initialization import init_to_median
from numpyro.optim import optax_to_numpyro
from numpyro_forecast import draw_posterior, forecast
from numpyro_forecast.typing import ForecastModel

from amortized_stockout.model.kalman import sample_state, simulate_forward
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.model.panel_model import HYPER_SITES, SCALAR_SITES
from amortized_stockout.typing import Array, Key, typechecked


@dataclass(frozen=True)
class SVIConfig:
    """Settings of a variational fit.

    Attributes
    ----------
    num_steps
        Number of SVI steps.
    peak_learning_rate
        Peak of the one-cycle schedule.
    num_draws
        Posterior draws to take after the fit.
    batch_size
        Chunk size for drawing and forecasting (bounds peak memory).
    """

    num_steps: int = 10_000
    peak_learning_rate: float = 5e-3
    num_draws: int = 500
    batch_size: int = 250


@dataclass(frozen=True)
class PanelFit:
    """The result of `fit_panel`: the guide, its parameters and the loss trace."""

    guide: AutoNormal
    params: dict[str, Array]
    losses: Float[np.ndarray, " num_steps"]


def make_optimizer(num_steps: int, peak_value: float) -> optax.GradientTransformation:
    """One-cycle Adam chained with reduce-on-plateau.

    A linear one-cycle schedule (30% warm-up, decay to a sixth of the peak)
    under Adam, with ``reduce_on_plateau`` cutting the rate by 20% after 20
    stalled evaluations of a 100-step loss average.

    Parameters
    ----------
    num_steps
        Length of the schedule.
    peak_value
        Peak learning rate.

    Returns
    -------
    optax.GradientTransformation
        The optimizer chain.
    """
    scheduler = optax.linear_onecycle_schedule(
        transition_steps=num_steps,
        peak_value=peak_value,
        pct_start=0.3,
        pct_final=0.85,
        div_factor=2,
        final_div_factor=3,
    )
    return optax.chain(
        optax.adam(learning_rate=scheduler),
        optax.contrib.reduce_on_plateau(factor=0.8, patience=20, accumulation_size=100),
    )


@typechecked
def fit_panel(
    key: Key,
    model: ForecastModel,
    covariates_train: Float[Array, " n_inputs t_train n_series"],
    y_train: Float[Array, " t_train n_series"],
    cfg: SVIConfig,
) -> PanelFit:
    """Fit the panel model with SVI and a mean-field ``AutoNormal`` guide.

    Parameters
    ----------
    key
        PRNG key.
    model
        The panel model (`amortized_stockout.model.panel_model.make_panel_model`).
    covariates_train
        Inputs over the training window.
    y_train
        Scaled training sales.
    cfg
        SVI settings.

    Returns
    -------
    PanelFit
        The guide, learned parameters and loss trace.
    """
    guide = AutoNormal(model, init_loc_fn=init_to_median())
    optimizer = optax_to_numpyro(make_optimizer(cfg.num_steps, cfg.peak_learning_rate))
    svi = SVI(model, guide, optimizer, Trace_ELBO())
    result = svi.run(key, cfg.num_steps, covariates_train, y_train, progress_bar=False)
    losses = np.asarray(result.losses, dtype=np.float64)
    if not np.isfinite(losses[-1]):
        msg = "The SVI loss is not finite at the end of the run."
        raise RuntimeError(msg)
    return PanelFit(guide=guide, params=dict(result.params), losses=losses)


@typechecked
def draw_panel_posterior(key: Key, fit: PanelFit, cfg: SVIConfig) -> dict[str, Array]:
    """Posterior draws of every latent and deterministic site (sample axis first, on host)."""
    draws = draw_posterior(
        key, fit.guide, fit.params, cfg.num_draws, batch_size=cfg.batch_size, device="host"
    )
    return {name: jnp.asarray(value) for name, value in draws.items()}


@typechecked
def series_posterior(posterior: dict[str, Array]) -> dict[str, np.ndarray]:
    """Per-series parameter draws: ``(sample, n_series)`` scalars, ``seasonal``, ``b``.

    ``seasonal`` is ``(sample, n_series, 7)`` (indexed by panel day) and ``b``
    is ``(sample, n_cov, n_series)``.
    """
    names = [*SCALAR_SITES, "seasonal", "b"]
    return {name: np.asarray(jax.device_get(posterior[name])) for name in names}


@typechecked
def hyperposterior(posterior: dict[str, Array]) -> dict[str, np.ndarray]:
    """Draws of the global sites a new series' prior is built from (`HYPER_SITES`)."""
    return {name: np.asarray(jax.device_get(posterior[name])) for name in HYPER_SITES}


@typechecked
def terminal_states(
    key: Key, posterior: dict[str, Array]
) -> tuple[Float[np.ndarray, " sample n_series"], Float[np.ndarray, " sample n_series"]]:
    """Level and slope on the last training day, one draw per posterior draw.

    Under the Kalman-filtered model the state is drawn from the filtered
    terminal distribution; under the sampled-path model it is read off the
    sampled path.
    """
    if "state_last_mean" in posterior:
        mean = jnp.asarray(posterior["state_last_mean"])
        cov = jnp.asarray(posterior["state_last_cov"])
        keys = jax.random.split(key, mean.shape[0])
        states = jax.vmap(sample_state)(keys, mean, cov)
        return np.asarray(states[..., 0]), np.asarray(states[..., 1])
    drift = np.asarray(posterior["drift"])
    slope = np.asarray(posterior["slope"])
    level = np.asarray(posterior["init_level"]) + drift.sum(axis=-2) + slope.sum(axis=-2)
    return level, slope[:, -1, :]


@typechecked
def forecast_panel(
    key: Key,
    model: ForecastModel,
    posterior: dict[str, Array],
    y_train: Float[Array, " t_train n_series"],
    covariates: Float[Array, " n_inputs duration n_series"],
    *,
    batch_size: int,
) -> Float[np.ndarray, " sample horizon n_series"]:
    """Forecast the test window on the scaled axis.

    Under the Kalman-filtered model, each draw's terminal state is sampled
    from the filtered distribution and the dynamics and the Gaussian
    observation are simulated forward with that draw's parameters; under the
    sampled-path model, `numpyro_forecast.forecast` continues the path.
    """
    if "state_last_mean" not in posterior:
        draws = forecast(
            key, model, posterior, y_train, covariates, batch_size=batch_size, device="host"
        )
        return np.asarray(draws)
    t_train = y_train.shape[0]
    future = covariates[:, t_train:, :]
    horizon = future.shape[1]
    days = (t_train + jnp.arange(horizon)) % 7
    seasonal = jnp.asarray(posterior["seasonal"])  # (sample, n_series, 7)
    b = jnp.asarray(posterior["b"])  # (sample, n_cov, n_series)

    def one(k: Key, i: Array) -> Array:
        k_state, k_sim = jax.random.split(k)
        state = sample_state(
            k_state, posterior["state_last_mean"][i], posterior["state_last_cov"][i]
        )
        offset = seasonal[i][:, days].T + (future[1:] * b[i][:, None, :]).sum(axis=0)
        factor = availability_factor(future[0], posterior["b_avail"][i], posterior["floor"][i])
        return simulate_forward(
            k_sim,
            state,
            factor,
            offset,
            noise_sd(factor, posterior["sigma"][i]),
            posterior["drift_scale"][i],
            posterior["phi_trend"][i],
            posterior["tau_trend"][i],
        )

    n_draws = seasonal.shape[0]
    keys = jax.random.split(key, n_draws)
    return np.asarray(jax.lax.map(lambda ki: one(ki[0], ki[1]), (keys, jnp.arange(n_draws))))


@typechecked
def seasonal_naive(
    history: Float[np.ndarray, " t_obs n_series"], horizon: int, period: int = 7
) -> Float[np.ndarray, " horizon n_series"]:
    """Seasonal-naive point forecast: repeat the last ``period`` observations."""
    if history.shape[0] < period:
        msg = f"Need at least {period} observations, got {history.shape[0]}."
        raise ValueError(msg)
    return history[-period:][np.arange(horizon) % period]
