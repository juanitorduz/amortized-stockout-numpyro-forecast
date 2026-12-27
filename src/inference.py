"""SVI fits of the panel model and the population prior read from the warm fit.

`fit_panel()` is the inference of the fresh retail stockout example: a
mean-field ``AutoNormal`` guide trained with one-cycle Adam chained with
reduce-on-plateau. The same function fits the warm panel under the base prior
and refits a set of cold series on their context windows.

`population_prior()` turns the warm fit into the prior of a new series: the
mean and covariance, over warm series and posterior draws, of the log scale,
the state on the day before the new series' window and the static coordinates
(`pooled_parameters()`). `population_draws()` draws from the same pooled
vectors without the Normal.
"""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import random
from jax.typing import ArrayLike
from jaxtyping import Float, PRNGKeyArray
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.initialization import init_to_median
from numpyro_forecast import draw_posterior
from numpyro_forecast.typing import ForecastModel

from src.model import base_prior
from src.names import COORDINATES, DYNAMICS, STATE, Site
from src.types import Dynamics, MultivariateNormalPrior, PanelFit, Posterior

DYNAMICS_INDEX = [COORDINATES.index(name) for name in DYNAMICS]
"""The positions of `DYNAMICS` in `COORDINATES`."""

DYNAMICS_INDEX_AFTER_SCALE = [1 + index for index in DYNAMICS_INDEX]
"""The same positions in a vector with the log scale first."""


def svi_optimizer(
    num_steps: int, peak_learning_rate: float = 1e-3
) -> optax.GradientTransformation:
    """Return the optimizer of the example: one-cycle Adam with reduce-on-plateau.

    Parameters
    ----------
    num_steps
        Length of the one-cycle schedule.
    peak_learning_rate
        The learning rate at the peak of the cycle.

    Returns
    -------
    optax.GradientTransformation
        The chained transformation.
    """
    schedule = optax.linear_onecycle_schedule(
        transition_steps=num_steps,
        peak_value=peak_learning_rate,
        pct_start=0.3,
        pct_final=0.85,
        div_factor=2,
        final_div_factor=3,
    )
    return optax.chain(
        optax.adam(learning_rate=schedule),
        optax.contrib.reduce_on_plateau(factor=0.8, patience=20, accumulation_size=100),
    )


def fit_panel(
    rng_key: PRNGKeyArray,
    model: ForecastModel,
    covariates: Float[ArrayLike, " inputs time series"],
    data: Float[ArrayLike, " time series"],
    *,
    num_steps: int,
    num_draws: int,
    peak_learning_rate: float = 1e-3,
    batch_size: int | None = None,
) -> PanelFit:
    """Fit the model with mean-field SVI and draw its posterior.

    The guide starts at the prior medians (``init_to_median``).

    Parameters
    ----------
    rng_key
        The random key.
    model
        A ``(covariates, data=None)`` model, for example
        `~src.model.panel_model` with its prior bound.
    covariates
        The model inputs of the window.
    data
        The sales of the window, in sale units.
    num_steps
        Number of SVI steps.
    num_draws
        Number of posterior draws.
    peak_learning_rate
        The learning rate at the peak of the one-cycle schedule.
    batch_size
        Draw the posterior in chunks of this many draws (all at once if ``None``).

    Returns
    -------
    PanelFit
        The posterior draws as NumPy arrays, the losses and the wall time.

    Raises
    ------
    FloatingPointError
        If the loss of the last step is not finite.
    """
    key_fit, key_draw = random.split(rng_key)
    guide = AutoNormal(model, init_loc_fn=init_to_median(num_samples=15))
    svi = SVI(model, guide, svi_optimizer(num_steps, peak_learning_rate), Trace_ELBO())
    start = perf_counter()
    result = svi.run(
        key_fit, num_steps, jnp.asarray(covariates), jnp.asarray(data), progress_bar=False
    )
    losses = np.asarray(jax.block_until_ready(result.losses))
    seconds = perf_counter() - start
    if not np.isfinite(losses[-1]):
        msg = f"the SVI loss is not finite after {num_steps} steps"
        raise FloatingPointError(msg)
    draws = draw_posterior(
        key_draw, guide, result.params, num_draws, batch_size=batch_size, device="host"
    )
    posterior = {name: np.asarray(value) for name, value in draws.items()}
    return PanelFit(posterior=posterior, losses=losses, seconds=seconds)


def pooled_parameters(
    posterior: Posterior, log_scale: Float[np.ndarray, " series"], *, k: int
) -> Float[np.ndarray, " rows dim"]:
    """Pool the parameters of the warm series as seen ``k`` days before the end of the fit.

    One row per warm series and posterior draw: the log scale, the state on
    the day before the last ``k`` days of the fitted window, and the static
    coordinates of ``u``. When ``k`` is the length of the fitted window, the
    state is the initial state held in ``u``.

    Parameters
    ----------
    posterior
        Draws of a warm fit with a known scale: ``"u"`` ``(draws, series, dim)``
        and the paths ``"level"`` and ``"slope"`` ``(draws, time, series)``.
    log_scale
        The log scale of each warm series.
    k
        Days of history of the new series, between zero and the fitted length.

    Returns
    -------
    numpy.ndarray
        The pooled vectors, shape ``(draws * series, dim + 1)``.

    Raises
    ------
    ValueError
        If ``k`` is negative or larger than the fitted window.
    """
    u, level, slope = posterior[Site.U], posterior[Site.LEVEL], posterior[Site.SLOPE]
    num_days = level.shape[1]
    if not 0 <= k <= num_days:
        msg = f"k must be between 0 and the {num_days} fitted days, got {k}"
        raise ValueError(msg)
    num_state = len(STATE)
    if k == num_days:
        state = u[..., :num_state]
    else:
        day = num_days - k - 1
        state = np.stack([level[:, day], slope[:, day]], axis=-1)
    scale = np.broadcast_to(log_scale[None, :, None], (*u.shape[:2], 1))
    pooled = np.concatenate([scale, state, u[..., num_state:]], axis=-1)
    return pooled.reshape(-1, pooled.shape[-1])


def population_prior(
    posterior: Posterior,
    log_scale: Float[np.ndarray, " series"],
    *,
    k: int,
    dynamics: Dynamics = "fitted",
) -> MultivariateNormalPrior:
    """Read the prior of a new series with ``k`` days of history from a warm fit.

    The prior is the Normal with the mean and the covariance of
    `pooled_parameters()`. ``k = 0`` gives the prior of the state on the last
    fitted day, from which a forecast starts.

    Parameters
    ----------
    posterior
        Draws of a warm fit with a known scale (see `pooled_parameters()`).
    log_scale
        The log scale of each warm series.
    k
        Days of history of the new series, between zero and the fitted length.
    dynamics
        ``"fitted"`` keeps the pooled values of the `~src.names.DYNAMICS`
        coordinates. ``"base"`` resets them to the base prior, independent of
        the other coordinates: mean-field SVI over a sampled path shrinks the
        scales of the random walk, and this option does not pass that on.

    Returns
    -------
    MultivariateNormalPrior
        The prior of ``u`` with the log scale as its first coordinate.
    """
    pooled = pooled_parameters(posterior, log_scale, k=k).astype(np.float64)
    loc, covariance = pooled.mean(axis=0), np.cov(pooled, rowvar=False)
    if dynamics == "base":
        base = base_prior()
        index = DYNAMICS_INDEX_AFTER_SCALE
        loc[index] = base.loc[DYNAMICS_INDEX]
        covariance[index, :] = 0.0
        covariance[:, index] = 0.0
        covariance[index, index] = np.diag(base.scale_tril)[DYNAMICS_INDEX] ** 2
    return MultivariateNormalPrior(
        loc=loc.astype(np.float32),
        scale_tril=np.linalg.cholesky(covariance).astype(np.float32),
    )


def population_draws(
    rng_key: PRNGKeyArray,
    posterior: Posterior,
    log_scale: Float[np.ndarray, " series"],
    *,
    k: int,
    dynamics: Dynamics = "fitted",
    num_draws: int,
    num_series: int,
) -> Float[np.ndarray, " draws new_series dim"]:
    """Draw the parameters of new series from the pooled vectors of the warm series.

    This is `population_prior()` without its Normal: every draw is one row of
    `pooled_parameters()`. With ``dynamics="base"`` the `~src.names.DYNAMICS`
    coordinates of each draw are independent draws of the base prior, as in
    the population prior.

    Parameters
    ----------
    rng_key
        The random key.
    posterior
        Draws of a warm fit with a known scale (see `pooled_parameters()`).
    log_scale
        The log scale of each warm series.
    k
        Days of history of the new series, between zero and the fitted length.
    dynamics
        The treatment of the dynamics coordinates.
    num_draws
        Number of draws per new series.
    num_series
        Number of new series.

    Returns
    -------
    numpy.ndarray
        Vectors with the log scale first, shape ``(num_draws, num_series, dim)``.
    """
    key_rows, key_dynamics = random.split(rng_key)
    pooled = pooled_parameters(posterior, log_scale, k=k)
    shape = (num_draws, num_series)
    draws = pooled[np.asarray(random.choice(key_rows, pooled.shape[0], shape))]
    if dynamics == "base":
        base = base_prior()
        noise = np.asarray(random.normal(key_dynamics, (*shape, len(DYNAMICS_INDEX))))
        scale = np.diag(base.scale_tril)[DYNAMICS_INDEX]
        draws[..., DYNAMICS_INDEX_AFTER_SCALE] = base.loc[DYNAMICS_INDEX] + scale * noise
    return draws
