"""From posterior draws of the inference vector to forecasts.

The amortizer returns draws of ``[unconstrained statics, level_last,
slope_last]``; mapping them back to `SeriesParams` and a `SeriesState` and
running `simulate_series` over the future covariates gives the forecast. The
same path produces the counterfactual full-availability demand forecast by
pinning the availability input to one.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Float, Int

from amortized_stockout.amortized.dataset import split_targets
from amortized_stockout.model.series import (
    SeriesParams,
    SeriesState,
    simulate_series,
    unconstrained_to_params,
)
from amortized_stockout.typing import Array, ArrayLike, Key, typechecked


class Posterior(NamedTuple):
    """Posterior draws for a batch of series, ``(n_series, n_samples)`` leading dims."""

    params: SeriesParams
    state_last: SeriesState


@typechecked
def draws_to_posterior(draws: Float[ArrayLike, " n_series n_samples n_targets"]) -> Posterior:
    """Map inference-vector draws back to constrained parameters and the terminal state."""
    theta, state = split_targets(jnp.asarray(draws, dtype=jnp.float32))
    return Posterior(params=unconstrained_to_params(theta), state_last=state)


_simulate_over_samples = jax.vmap(simulate_series, in_axes=(0, 0, 0, None, None))
_simulate_over_series = jax.jit(jax.vmap(_simulate_over_samples, in_axes=(0, 0, 0, 0, 0)))
"""Jitted once at import so repeated forecasts of the same shapes reuse the compilation."""


@typechecked
def forecast_posterior(
    key: Key,
    posterior: Posterior,
    future_covariates: Float[ArrayLike, " n_series horizon n_inputs"],
    dow0: Int[ArrayLike, " n_series"],
    *,
    pin_availability: bool = False,
) -> tuple[
    Float[Array, " n_series n_samples horizon"], Float[Array, " n_series n_samples horizon"]
]:
    """Forecast every series from its posterior draws over the future covariates.

    Parameters
    ----------
    key
        PRNG key.
    posterior
        Draws with ``(n_series, n_samples)`` leading dims.
    future_covariates
        Known future inputs, availability first.
    dow0
        Weekday of the first forecast day of each series.
    pin_availability
        If ``True``, set availability to one over the horizon: the
        counterfactual forecast of uncensored demand.

    Returns
    -------
    tuple
        ``(sales, demand)`` draws in sale units: the predictive sales
        (including observation noise) and the expected full-availability
        demand path.
    """
    cov = jnp.asarray(future_covariates, dtype=jnp.float32)
    if pin_availability:
        cov = cov.at[:, :, 0].set(1.0)
    n_series, n_samples = posterior.state_last.level.shape
    keys = jax.random.split(key, (n_series, n_samples))
    path = _simulate_over_series(
        keys, posterior.params, posterior.state_last, cov, jnp.asarray(dow0)
    )
    return path.y_raw, path.demand_raw
