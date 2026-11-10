"""The hierarchical panel model, a `numpyro_forecast` custom model.

The model of the `numpyro_forecast` fresh-retail stockout example (damped
local-linear trend on scaled sales, zero-sum weekly profile, store-pooled
regression, floored saturating availability factor) with its per-series
parameters split by what 76 days of one series can identify:

- **populations** (`POPULATION_SITES`, learned location and spread, learned
  centring): the initial level and the noise scale; the weekly profile
  (``ZeroSumNormal(seasonal_scale)``) and the regression coefficients
  (``b ~ N(b_loc_store, b_scale_store)``, ``b_loc_store ~ N(b_mu, b_tau)``)
  are hierarchical as in the example;
- **shared** by the panel (`SHARED_SITES`): the level and slope dynamics,
  which one series barely informs;
- **per series with the example's prior** (`SERIES_SITES`): the
  availability curve. Daily sales confound it with endogenous stockouts
  (stockouts happen on strong days), and a pooled estimate of it comes out
  flat; the example's prior describes the purchase-opportunity mechanism
  and forecasts sold-out days far better (``docs/history/RESULTS_V2.md``,
  section 9).

The level/slope path is integrated out by dynestyx's Kalman filter
(`amortized_stockout.model.kalman`, ``path="kalman"``), so the variational
guide only approximates static parameters; ``path="latent"`` samples the
path day by day with `numpyro_forecast.innovations` and
`numpyro_forecast.markov_series` as the example does (kept for comparison:
mean-field SVI over the innovations switches the random walk off).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jaxtyping import Float, Int
from numpyro import handlers
from numpyro.infer.reparam import LocScaleReparam
from numpyro_forecast import Horizon, innovations, markov_series, predict
from numpyro_forecast.features import periodic_repeat
from numpyro_forecast.typing import ForecastModel

from amortized_stockout.model.kalman import (
    KalmanBackend,
    kalman_filter,
    local_linear_dynamics,
    terminal_state,
)
from amortized_stockout.model.observation import availability_factor, noise_sd
from amortized_stockout.typing import Array, typechecked

PanelPath = Literal["kalman", "latent"]
"""How the level/slope path is handled (see the module docstring)."""

PRIORS: dict[str, tuple[float, float, str]] = {
    # site: (centre, scale, link) on the unconstrained scale, from the example.
    "init_level": (1.0, 0.5, "identity"),
    "sigma": (-1.1, 0.8, "log"),
    "drift_scale": (-3.0, 1.0, "log"),
    "phi_trend": (1.5, 0.8, "logit"),
    "tau_trend": (-4.0, 1.0, "log"),
    "b_avail": (1.0, 0.5, "log"),
    "floor": (-2.3, 0.8, "logit"),
}
"""Priors of the scalar per-series parameters on their unconstrained scale.

For population sites they are the hyperpriors (location ``N(centre, scale)``,
spread ``HalfNormal(scale)``); for shared and per-series sites, the prior.
"""

PriorTable = Mapping[str, tuple[float, float, str]]
"""``site -> (centre, scale, link)`` overrides of `PRIORS` (the link must not change)."""

SALES_WEIGHTED_AVAILABILITY: dict[str, tuple[float, float, str]] = {
    "b_avail": (-1.0, 1.0, "log"),
}
"""An availability-curve prior centred near linear, for sales-weighted availability.

The example's prior (``log b_avail ~ N(1, 0.5)``, median curvature 2.7) makes
the factor strongly concave: a day 75% in stock keeps over 90% of its
sales. That suits availability measured as the share of *hours* in stock,
where the empty hours are the quiet ones. Sales-weighted availability already
weights each hour by its share of the day's demand, so the factor should be
close to ``f(a) = a``: this prior has median curvature 0.37 (``f(0.75)``
about 0.8) and still reaches the example's centre at two standard
deviations.
"""

POPULATION_SITES: tuple[str, ...] = ("init_level", "sigma")
SHARED_SITES: tuple[str, ...] = ("drift_scale", "phi_trend", "tau_trend")
SERIES_SITES: tuple[str, ...] = ("b_avail", "floor")
SCALAR_SITES: tuple[str, ...] = (*SHARED_SITES, *SERIES_SITES, *POPULATION_SITES)
"""Every scalar per-series parameter (exposed as a deterministic site of shape ``(n_series,)``)."""

HYPER_SITES: tuple[str, ...] = (
    *[f"mu_{name}" for name in POPULATION_SITES],
    *[f"tau_{name}" for name in POPULATION_SITES],
    *[f"u_{name}" for name in SHARED_SITES],
    "seasonal_scale",
    "b_mu",
    "b_tau",
    "b_scale_store",
)
"""Global sites a new series' prior is built from (``u_*``: shared parameters, unconstrained)."""


def constrain(name: str, value: Array) -> Array:
    """Map an unconstrained draw of site ``name`` to its constrained value."""
    link = PRIORS[name][2]
    if link == "log":
        return jnp.exp(value)
    if link == "logit":
        return jax.nn.sigmoid(value)
    return value


def _sample(name: str, distribution: dist.Distribution) -> Array:
    return jnp.asarray(numpyro.sample(name, distribution))


def _deterministic(name: str, value: Array) -> Array:
    return jnp.asarray(numpyro.deterministic(name, value))


@typechecked
def make_panel_model(
    series_to_store: Int[Array, " n_series"],
    n_stores: int,
    n_series: int,
    n_cov: int,
    *,
    path: PanelPath = "kalman",
    kalman_backend: KalmanBackend = "cd_dynamax",
    priors: PriorTable | None = None,
) -> ForecastModel:
    """Build the panel model.

    Parameters
    ----------
    series_to_store
        Integer store index of each series.
    n_stores
        Number of distinct stores.
    n_series
        Number of store-product series (the trailing observation axis).
    n_cov
        Number of regression features (excluding availability).
    path
        ``"kalman"``: the path is integrated out by dynestyx's Kalman filter,
        and the filtered terminal state is exposed as ``state_last_mean`` and
        ``state_last_cov``. ``"latent"``: the path is sampled.
    kalman_backend
        dynestyx filter backend for ``path="kalman"``.
    priors
        Overrides of `PRIORS` (e.g. `SALES_WEIGHTED_AVAILABILITY`).

    Returns
    -------
    ForecastModel
        ``model(covariates, data=None)`` with ``covariates`` the
        ``(1 + n_cov, duration, n_series)`` inputs (availability first) and
        ``data`` the scaled sales ``(t_obs, n_series)``.
    """
    table = {**PRIORS, **(priors or {})}
    for name, (_, _, link) in table.items():
        if link != PRIORS[name][2]:
            msg = f"The prior override of {name} changes its link ({link} != {PRIORS[name][2]})."
            raise ValueError(msg)

    def panel_model(
        covariates: Float[Array, " n_inputs duration n_series"],
        data: Float[Array, " t_obs n_series"] | None = None,
    ) -> None:
        """Sample the parameters and score ``data`` (filtered, or along a sampled path)."""
        duration = covariates.shape[-2]
        theta: dict[str, Array] = {}
        for name in SHARED_SITES:
            centre, scale, _ = table[name]
            u = _sample(f"u_{name}", dist.Normal(centre, scale))
            theta[name] = _deterministic(name, jnp.broadcast_to(constrain(name, u), (n_series,)))
        mu = {
            name: _sample(f"mu_{name}", dist.Normal(table[name][0], table[name][1]))
            for name in POPULATION_SITES
        }
        tau = {
            name: _sample(f"tau_{name}", dist.HalfNormal(table[name][1]))
            for name in POPULATION_SITES
        }
        centred = {
            name: _sample(f"centered_{name}", dist.Uniform(0.0, 1.0))
            for name in (*POPULATION_SITES, "b")
        }
        seasonal_scale = _sample("seasonal_scale", dist.HalfNormal(0.2))
        b_mu = _sample("b_mu", dist.Normal(0.0, 0.5).expand([n_cov]).to_event(1))
        b_tau = _sample("b_tau", dist.HalfNormal(0.5).expand([n_cov]).to_event(1))
        with numpyro.plate("store", n_stores, dim=-1), numpyro.plate("covariate", n_cov, dim=-2):
            b_loc_store = _sample("b_loc_store", dist.Normal(b_mu[:, None], b_tau[:, None]))
            b_scale_store = _sample("b_scale_store", dist.HalfNormal(0.3))

        with numpyro.plate("series", n_series, dim=-1):
            for name in POPULATION_SITES:
                reparam = LocScaleReparam(centered=centred[name])
                with handlers.reparam(config={f"u_{name}": reparam}):
                    u = _sample(f"u_{name}", dist.Normal(mu[name], tau[name]))
                theta[name] = _deterministic(name, constrain(name, u))
            for name in SERIES_SITES:
                centre, scale, _ = table[name]
                u = _sample(f"u_{name}", dist.Normal(centre, scale))
                theta[name] = _deterministic(name, constrain(name, u))
            seasonal = _sample("seasonal", dist.ZeroSumNormal(seasonal_scale, event_shape=(7,)))
            with (
                numpyro.plate("covariate", n_cov, dim=-2),
                handlers.reparam(config={"b": LocScaleReparam(centered=centred["b"])}),
            ):
                b = _sample(
                    "b",
                    dist.Normal(b_loc_store[:, series_to_store], b_scale_store[:, series_to_store]),
                )

        # The weekly profile is indexed by panel day (day 0 is the first training date).
        seasonal_rep = periodic_repeat(jnp.swapaxes(seasonal, -1, -2), duration, axis=-2)
        offset = seasonal_rep + (covariates[1:] * b[:, None, :]).sum(axis=0)
        factor = availability_factor(covariates[0], theta["b_avail"], theta["floor"])
        sd = noise_sd(factor, theta["sigma"])

        if path == "latent":
            h = Horizon.from_data(covariates, data)
            with numpyro.plate("series", n_series, dim=-1):
                drift = innovations(
                    h,
                    "drift",
                    dist.Normal(0.0, theta["drift_scale"]),
                    reparam=LocScaleReparam(centered=0.0),
                )
            phi, tau_trend = theta["phi_trend"], theta["tau_trend"]

            def slope_transition(carry: Array, _: Array | None) -> dist.Distribution:
                return dist.Normal(phi * carry, tau_trend)

            slope = markov_series(
                h,
                "slope",
                jnp.zeros(n_series),
                slope_transition,
                reparam_config={"slope": LocScaleReparam(centered=0.0)},
            )
            level = theta["init_level"] + jnp.cumsum(drift, axis=-2) + jnp.cumsum(slope, axis=-2)
            predict(h, lambda m: dist.Normal(m, sd), factor * (level + offset))
            return

        if data is None:
            return
        t_obs = data.shape[0]
        # dynestyx's nesting order: the Filter outside the plate; the dynamics are
        # built inside the plate, which tells dynestyx the per-series event shapes.
        with kalman_filter(kalman_backend), dsx.plate("series", n_series):
            dynamics = local_linear_dynamics(
                theta["init_level"],
                theta["drift_scale"],
                theta["phi_trend"],
                theta["tau_trend"],
                factor[:t_obs].T,
                offset[:t_obs].T,
                sd[:t_obs].T,
                backend=kalman_backend,
            )
            result = dsx.sample(
                "f", dynamics, obs_times=jnp.arange(t_obs, dtype=data.dtype), obs_values=data.T
            )
        state_mean, state_cov = terminal_state(result.states)
        numpyro.deterministic("state_last_mean", state_mean)
        numpyro.deterministic("state_last_cov", state_cov)

    return panel_model
