r"""The panel model of the study and its Gaussian prior.

The observation and state equations are those of the
[fresh retail stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html)
of ``numpyro_forecast``. For a series $s$ and a day $t$, on the scale where one
is an average day of the series:

$$
\begin{align*}
y_{t,s} &\sim \text{Normal}\left(m_s f_{t,s} \mu_{t,s},\;
    m_s \left(f_{t,s} (\sigma_s + \lambda_s \, \text{softplus}(\ell_{t,s})) + 0.02\right)\right) \\
\mu_{t,s} &= \ell_{t,s} + \gamma_{d(t),s} + \sum_c \beta_{c,s} x_{c,t,s} \\
\ell_{t,s} &= \ell_{t-1,s} + \delta_{t,s} + \varepsilon_{t,s}, \qquad
    \varepsilon_{t,s} \sim \text{Normal}(0, \tau_s) \\
\delta_{t,s} &\sim \text{Normal}(\phi_s \delta_{t-1,s}, \tau^{\delta}_s) \\
f_{t,s} &= \rho_s + (1 - \rho_s) \frac{1 - e^{-b_s a_{t,s}}}{1 - e^{-b_s}}
\end{align*}
$$

with the scale $m_s$ in sale units, the level $\ell$, the slope $\delta$, the
weekly profile $\gamma$ (it sums to zero), the regression features $x$ and the
availability $a$.

Three things differ from the example, so that the same function serves a warm
panel, a new series and a forecast that continues from a known state:

- The parameters of a series are one vector ``u`` in unconstrained space with a
  multivariate Normal prior, `Prior`. The prior is an argument: the base prior
  of `base_prior()` for the warm panel, a population prior for a new series.
- ``u`` starts with the state $(\ell, \delta)$ of the day before the first day
  of the window. Given ``u`` the days of the window do not depend on earlier
  days, so a call on the forecast window alone continues a series.
- The likelihood is in sale units. A warm series passes its scale $m_s$; a new
  series has $\log m_s$ as the first coordinate of ``u``.

The weekly profile multiplies the weekday indicators of the inputs, so a window
can start on any weekday.
"""

from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jaxtyping import Float
from numpyro.distributions import constraints
from numpyro.distributions.transforms import ZeroSumTransform, biject_to
from numpyro.infer import Predictive
from numpyro.infer.reparam import LocScaleReparam
from numpyro_forecast import Horizon, innovations, markov_series, predict
from scipy import special, stats

from src.data import DAYS_PER_WEEK, FEATURES, WEEKDAYS

Array = jax.Array

BASAL_NOISE = 0.02
"""Constant part of the noise scale on the scaled axis (see the example for why)."""

STATE = ("level", "slope")
"""The state coordinates of ``u``: level and slope of the day before the window."""

DYNAMICS = ("log_drift_scale", "logit_slope_damping", "log_slope_scale")
"""The coordinates of ``u`` that set how the level moves."""

COORDINATES = (
    *STATE,
    *DYNAMICS,
    "log_availability_curvature",
    "logit_floor",
    "log_sigma",
    "log_noise_loading",
    *(f"weekly_{d}" for d in range(DAYS_PER_WEEK - 1)),
    *(f"effect_{name}" for name in FEATURES),
)
"""The coordinates of ``u`` for a series with a known scale."""

SCALE = "log_scale"
"""The extra first coordinate of ``u`` for a series with an unknown scale."""

_POSITIVE = biject_to(constraints.positive)
_UNIT_INTERVAL = biject_to(constraints.unit_interval)
_ZERO_SUM = ZeroSumTransform(transform_ndims=1)
_NORMAL_95 = stats.norm.ppf(0.95)


class Prior(NamedTuple):
    """A multivariate Normal prior of ``u`` in unconstrained space.

    Attributes
    ----------
    loc
        The mean, in the order of `COORDINATES` (preceded by `SCALE` when the
        scale is unknown).
    scale_tril
        The lower Cholesky factor of the covariance.
    """

    loc: Float[np.ndarray, " dim"]
    scale_tril: Float[np.ndarray, " dim dim"]


class SeriesParameters(NamedTuple):
    """The named parameters of a batch of series, each of shape ``(series,)`` unless noted.

    Attributes
    ----------
    scale
        Sale units per scaled unit.
    level, slope
        The state of the day before the window.
    drift_scale, slope_damping, slope_scale
        The dynamics of the level.
    availability_curvature, floor
        The availability factor.
    sigma, noise_loading
        The noise scale.
    weekly
        The weekly profile, Monday first, shape ``(series, 7)``; it sums to zero.
    effects
        The regression coefficients in `src.data.FEATURES` order, shape ``(series, 4)``.
    """

    scale: Float[Array, " series"]
    level: Float[Array, " series"]
    slope: Float[Array, " series"]
    drift_scale: Float[Array, " series"]
    slope_damping: Float[Array, " series"]
    slope_scale: Float[Array, " series"]
    availability_curvature: Float[Array, " series"]
    floor: Float[Array, " series"]
    sigma: Float[Array, " series"]
    noise_loading: Float[Array, " series"]
    weekly: Float[Array, " series 7"]
    effects: Float[Array, " series features"]


_LINKS = {"identity": np.asarray, "log": np.log, "logit": special.logit}


def _unconstrained_normal(
    prior: stats.distributions.rv_frozen,
    link: Literal["identity", "log", "logit"],
    match: Literal["interval", "upper"] = "interval",
) -> tuple[float, float]:
    """Mean and scale of a Normal that stands in for ``prior`` after the ``link``.

    The Normal has the median of ``prior`` on the scale where the model samples
    the coordinate. With ``match="interval"`` it has the width of its central
    90% interval; with ``match="upper"`` it has its 95% quantile.
    """
    low, median, high = _LINKS[link](prior.ppf([0.05, 0.5, 0.95]))
    width = (high - low) / 2 if match == "interval" else high - median
    return float(median), float(width / _NORMAL_95)


def base_prior(log_scale: tuple[float, float] | None = None) -> Prior:
    r"""Return the priors of the example as independent Normals in unconstrained space.

    Each coordinate gets a Normal with the median of the example's prior on
    the unconstrained scale. For the Normal and LogNormal priors that Normal is
    the prior itself. For the two Beta priors it has the width of their central
    90% interval on the logit scale. For the two HalfNormal priors it has their
    95% quantile on the log scale: the logarithm of a HalfNormal has a long
    lower tail, and a Normal with the width of its 90% interval would put the
    95% quantile of the noise about twice too high. The initial slope, fixed at
    zero in the example, gets $\text{Normal}(0, 0.05)$; the weekly coordinates
    $\text{Normal}(0, 0.2)$ and the regression coefficients
    $\text{Normal}(0, 0.5)$.

    Parameters
    ----------
    log_scale
        Mean and standard deviation of the log scale of a new series. ``None``
        gives the prior of a series with a known scale.

    Returns
    -------
    Prior
        A prior with a diagonal covariance.
    """
    marginals = {
        "level": _unconstrained_normal(stats.norm(1.0, 0.5), "identity"),
        "slope": _unconstrained_normal(stats.norm(0.0, 0.05), "identity"),
        "log_drift_scale": _unconstrained_normal(stats.lognorm(s=1.0, scale=np.exp(-3.0)), "log"),
        "logit_slope_damping": _unconstrained_normal(stats.beta(8.0, 2.0), "logit"),
        "log_slope_scale": _unconstrained_normal(stats.lognorm(s=1.0, scale=np.exp(-4.0)), "log"),
        "log_availability_curvature": _unconstrained_normal(
            stats.lognorm(s=0.5, scale=np.exp(1.0)), "log"
        ),
        "logit_floor": _unconstrained_normal(stats.beta(2.0, 18.0), "logit"),
        "log_sigma": _unconstrained_normal(stats.halfnorm(scale=0.5), "log", "upper"),
        "log_noise_loading": _unconstrained_normal(stats.halfnorm(scale=0.2), "log", "upper"),
    }
    marginals |= {f"weekly_{d}": (0.0, 0.2) for d in range(DAYS_PER_WEEK - 1)}
    marginals |= {f"effect_{name}": (0.0, 0.5) for name in FEATURES}
    ordered = [marginals[name] for name in COORDINATES]
    if log_scale is not None:
        ordered = [log_scale, *ordered]
    loc, scale = np.asarray(ordered, dtype=np.float32).T
    return Prior(loc=loc, scale_tril=np.diag(scale))


def _coordinate(u: Float[Array, " *batch dim"], name: str) -> Float[Array, " *batch"]:
    """Return the coordinate of ``u`` with the given name in `COORDINATES`."""
    return u[..., COORDINATES.index(name)]


def unpack(
    u: Float[Array, " *batch dim"], scale: Float[Array | np.ndarray, " *batch"] | None = None
) -> SeriesParameters:
    """Map the unconstrained vector of each series to its named parameters.

    Parameters
    ----------
    u
        The vectors in `COORDINATES` order, preceded by the log scale when
        ``scale`` is ``None``.
    scale
        The known scale of each series, or ``None`` to read it from ``u``.

    Returns
    -------
    SeriesParameters
        The parameters on their constrained scales.
    """
    if scale is None:
        scale, u = jnp.exp(u[..., 0]), u[..., 1:]
    weekly = COORDINATES.index("weekly_0")
    effects = COORDINATES.index(f"effect_{FEATURES[0]}")
    return SeriesParameters(
        scale=jnp.asarray(scale),
        level=_coordinate(u, "level"),
        slope=_coordinate(u, "slope"),
        drift_scale=_POSITIVE(_coordinate(u, "log_drift_scale")),
        slope_damping=_UNIT_INTERVAL(_coordinate(u, "logit_slope_damping")),
        slope_scale=_POSITIVE(_coordinate(u, "log_slope_scale")),
        availability_curvature=_POSITIVE(_coordinate(u, "log_availability_curvature")),
        floor=_UNIT_INTERVAL(_coordinate(u, "logit_floor")),
        sigma=_POSITIVE(_coordinate(u, "log_sigma")),
        noise_loading=_POSITIVE(_coordinate(u, "log_noise_loading")),
        weekly=jnp.asarray(_ZERO_SUM(u[..., weekly : weekly + DAYS_PER_WEEK - 1])),
        effects=u[..., effects : effects + len(FEATURES)],
    )


def end_of_window(
    u: Float[np.ndarray, " *batch series dim"],
    level: Float[np.ndarray, " *batch time series"],
    slope: Float[np.ndarray, " *batch time series"],
) -> Float[np.ndarray, " *batch series dim"]:
    """Move the state coordinates of ``u`` to the last day of a window.

    The result holds the level and the slope of the last day of the paths in
    place of the state before the window. It is the ``u`` of a window that
    starts on the next day, so the model continues the series from it.

    Parameters
    ----------
    u
        Vectors with the log scale first, shape ``(..., series, dim)``.
    level, slope
        The paths of the window, shape ``(..., time, series)``.

    Returns
    -------
    numpy.ndarray
        ``u`` with its state coordinates replaced, same shape.
    """
    state = np.stack([level[..., -1, :], slope[..., -1, :]], axis=-1)
    log_scale, static = u[..., :1], u[..., 1 + len(STATE) :]
    return np.concatenate([log_scale, state, static], axis=-1)


def availability_factor(
    availability: Float[Array, " ..."],
    curvature: Float[Array, " ..."],
    floor: Float[Array, " ..."],
) -> Float[Array, " ..."]:
    r"""Share of the demand that is sold at a given availability.

    The floored, normalized saturating curve of the example:
    $\rho + (1 - \rho) (1 - e^{-b a}) / (1 - e^{-b})$. It equals the floor
    $\rho$ at zero availability and one at full availability.

    Parameters
    ----------
    availability
        Sales-weighted availability in ``[0, 1]``. The three arguments broadcast.
    curvature
        The saturation rate $b$.
    floor
        The factor at zero availability.

    Returns
    -------
    Array
        The factor, in ``[floor, 1]``.
    """
    saturation = jnp.expm1(-curvature * availability) / jnp.expm1(-curvature)
    return floor + (1.0 - floor) * saturation


def _slope_transition(
    carry: Float[Array, " series"],
    _: None,
    *,
    damping: Float[Array, " series"],
    scale: Float[Array, " series"],
) -> dist.Distribution:
    """Distribution of the next slope given the current one (damped AR(1))."""
    return dist.Normal(damping * carry, scale)


def panel_model(
    covariates: Float[Array, " inputs duration series"],
    data: Float[Array, " t_obs series"] | None = None,
    *,
    prior: Prior,
    scale: Float[Array | np.ndarray, " series"] | None = None,
) -> None:
    """Sample the panel model over one window.

    Bind ``prior`` and ``scale`` with `functools.partial` to get the
    ``(covariates, data=None)`` callable that the ``numpyro_forecast`` drivers
    and NumPyro's ``SVI`` and ``Predictive`` take.

    Parameters
    ----------
    covariates
        The model inputs in `src.data.INPUTS` order, shape
        ``(input, duration, series)``. Days after the data are forecast.
    data
        Sales in sale units, shape ``(t_obs, series)``. ``None`` draws the
        window from the prior.
    prior
        The prior of ``u``.
    scale
        The known scale of each series in sale units, or ``None`` when the log
        scale is the first coordinate of ``u``.
    """
    h = Horizon.from_data(covariates, data)
    centered = numpyro.sample("centered_drift", dist.Uniform(0.0, 1.0))
    with numpyro.plate("series", covariates.shape[-1], dim=-1):
        population = dist.MultivariateNormal(prior.loc, scale_tril=prior.scale_tril)
        theta = unpack(jnp.asarray(numpyro.sample("u", population)), scale)
        drift = innovations(
            h,
            "drift",
            dist.Normal(0.0, theta.drift_scale),
            reparam=LocScaleReparam(centered=centered),
        )
    slope = markov_series(
        h,
        "slope",
        theta.slope,
        partial(_slope_transition, damping=theta.slope_damping, scale=theta.slope_scale),
    )
    # (duration, series): the level of each day, after that day's drift and slope
    level = theta.level + jnp.cumsum(drift, axis=-2) + jnp.cumsum(slope, axis=-2)
    numpyro.deterministic("level", level)

    n_features = len(FEATURES)
    availability = covariates[0]
    features = covariates[1 : 1 + n_features]
    weekdays = covariates[1 + n_features : 1 + n_features + len(WEEKDAYS)]
    offset = jnp.einsum("ctn,nc->tn", features, theta.effects)
    offset = offset + jnp.einsum("dtn,nd->tn", weekdays, theta.weekly)
    factor = availability_factor(availability, theta.availability_curvature, theta.floor)
    noise = factor * (theta.sigma + theta.noise_loading * jax.nn.softplus(level)) + BASAL_NOISE
    predict(
        h, partial(dist.Normal, scale=theta.scale * noise), theta.scale * factor * (level + offset)
    )


def simulate(
    rng_key: Array,
    covariates: Float[Array | np.ndarray, " inputs duration series"],
    *,
    prior: Prior | None = None,
    u: Float[Array | np.ndarray, " draws series dim"] | None = None,
    num_draws: int = 1,
) -> dict[str, Array]:
    """Draw windows of sales from the model with NumPyro's ``Predictive``.

    With ``prior``, ``u`` is drawn from it: this is a prior predictive draw.
    With ``u``, the windows continue from the given parameters and state: this
    is the forecast of a series whose ``u`` was inferred elsewhere.

    Parameters
    ----------
    rng_key
        The random key.
    covariates
        The model inputs of the window, shape ``(input, duration, series)``.
    prior
        The prior to draw ``u`` from, with the log scale as its first
        coordinate.
    u
        Values of ``u``, shape ``(draws, series, dim)``.
    num_draws
        Number of draws from ``prior``.

    Returns
    -------
    dict
        The sites of the model with a leading draw axis: ``"u"``
        ``(draws, series, dim)``, and ``"obs"``, ``"level"`` and ``"slope"``
        ``(draws, duration, series)``.

    Raises
    ------
    ValueError
        Unless exactly one of ``prior`` and ``u`` is given.
    """
    if (prior is None) == (u is None):
        msg = "pass either the prior to draw u from, or u"
        raise ValueError(msg)
    if prior is not None:
        model = partial(panel_model, prior=prior)
        predictive = Predictive(model, num_samples=num_draws, parallel=True)
    else:
        given = jnp.asarray(u)
        dim = given.shape[-1]
        unused = Prior(loc=np.zeros(dim, np.float32), scale_tril=np.eye(dim, dtype=np.float32))
        model = partial(panel_model, prior=unused)
        predictive = Predictive(model, posterior_samples={"u": given}, parallel=True)
    draws = predictive(rng_key, jnp.asarray(covariates))
    return {"u": draws["u"] if u is None else jnp.asarray(u)} | {
        name: draws[name] for name in ("obs", "level", "slope")
    }
