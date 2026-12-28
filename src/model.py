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
availability $a$. Each part is a function that can be called on its own:
`local_level()` samples $\ell$, `linear_effect()` gives $\gamma$ and the
regression, `availability_factor()` is $f$ and `noise_scale()` is the scale over
$m_s$. `panel_model()` samples ``u`` and puts them together.

Three things differ from the example, so that the same function serves a warm
panel, a new series and a forecast that continues from a known state:

- The parameters of a series are one vector ``u`` in unconstrained space with a
  multivariate Normal prior, `MultivariateNormalPrior`. The prior is an
  argument: the base prior of `base_prior()` for the warm panel, a population
  prior for a new series.
- ``u`` starts with the state $(\ell, \delta)$ of the day before the first day
  of the window. Given ``u`` the days of the window do not depend on earlier
  days, so a call on the forecast window alone continues a series.
- The likelihood is in sale units. A warm series passes its scale $m_s$; a new
  series has $\log m_s$ as the first coordinate of ``u``.

The weekly profile multiplies the weekday indicators of the inputs, so a window
can start on any weekday.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.typing import ArrayLike
from jaxtyping import Array, Float, PRNGKeyArray
from numpyro.distributions import constraints
from numpyro.distributions.transforms import ZeroSumTransform, biject_to
from numpyro.infer import Predictive
from numpyro.infer.reparam import LocScaleReparam
from numpyro_forecast import Horizon, innovations, markov_series, predict
from scipy import special, stats

from src.names import (
    COORDINATES,
    DAYS_PER_WEEK,
    EFFECT_COORDINATES,
    FEATURES,
    STATE,
    WEEKDAYS,
    WEEKLY_COORDINATES,
    Coordinate,
    Plate,
    Site,
)
from src.types import Link, Match, MultivariateNormalPrior, SeriesParameters

BASAL_NOISE = 0.02
"""Constant part of the noise scale on the scaled axis (see the example for why)."""

POSITIVE = biject_to(constraints.positive)
"""The map from the real line to the positive numbers."""

UNIT_INTERVAL = biject_to(constraints.unit_interval)
"""The map from the real line to the unit interval."""

ZERO_SUM = ZeroSumTransform(transform_ndims=1)
"""The map from the weekly coordinates to a weekly profile that sums to zero."""

NORMAL_95 = stats.norm.ppf(0.95)
"""The 95% quantile of a standard Normal."""

LINKS = {"identity": np.asarray, "log": np.log, "logit": special.logit}
"""The function of each `Link`."""


def unconstrained_normal(
    prior: stats.distributions.rv_frozen,
    link: Link,
    match: Match = "interval",
) -> tuple[float, float]:
    """Mean and scale of a Normal that stands in for ``prior`` after the ``link``.

    The Normal has the median of ``prior`` on the scale where the model samples
    the coordinate. With ``match="interval"`` it has the width of its central
    90% interval; with ``match="upper"`` it has its 95% quantile.

    Parameters
    ----------
    prior
        A prior of the example, as a frozen ``scipy.stats`` distribution.
    link
        The map to the scale where the model samples the coordinate: a key of `LINKS`.
    match
        What the Normal shares with ``prior`` besides the median.

    Returns
    -------
    tuple
        The mean and the standard deviation of the Normal.
    """
    low, median, high = LINKS[link](prior.ppf([0.05, 0.5, 0.95]))
    width = (high - low) / 2 if match == "interval" else high - median
    return float(median), float(width / NORMAL_95)


def base_prior(log_scale: tuple[float, float] | None = None) -> MultivariateNormalPrior:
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
    MultivariateNormalPrior
        A prior with a diagonal covariance.
    """
    marginals = {
        Coordinate.LEVEL: unconstrained_normal(stats.norm(1.0, 0.5), "identity"),
        Coordinate.SLOPE: unconstrained_normal(stats.norm(0.0, 0.05), "identity"),
        Coordinate.LOG_DRIFT_SCALE: unconstrained_normal(
            stats.lognorm(s=1.0, scale=np.exp(-3.0)), "log"
        ),
        Coordinate.LOGIT_SLOPE_DAMPING: unconstrained_normal(stats.beta(8.0, 2.0), "logit"),
        Coordinate.LOG_SLOPE_SCALE: unconstrained_normal(
            stats.lognorm(s=1.0, scale=np.exp(-4.0)), "log"
        ),
        Coordinate.LOG_AVAILABILITY_CURVATURE: unconstrained_normal(
            stats.lognorm(s=0.5, scale=np.exp(1.0)), "log"
        ),
        Coordinate.LOGIT_FLOOR: unconstrained_normal(stats.beta(2.0, 18.0), "logit"),
        Coordinate.LOG_SIGMA: unconstrained_normal(stats.halfnorm(scale=0.5), "log", "upper"),
        Coordinate.LOG_NOISE_LOADING: unconstrained_normal(
            stats.halfnorm(scale=0.2), "log", "upper"
        ),
    }
    marginals |= {name: (0.0, 0.2) for name in WEEKLY_COORDINATES}
    marginals |= {name: (0.0, 0.5) for name in EFFECT_COORDINATES}
    ordered = [marginals[name] for name in COORDINATES]
    if log_scale is not None:
        ordered = [log_scale, *ordered]
    loc, scale = np.asarray(ordered, dtype=np.float32).T
    return MultivariateNormalPrior(loc=loc, scale_tril=np.diag(scale))


def select_coordinate(u: Float[Array, " *batch dim"], name: str) -> Float[Array, " *batch"]:
    """Return the coordinate of ``u`` with the given name.

    Parameters
    ----------
    u
        Vectors in `COORDINATES` order, without the log scale.
    name
        A name of `COORDINATES`.

    Returns
    -------
    Array
        The coordinate of each vector, with the batch shape of ``u``.
    """
    return u[..., COORDINATES.index(name)]


def unpack_series_parameters(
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
    weekly = COORDINATES.index(WEEKLY_COORDINATES[0])
    effects = COORDINATES.index(EFFECT_COORDINATES[0])
    return SeriesParameters(
        scale=jnp.asarray(scale),
        level=select_coordinate(u, Coordinate.LEVEL),
        slope=select_coordinate(u, Coordinate.SLOPE),
        drift_scale=POSITIVE(select_coordinate(u, Coordinate.LOG_DRIFT_SCALE)),
        slope_damping=UNIT_INTERVAL(select_coordinate(u, Coordinate.LOGIT_SLOPE_DAMPING)),
        slope_scale=POSITIVE(select_coordinate(u, Coordinate.LOG_SLOPE_SCALE)),
        availability_curvature=POSITIVE(
            select_coordinate(u, Coordinate.LOG_AVAILABILITY_CURVATURE)
        ),
        floor=UNIT_INTERVAL(select_coordinate(u, Coordinate.LOGIT_FLOOR)),
        sigma=POSITIVE(select_coordinate(u, Coordinate.LOG_SIGMA)),
        noise_loading=POSITIVE(select_coordinate(u, Coordinate.LOG_NOISE_LOADING)),
        weekly=jnp.asarray(ZERO_SUM(u[..., weekly : weekly + DAYS_PER_WEEK - 1])),
        effects=u[..., effects : effects + len(FEATURES)],
    )


def move_state_to_window_end(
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


def linear_effect(
    inputs: Float[Array, " inputs duration series"],
    coefficients: Float[Array, " series inputs"],
) -> Float[Array, " duration series"]:
    """Sum of the inputs of each day times the coefficients of the series.

    With the weekday indicators and the weekly profile it is the value of the
    profile on that weekday.

    Parameters
    ----------
    inputs
        One layer per input, shape ``(input, duration, series)``.
    coefficients
        One row per series, shape ``(series, input)``.

    Returns
    -------
    Array
        The effect on the scaled axis, shape ``(duration, series)``.
    """
    return jnp.einsum("ctn,nc->tn", inputs, coefficients)


def noise_scale(
    level: Float[Array, " ..."],
    factor: Float[Array, " ..."],
    sigma: Float[Array, " ..."],
    loading: Float[Array, " ..."],
) -> Float[Array, " ..."]:
    r"""Return the standard deviation of the sales on the scaled axis.

    It is $f (\sigma + \lambda \, \text{softplus}(\ell)) + 0.02$: the noise grows
    with the level and with the factor, and it is `BASAL_NOISE` at a factor of zero.

    Parameters
    ----------
    level
        The level $\ell$. The four arguments broadcast.
    factor
        The availability factor $f$ (see `availability_factor()`).
    sigma
        The part of the noise that does not depend on the level.
    loading
        The noise $\lambda$ per unit of level.

    Returns
    -------
    Array
        The scale, at least `BASAL_NOISE`.
    """
    return factor * (sigma + loading * jax.nn.softplus(level)) + BASAL_NOISE


def slope_transition(
    carry: Float[Array, " series"],
    _: None,
    *,
    damping: Float[Array, " series"],
    scale: Float[Array, " series"],
) -> dist.Distribution:
    """Distribution of the next slope given the current one (damped AR(1)).

    Parameters
    ----------
    carry
        The slope of the current day.
    _
        The row of exogenous inputs that ``markov_series`` passes. There is none.
    damping
        The share of the slope that is left after a day.
    scale
        The standard deviation of the daily change of the slope.

    Returns
    -------
    numpyro.distributions.Distribution
        A Normal with one batch entry per series.
    """
    return dist.Normal(damping * carry, scale)


def local_level(
    h: Horizon, theta: SeriesParameters, centered: Float[Array, ""]
) -> Float[Array, " duration series"]:
    """Sample the drift and the slope of each day and sum them to the level.

    Parameters
    ----------
    h
        The horizon of the model call.
    theta
        The parameters of the series. It reads the state of the day before the
        window and the dynamics.
    centered
        The centering of the drift, between 0 (decentered) and 1 (centered). It
        changes the geometry of the posterior and not the model.

    Returns
    -------
    Array
        The level of each day, after that day's drift and slope, shape
        ``(duration, series)``.
    """
    with numpyro.plate(Plate.SERIES, theta.level.shape[-1], dim=-1):
        drift = innovations(
            h,
            Site.DRIFT,
            dist.Normal(0.0, theta.drift_scale),
            reparam=LocScaleReparam(centered=centered),
        )
    slope = markov_series(
        h,
        Site.SLOPE,
        theta.slope,
        partial(slope_transition, damping=theta.slope_damping, scale=theta.slope_scale),
    )
    return theta.level + jnp.cumsum(drift, axis=-2) + jnp.cumsum(slope, axis=-2)


def panel_model(
    covariates: Float[Array, " inputs duration series"],
    data: Float[Array, " t_obs series"] | None = None,
    *,
    prior: MultivariateNormalPrior,
    scale: Float[Array | np.ndarray, " series"] | None = None,
) -> None:
    """Sample the panel model over one window.

    Bind ``prior`` and ``scale`` with `functools.partial` to get the
    ``(covariates, data=None)`` callable that the ``numpyro_forecast`` drivers
    and NumPyro's ``SVI`` and ``Predictive`` take.

    Parameters
    ----------
    covariates
        The model inputs in `src.names.INPUTS` order, shape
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
    # Sampled before ``u``: the order of the sites fixes the draws of a given random key.
    centered = jnp.asarray(numpyro.sample(Site.CENTERED_DRIFT, dist.Uniform(0.0, 1.0)))
    with numpyro.plate(Plate.SERIES, covariates.shape[-1], dim=-1):
        population = dist.MultivariateNormal(prior.loc, scale_tril=prior.scale_tril)
        theta = unpack_series_parameters(jnp.asarray(numpyro.sample(Site.U, population)), scale)
    level = local_level(h, theta, centered)
    numpyro.deterministic(Site.LEVEL, level)

    n_features = len(FEATURES)
    availability = covariates[0]
    features = covariates[1 : 1 + n_features]
    weekdays = covariates[1 + n_features : 1 + n_features + len(WEEKDAYS)]
    offset = linear_effect(features, theta.effects) + linear_effect(weekdays, theta.weekly)
    factor = availability_factor(availability, theta.availability_curvature, theta.floor)
    noise = noise_scale(level, factor, theta.sigma, theta.noise_loading)
    predict(
        h, partial(dist.Normal, scale=theta.scale * noise), theta.scale * factor * (level + offset)
    )


def simulate_panel(
    rng_key: PRNGKeyArray,
    covariates: Float[ArrayLike, " inputs duration series"],
    *,
    prior: MultivariateNormalPrior | None = None,
    u: Float[ArrayLike, " draws series dim"] | None = None,
    num_draws: int = 1,
) -> dict[str, Float[Array, " draws ..."]]:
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
        unused = MultivariateNormalPrior(
            loc=np.zeros(dim, np.float32), scale_tril=np.eye(dim, dtype=np.float32)
        )
        model = partial(panel_model, prior=unused)
        predictive = Predictive(model, posterior_samples={Site.U: given}, parallel=True)
    draws = predictive(rng_key, jnp.asarray(covariates))
    return {Site.U: draws[Site.U] if u is None else jnp.asarray(u)} | {
        name: draws[name] for name in (Site.OBS, Site.LEVEL, Site.SLOPE)
    }
