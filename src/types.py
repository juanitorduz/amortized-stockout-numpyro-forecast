"""Type aliases and containers of the package.

The aliases come first, then the ``NamedTuple`` containers in the order in
which the study uses them. This module imports nothing from the package, so
every module can import it without a cycle.
"""

from collections.abc import Mapping
from datetime import date
from typing import Any, Literal, NamedTuple

import numpy as np
from jaxtyping import Array, Float

Posterior = Mapping[str, Float[np.ndarray, " ..."]]
"""The arrays of an SVI fit by name: the draws of each site, with the draw axis first.

The stored warm fit also holds ``log_scale``, one value per series.
"""

Information = Literal["planned", "realized"]
"""What a method knows about the availability of the forecast days.

``"realized"`` is the recorded availability. ``"planned"`` replaces it by the
mean availability of the series over the last `src.data.PLAN_WINDOW` days of its
context window (`src.data.inputs_ahead()`).
"""

Link = Literal["identity", "log", "logit"]
"""The map from the scale of a prior of the example to the scale of a coordinate of ``u``."""

Match = Literal["interval", "upper"]
"""What the Normal of a coordinate shares with a prior of the example, besides the median.

``"interval"`` is the width of the central 90% interval and ``"upper"`` the 95%
quantile.
"""

Dynamics = Literal["fitted", "base"]
"""How `src.inference.population_prior()` treats the dynamics coordinates."""

Verdict = Literal["better", "not worse", "worse", "undecided"]
"""The outcome of comparing a method with a reference (see `src.evaluation.comparison_verdict()`)."""


class PanelArrays(NamedTuple):
    """Dense arrays of a panel, series in ``unique_id`` order and days in ``ds`` order.

    Attributes
    ----------
    sales
        Daily sales in sale units, shape ``(time, series)``. NaN where the
        panel hides them.
    inputs
        The model inputs in `src.names.INPUTS` order, shape ``(input, time, series)``.
    unique_id
        The series labels, length ``series``.
    ds
        The dates, length ``time``.
    """

    sales: Float[np.ndarray, " time series"]
    inputs: Float[np.ndarray, " input time series"]
    unique_id: list[str]
    ds: list[date]


class MultivariateNormalPrior(NamedTuple):
    """A multivariate Normal prior of ``u`` in unconstrained space.

    Attributes
    ----------
    loc
        The mean, in the order of `src.names.COORDINATES` (preceded by
        `src.names.Coordinate.LOG_SCALE` when the scale is unknown).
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
        The regression coefficients in `src.names.FEATURES` order, shape ``(series, 4)``.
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


class PanelFit(NamedTuple):
    """The result of one SVI fit.

    Attributes
    ----------
    posterior
        Draws of every site of the model: ``"u"`` ``(draws, series, dim)`` and
        the paths ``"level"``, ``"slope"`` and ``"drift"``
        ``(draws, time, series)`` among them.
    losses
        The negative ELBO of each step.
    seconds
        Wall time of the optimization, compilation included.
    """

    posterior: Posterior
    losses: Float[np.ndarray, " steps"]
    seconds: float


class Windows(NamedTuple):
    """Simulated series: parameters, the context window and the days after it.

    Attributes
    ----------
    theta
        The targets in `src.names.TARGETS` order, shape ``(series, dim)``: the
        log scale, the state on the last context day and the static coordinates.
    sales
        The simulated sales of the context window, shape ``(k, series)``.
    future
        The simulated sales of the days after the context, shape
        ``(horizon, series)``; ``horizon`` is zero when the inputs end with
        the context.
    """

    theta: Float[np.ndarray, " series dim"]
    sales: Float[np.ndarray, " k series"]
    future: Float[np.ndarray, " horizon series"]


class LightGBMFit(NamedTuple):
    """The LightGBM quantile models of one context length and information set.

    Attributes
    ----------
    forecaster
        The fitted ``mlforecast.MLForecast``.
    context_days
        Number of context days the sales features were built for.
    """

    forecaster: Any
    context_days: int


class Comparison(NamedTuple):
    """A paired difference of mean scores between a method and a reference.

    Attributes
    ----------
    difference
        Mean score of the method minus mean score of the reference. Negative
        favors the method.
    low, high
        The bounds of the bootstrap interval of ``difference``.
    reference
        Mean score of the reference.
    """

    difference: float
    low: float
    high: float
    reference: float
