"""Names of the columns, sites, coordinates, methods and downloads of the package.

The pattern is that of ``numpyro_forecast.names``: each name is a ``Final``
string attribute of a plain class, never a ``StrEnum`` member, because NumPyro
keeps the member itself as the site name in the trace. ``ty`` reports a typo
such as ``Column.DSS`` as ``unresolved-attribute``. The ordered tuples built
from the names follow the classes.

The values never change: ``scripts/run.py`` writes them to the tables in
``results/``, and the notebook and ``check_numbers.py`` read them there.
Package code imports these constants instead of spelling the literals. The
tests spell the stored values on purpose, to pin them. This module imports
nothing from the package, so every module can import it without a cycle.

What stays a literal: an option of a ``Literal`` hint (``"planned"``,
``"fitted"``, ``"not worse"``), a helper column of one module and a name
another library owns. The fields of the pandera models in `src.schemas` spell
the columns too, so a new column goes in both files. A numeric setting stays in
the module that uses it, except `DAYS_PER_WEEK` and `QUANTILES`, from which
names are built.
"""

from typing import Final


class DataLocation:
    """Where the FreshRetailNet-50K file lives on the Hugging Face Hub.

    Attributes
    ----------
    REPO_ID
        The dataset repository.
    FILENAME
        The parquet file of the training split inside ``REPO_ID``.
    REVISION
        The commit of ``REPO_ID`` the study uses.
    """

    REPO_ID: Final = "Dingdong-Inc/FreshRetailNet-50K"
    FILENAME: Final = "data/train.parquet"
    REVISION: Final = "c374e85975c82816c495acfa904cc55ab14a47d3"


class ChronosLocation:
    """Where the Chronos-2 weights live on the Hugging Face Hub.

    Attributes
    ----------
    REPO_ID
        The repository of the weights.
    REVISION
        The commit of ``REPO_ID`` the study uses.
    """

    REPO_ID: Final = "amazon/chronos-2"
    REVISION: Final = "29ec3766d36d6f73f0696f85560a422f50e8498c"


class RawColumn:
    """Columns of the raw file that the panel renames or turns into a feature.

    The raw columns that keep their name in the panel are in `Column` and `Input`.

    Attributes
    ----------
    DT
        The date, as a string.
    SALE_AMOUNT
        The sales of the day.
    HOURS_SALE
        The hourly sales, a list of 24 values.
    HOURS_STOCK_STATUS
        The hourly stockout indicators, a list of 24 values.
    DISCOUNT
        The price ratio (one is no discount).
    """

    DT: Final = "dt"
    SALE_AMOUNT: Final = "sale_amount"
    HOURS_SALE: Final = "hours_sale"
    HOURS_STOCK_STATUS: Final = "hours_stock_status"
    DISCOUNT: Final = "discount"


class Column:
    """Columns of the panel and of the forecast frames, next to the inputs and the quantiles.

    Attributes
    ----------
    UNIQUE_ID, DS, Y
        The series label, the day and the sales, under the Nixtla names.
    STORE_ID, PRODUCT_ID
        The store and the product of a series.
    SPLIT
        The set a series belongs to, see `Split`.
    METHOD
        The label of the method that made a forecast, see `Method`.
    """

    UNIQUE_ID: Final = "unique_id"
    DS: Final = "ds"
    Y: Final = "y"
    STORE_ID: Final = "store_id"
    PRODUCT_ID: Final = "product_id"
    SPLIT: Final = "split"
    METHOD: Final = "method"


class Split:
    """Values of the column ``Column.SPLIT``.

    Attributes
    ----------
    WARM
        The series the population prior is learned from.
    COLD
        The series that play the new listings.
    """

    WARM: Final = "warm"
    COLD: Final = "cold"


class Input:
    """Panel columns the model reads as inputs, see `INPUTS` for the order.

    Attributes
    ----------
    AVAILABILITY
        The sales-weighted in-stock share of the day.
    DISCOUNT_MAGNITUDE
        The depth of the discount.
    ACTIVITY_FLAG, HOLIDAY_FLAG
        The promotion and holiday indicators.
    POST_LAUNCH
        The indicator of the days from the panel-wide launch step on.
    """

    AVAILABILITY: Final = "availability"
    DISCOUNT_MAGNITUDE: Final = "discount_magnitude"
    ACTIVITY_FLAG: Final = "activity_flag"
    HOLIDAY_FLAG: Final = "holiday_flag"
    POST_LAUNCH: Final = "post_launch"


class Score:
    """Columns that `src.evaluation.score_forecasts()` adds, where each one is defined."""

    CRPS: Final = "crps"
    COVERED: Final = "covered"
    BELOW: Final = "below"
    ABOVE: Final = "above"
    LOWER_AT_ZERO: Final = "lower_at_zero"
    ZERO_WIDTH: Final = "zero_width"
    PIT: Final = "pit"
    PIT_TIES: Final = "pit_ties"


class Method:
    """Labels of the benchmark forecasters in the column ``Column.METHOD``.

    Attributes
    ----------
    NAIVE, HISTORIC_AVERAGE, AUTO_ETS, AUTO_THETA, SEASONAL_NAIVE
        The local statsforecast models.
    LIGHTGBM
        The pooled LightGBM quantile models.
    CHRONOS
        Chronos-2 on the sales alone.
    CHRONOS_COVARIATES
        Chronos-2 with the inputs.
    CHRONOS_REPEATED
        Cross-learning Chronos-2 when the warm series get their last inputs again.
    CHRONOS_AHEAD
        Cross-learning Chronos-2 when the warm series get their inputs ahead.
    POPULATION
        The sales of the warm series on the same weekday.
    """

    NAIVE: Final = "Naive"
    HISTORIC_AVERAGE: Final = "HistoricAverage"
    AUTO_ETS: Final = "AutoETS"
    AUTO_THETA: Final = "AutoTheta"
    SEASONAL_NAIVE: Final = "SeasonalNaive"
    LIGHTGBM: Final = "LightGBM"
    CHRONOS: Final = "Chronos-2"
    CHRONOS_COVARIATES: Final = "Chronos-2 + covariates"
    CHRONOS_REPEATED: Final = "Chronos-2 + covariates + cross-learning, last inputs repeated"
    CHRONOS_AHEAD: Final = "Chronos-2 + covariates + cross-learning, inputs ahead"
    POPULATION: Final = "population"


class Site:
    """NumPyro sites of `src.model.panel_model()`, which are the keys of its draws.

    Attributes
    ----------
    U
        The unconstrained parameters of each series.
    CENTERED_DRIFT
        The centering of the drift.
    DRIFT
        The daily noise of the level.
    SLOPE, LEVEL
        The paths of the state.
    OBS
        The sales. ``numpyro_forecast.predict`` registers this site, as its
        ``names.Site.OBS``.
    """

    U: Final = "u"
    CENTERED_DRIFT: Final = "centered_drift"
    DRIFT: Final = "drift"
    SLOPE: Final = "slope"
    LEVEL: Final = "level"
    OBS: Final = "obs"


class Plate:
    """NumPyro plates of `src.model.panel_model()`.

    Attributes
    ----------
    SERIES
        The series of the panel.
    """

    SERIES: Final = "series"


class Coordinate:
    """Coordinates of the vector ``u`` of a series, see `COORDINATES` for the order.

    ``LEVEL`` and ``SLOPE`` have the values of the sites by convention: they are
    the state on the day before the window, and the sites are the paths over it.

    Attributes
    ----------
    LOG_SCALE
        The extra first coordinate for a series with an unknown scale.
    LEVEL, SLOPE
        The state of the day before the window.
    LOG_DRIFT_SCALE, LOGIT_SLOPE_DAMPING, LOG_SLOPE_SCALE
        The dynamics of the level.
    LOG_AVAILABILITY_CURVATURE, LOGIT_FLOOR
        The availability factor.
    LOG_SIGMA, LOG_NOISE_LOADING
        The noise scale.
    """

    LOG_SCALE: Final = "log_scale"
    LEVEL: Final = "level"
    SLOPE: Final = "slope"
    LOG_DRIFT_SCALE: Final = "log_drift_scale"
    LOGIT_SLOPE_DAMPING: Final = "logit_slope_damping"
    LOG_SLOPE_SCALE: Final = "log_slope_scale"
    LOG_AVAILABILITY_CURVATURE: Final = "log_availability_curvature"
    LOGIT_FLOOR: Final = "logit_floor"
    LOG_SIGMA: Final = "log_sigma"
    LOG_NOISE_LOADING: Final = "log_noise_loading"


class TrainingSet:
    """Keys of the simulated set of `src.amortizer.simulate_training_set()`.

    Attributes
    ----------
    THETA
        The targets of the network, in `TARGETS` order.
    CONTEXT
        The padded context windows.
    OBSERVED
        The mask of the observed rows of ``CONTEXT``.
    K
        The context length of each window.
    """

    THETA: Final = "theta"
    CONTEXT: Final = "context"
    OBSERVED: Final = "observed"
    K: Final = "k"


DAYS_PER_WEEK: Final = 7
"""Length of the weekly profile."""

FEATURES: Final = (
    Input.DISCOUNT_MAGNITUDE,
    Input.ACTIVITY_FLAG,
    Input.HOLIDAY_FLAG,
    Input.POST_LAUNCH,
)
"""The regression features of the model, in the order of the model inputs."""

WEEKDAYS: Final = tuple(f"weekday_{d}" for d in range(DAYS_PER_WEEK))
"""The weekday indicator inputs, Monday first."""

INPUTS: Final = (Input.AVAILABILITY, *FEATURES, *WEEKDAYS)
"""The model inputs: availability, the features and the weekday indicators."""

COVARIATES: Final = (Input.AVAILABILITY, *FEATURES)
"""The inputs of a forecast day that a covariate-aware benchmark reads."""

QUANTILES: Final = tuple(round(0.05 * i, 2) for i in range(1, 20))
"""The 19 quantile levels every forecast is reduced to: 0.05, 0.10, ..., 0.95."""

QUANTILE_COLUMNS: Final = tuple(f"q{round(100 * q):02d}" for q in QUANTILES)
"""The forecast columns of the quantile levels: ``q05``, ``q10``, ..., ``q95``."""

STATE: Final = (Coordinate.LEVEL, Coordinate.SLOPE)
"""The state coordinates of ``u``: level and slope of the day before the window."""

DYNAMICS: Final = (
    Coordinate.LOG_DRIFT_SCALE,
    Coordinate.LOGIT_SLOPE_DAMPING,
    Coordinate.LOG_SLOPE_SCALE,
)
"""The coordinates of ``u`` that set how the level moves."""

WEEKLY_COORDINATES: Final = tuple(f"weekly_{d}" for d in range(DAYS_PER_WEEK - 1))
"""The coordinates of ``u`` that hold the weekly profile, which sums to zero."""

EFFECT_COORDINATES: Final = tuple(f"effect_{name}" for name in FEATURES)
"""The coordinates of ``u`` that hold the regression coefficients, in `FEATURES` order."""

COORDINATES: Final = (
    *STATE,
    *DYNAMICS,
    Coordinate.LOG_AVAILABILITY_CURVATURE,
    Coordinate.LOGIT_FLOOR,
    Coordinate.LOG_SIGMA,
    Coordinate.LOG_NOISE_LOADING,
    *WEEKLY_COORDINATES,
    *EFFECT_COORDINATES,
)
"""The coordinates of ``u`` for a series with a known scale."""

TARGETS: Final = (Coordinate.LOG_SCALE, *COORDINATES)
"""The coordinates of the network's target vector, in order."""

DYNAMICS_INDEX: Final = [COORDINATES.index(name) for name in DYNAMICS]
"""The positions of `DYNAMICS` in `COORDINATES`."""

DYNAMICS_INDEX_AFTER_SCALE: Final = [1 + index for index in DYNAMICS_INDEX]
"""The same positions in a vector with the log scale first."""
