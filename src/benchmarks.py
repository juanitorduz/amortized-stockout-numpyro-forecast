r"""Benchmark forecasters: Nixtla models, LightGBM and Chronos-2 as quantile forecasts.

Every function reads windows in the `src.schemas.PanelSchema` layout and returns
the quantile frame of `src.schemas.ForecastSchema`: one row per method, series
and forecast day with the 19 levels of `src.names.QUANTILES`. The forecasts are
clipped at zero and the quantiles of a row are sorted, so they do not cross.

- `statsforecast_quantiles()`: local models of
  [statsforecast](https://nixtlaverse.nixtla.io/statsforecast), fitted on the
  context window of each series.
- `fit_lightgbm()` and `lightgbm_quantiles()`: one pooled LightGBM quantile
  model per level and forecast day through
  [mlforecast](https://nixtlaverse.nixtla.io/mlforecast), trained on the warm
  series once and used for every set of inputs ahead. `lightgbm_training_rows()`
  builds its training rows and `lightgbm_crossed_share()` measures what the
  sorting of the quantiles repairs.
- `chronos_quantiles()`: [Chronos-2](https://github.com/amazon-science/chronos-forecasting)
  without training, with or without the inputs and the warm series.
- `population_quantiles()`: the sales of the warm series on the same weekday, a
  reference that reads no sales of the forecast series.

The benchmark libraries are imported inside the functions that use them.
LightGBM and torch must not be loaded in one process on macOS, so
`fit_lightgbm()` and `chronos_quantiles()` run in separate processes.
"""

import os
from itertools import pairwise
from typing import Any, cast

import numpy as np
import polars as pl

from src.data import PLAN_WINDOW
from src.names import (
    COVARIATES,
    DAYS_PER_WEEK,
    QUANTILE_COLUMNS,
    QUANTILES,
    ChronosLocation,
    Column,
    Input,
    Method,
)
from src.schemas import ForecastSchema
from src.types import Information, LightGBMFit

LEVELS = tuple(range(10, 100, 10))
"""The central interval levels (in percent) whose bounds are the quantile levels."""

MAX_LAG = 7
"""Longest sales lag of the LightGBM features."""

MAX_ROLLING_WINDOW = 28
"""Longest window of the rolling mean of the LightGBM features."""

HALF = 0.5
"""The quantile level of the median, which the point forecast stands for."""

MIN_CONTEXT = 3
"""Fewest context days of ``Naive`` and ``HistoricAverage``."""

MIN_CONTEXT_FITTED = 7
"""Fewest context days of ``AutoETS`` and ``AutoTheta``."""

MIN_CONTEXT_SEASONAL = 14
"""Fewest context days of a model with a weekly season."""


def empty_forecast() -> pl.DataFrame:
    """Return a forecast without rows, for a window from which a method cannot forecast.

    Returns
    -------
    polars.DataFrame
        The columns and dtypes of `src.schemas.ForecastSchema` and no rows, so
        it can be stacked with any forecast.
    """
    schema = {Column.UNIQUE_ID: pl.String, Column.DS: pl.Date, Column.METHOD: pl.String}
    return pl.DataFrame(schema={**schema, **dict.fromkeys(QUANTILE_COLUMNS, pl.Float64)})


def check_sales_ahead_are_hidden(ahead: pl.DataFrame) -> None:
    """Check that the inputs of the forecast days come without the sales of those days.

    Parameters
    ----------
    ahead
        The inputs of the forecast days (`src.data.inputs_ahead`).

    Raises
    ------
    ValueError
        If one row of ``ahead`` holds sales.
    """
    if ahead[Column.Y].null_count() != ahead.height:
        msg = "ahead must not hold sales: pass the frame of src.data.inputs_ahead"
        raise ValueError(msg)


def check_ahead_covers_warm_series(train: pl.DataFrame, ahead: pl.DataFrame) -> None:
    """Check that the inputs ahead cover the warm series and no other series.

    Parameters
    ----------
    train
        The history of the warm series.
    ahead
        The inputs of the forecast days of the warm series.

    Raises
    ------
    ValueError
        If a series is in one of the two frames only.
    """
    if set(train[Column.UNIQUE_ID].unique()) != set(ahead[Column.UNIQUE_ID].unique()):
        msg = "the inputs ahead of the warm series must cover the series of train, and no other"
        raise ValueError(msg)


def clip_and_sort_quantiles(frame: pl.DataFrame, method: str) -> pl.DataFrame:
    """Clip the quantile columns at zero, sort them within each row and label the method.

    Parameters
    ----------
    frame
        One row per series and forecast day, with ``unique_id``, ``ds`` and the
        `src.names.QUANTILE_COLUMNS` as a model returned them.
    method
        The label of the method.

    Returns
    -------
    polars.DataFrame
        The rows of ``frame`` in their order, with the columns of
        `src.schemas.ForecastSchema`.
    """
    clipped = [pl.col(name).cast(pl.Float64).clip(lower_bound=0.0) for name in QUANTILE_COLUMNS]
    ordered = pl.concat_list(clipped).list.sort()
    return frame.select(
        Column.UNIQUE_ID,
        pl.col(Column.DS).cast(pl.Date),
        pl.lit(method).alias(Column.METHOD),
        *[ordered.list.get(i).alias(name) for i, name in enumerate(QUANTILE_COLUMNS)],
    )


def sort_and_validate_forecast(frame: pl.DataFrame) -> pl.DataFrame:
    """Sort a forecast by method, series and day and validate it.

    Parameters
    ----------
    frame
        A forecast with the columns of `src.schemas.ForecastSchema`.

    Returns
    -------
    polars.DataFrame
        The sorted forecast.

    Raises
    ------
    pandera.errors.SchemaError
        If the forecast breaks the schema, for example with quantiles that cross.
    """
    return ForecastSchema.validate(frame.sort(Column.METHOD, Column.UNIQUE_ID, Column.DS))


def statsforecast_interval_column(model: str, quantile: float) -> str:
    """Name the statsforecast column that holds a quantile level.

    The lower bound of the central interval of level ``L`` percent is the
    quantile ``(1 - L / 100) / 2``, the upper bound is ``(1 + L / 100) / 2``,
    and the point forecast stands for the median.

    Parameters
    ----------
    model
        The name of the model, which is the column of its point forecast.
    quantile
        A level of `src.names.QUANTILES`.

    Returns
    -------
    str
        The column name, for example ``"Naive-lo-90"`` for the 5% quantile.
    """
    if quantile == HALF:
        return model
    side = "lo" if quantile < HALF else "hi"
    return f"{model}-{side}-{round(abs(200 * quantile - 100))}"


def statsforecast_models(k: int) -> dict[str, Any]:
    """Return the statsforecast models that give a predictive distribution from ``k`` days.

    Parameters
    ----------
    k
        Number of context days.

    Returns
    -------
    dict
        The models by name, as `statsforecast_quantiles()` lists them. The
        season of ``AutoETS`` and ``AutoTheta`` is a week from 14 days on, and
        they have none before. The dictionary is empty for ``k < 3``.
    """
    from statsforecast.models import AutoETS, AutoTheta, HistoricAverage, Naive, SeasonalNaive

    models: dict[str, Any] = {}
    if k >= MIN_CONTEXT:
        models[Method.NAIVE] = Naive(alias=Method.NAIVE)
        models[Method.HISTORIC_AVERAGE] = HistoricAverage(alias=Method.HISTORIC_AVERAGE)
    if k >= MIN_CONTEXT_FITTED:
        season_length = DAYS_PER_WEEK if k >= MIN_CONTEXT_SEASONAL else 1
        models[Method.AUTO_ETS] = AutoETS(season_length=season_length, alias=Method.AUTO_ETS)
        models[Method.AUTO_THETA] = AutoTheta(season_length=season_length, alias=Method.AUTO_THETA)
    if k >= MIN_CONTEXT_SEASONAL:
        models[Method.SEASONAL_NAIVE] = SeasonalNaive(
            season_length=DAYS_PER_WEEK, alias=Method.SEASONAL_NAIVE
        )
    return models


def statsforecast_quantiles(
    context: pl.DataFrame, horizon: int, *, n_jobs: int = 1
) -> pl.DataFrame:
    """Forecast each series with local statsforecast models fitted on its context window.

    The models depend on the number of context days ``k``, because the others
    raise or return intervals of zero width on short windows. The set is fixed
    per ``k``, so a comparison between context lengths or forecast origins
    never loses a model without a trace:

    - ``k >= 3``: ``Naive`` and ``HistoricAverage``;
    - ``k >= 7``: also ``AutoETS`` and ``AutoTheta``, without a season when
      ``k < 14`` and with a weekly season from ``k = 14`` on;
    - ``k >= 14``: also ``SeasonalNaive`` with a weekly season.

    Each model is called alone, with the central intervals of 10% to 90%. The
    interval bounds are the quantiles: the lower bound of the level ``L``
    percent is the quantile ``(1 - L / 100) / 2`` and the upper bound is
    ``(1 + L / 100) / 2``. The point forecast is used as the median.

    Parameters
    ----------
    context
        The context windows (`src.data.context_window`): the same ``k`` days
        for every series.
    horizon
        Number of forecast days.
    n_jobs
        Number of statsforecast processes; ``-1`` uses every core. More than
        one process needs a calling script with a ``__main__`` guard.

    Returns
    -------
    polars.DataFrame
        The forecasts in the `src.schemas.ForecastSchema` layout, ``method`` being
        the model name. The frame is empty for ``k < 3``. A single series can
        still get an interval of zero width (three equal sales, for one):
        `src.evaluation.score_forecasts` marks those rows.

    Raises
    ------
    ValueError
        If the forecast of a model holds a missing value, or if its 90%
        interval has zero width on every row.
    """
    from statsforecast import StatsForecast

    history = context.select(Column.UNIQUE_ID, Column.DS, Column.Y)
    frames = [empty_forecast()]
    for name, model in statsforecast_models(context[Column.DS].n_unique()).items():
        forecaster = StatsForecast(models=[model], freq="1d", n_jobs=n_jobs)
        raw = cast("pl.DataFrame", forecaster.forecast(df=history, h=horizon, level=list(LEVELS)))
        quantiles = raw.select(
            Column.UNIQUE_ID,
            Column.DS,
            *[
                pl.col(statsforecast_interval_column(name, quantile)).alias(column)
                for quantile, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
            ],
        )
        values = pl.col(QUANTILE_COLUMNS)
        missing = quantiles.filter(pl.any_horizontal(values.is_null() | values.is_nan()))
        days = context[Column.DS].n_unique()
        if missing.height > 0:
            series = missing[Column.UNIQUE_ID].unique().sort().head(3).to_list()
            msg = (
                f"{name} returned {missing.height} forecast rows with a missing value "
                f"from {days} context days (first series: {series})"
            )
            raise ValueError(msg)
        if not (quantiles[QUANTILE_COLUMNS[-1]] > quantiles[QUANTILE_COLUMNS[0]]).any():
            msg = f"{name} returned no interval with a width from {days} context days"
            raise ValueError(msg)
        frames.append(clip_and_sort_quantiles(quantiles, name))
    return sort_and_validate_forecast(pl.concat(frames))


def add_input_leads_and_lags(
    frame: pl.DataFrame, horizon: int, k: int, plan_days: int | None = None
) -> pl.DataFrame:
    """Give each row the inputs of the days from its own on, and the availability before it.

    The column ``<input>_lead<j>`` of the row of day ``t`` is the input of day
    ``t + j`` of the same series, for ``j`` below ``horizon``. It is null where
    that day is not in ``frame``.

    With ``plan_days`` every availability lead of the row of day ``t`` is the
    mean availability of the ``plan_days`` days before ``t``: what a forecast
    made on day ``t`` reads under planned availability
    (`src.data.inputs_ahead`).

    The availability of the context enters as its sales do in `fit_lightgbm()`:
    ``availability_lag<i>`` is the availability of day ``t - i`` for ``i`` up
    to ``min(k, MAX_LAG)``, and ``availability_mean`` is its mean over the
    ``min(k, MAX_ROLLING_WINDOW)`` days before ``t``, or over the days there
    are. Both are null where no day before ``t`` is in ``frame``.

    Parameters
    ----------
    frame
        One row per series and day in the `src.schemas.PanelSchema` layout.
    horizon
        Number of lead columns per input.
    k
        Number of context days.
    plan_days
        Number of days of the planned availability. ``None`` keeps the
        availability of each day as its lead.

    Returns
    -------
    polars.DataFrame
        One row per row of ``frame``, sorted by series and day, with
        ``unique_id``, ``ds``, ``y``, the leads and the columns of the past
        availability.
    """
    availability = pl.col(Input.AVAILABILITY)
    leads = {
        f"{name}_lead{j}": pl.col(name).shift(-j).over(Column.UNIQUE_ID)
        for j in range(horizon)
        for name in COVARIATES
    }
    if plan_days is not None:
        plan = availability.shift(1).rolling_mean(plan_days, min_samples=1)
        leads |= {f"availability_lead{j}": plan.over(Column.UNIQUE_ID) for j in range(horizon)}
    lags = {
        f"availability_lag{i}": availability.shift(i).over(Column.UNIQUE_ID)
        for i in range(1, min(k, MAX_LAG) + 1)
    }
    mean = availability.shift(1).rolling_mean(min(k, MAX_ROLLING_WINDOW), min_samples=1)
    return frame.sort(Column.UNIQUE_ID, Column.DS).select(
        Column.UNIQUE_ID,
        Column.DS,
        Column.Y,
        **leads,
        **lags,
        availability_mean=mean.over(Column.UNIQUE_ID),
    )


def lightgbm_training_rows(
    train: pl.DataFrame, ahead: pl.DataFrame, *, k: int, information: Information
) -> pl.DataFrame:
    """Build the training rows of `fit_lightgbm()`: the sales and the inputs a forecast reads.

    The row of day ``t`` of a warm series holds its sales and, in the lead
    columns ``<input>_lead<j>``, the availability and the four regression
    features of the days ``t`` to ``t + horizon - 1``. A forecast is served
    every one of these inputs, so the rows of the last days before the origin
    read the inputs of the forecast days from ``ahead``. ``ahead`` holds no
    sales, and its rows are cut again once the leads are built, so no sales of
    a forecast day enter a model.

    The availability leads are what a forecast made on day ``t`` would read.
    Under ``"realized"`` that is the recorded availability of the days ``t``
    to ``t + horizon - 1``. Under ``"planned"`` it is the mean availability of
    the ``min(k, PLAN_WINDOW)`` days before ``t``, the plan of
    `src.data.inputs_ahead`; the availability of ``ahead`` is then not read.

    A forecast is also served the context window, so the row holds the
    availability of the days before ``t`` in the columns
    ``availability_lag<i>`` and ``availability_mean``, built for a context of
    ``k`` days as the sales features of `fit_lightgbm()` are.

    Parameters
    ----------
    train
        The warm series, every day before the forecast origin.
    ahead
        The inputs of the forecast days of the same series
        (`src.data.inputs_ahead`). The horizon is its number of dates.
    k
        Number of context days of the series to forecast.
    information
        The information set of the forecasts the model will make.

    Returns
    -------
    polars.DataFrame
        One row per warm series and day before the origin, with the columns
        ``unique_id``, ``ds``, ``y``, the lead columns and the availability of
        the context. No lead is null, except the planned availability of the
        first day of a series. The availability of the context is null on the
        first days of a series, where its sales features are null too.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales, does not cover the series of ``train``, or
        starts on or before the last day of ``train``.
    """
    check_sales_ahead_are_hidden(ahead)
    check_ahead_covers_warm_series(train, ahead)
    origin = ahead.select(pl.col(Column.DS).min()).item()
    if train.select(pl.col(Column.DS).max()).item() >= origin:
        msg = "train must end before the first day of ahead"
        raise ValueError(msg)
    columns = [Column.UNIQUE_ID, Column.DS, Column.Y, *COVARIATES]
    days = pl.concat([train.select(columns), ahead.select(columns)])
    plan_days = min(k, PLAN_WINDOW) if information == "planned" else None
    return add_input_leads_and_lags(days, ahead[Column.DS].n_unique(), k, plan_days).filter(
        pl.col(Column.DS) < origin
    )


def fit_lightgbm(
    train: pl.DataFrame,
    ahead: pl.DataFrame,
    *,
    k: int,
    information: Information,
    n_estimators: int = 100,
    n_jobs: int = 4,
    seed: int = 0,
) -> LightGBMFit | None:
    """Fit LightGBM quantile models on the warm series through mlforecast.

    The forecast is direct: one model per quantile level and forecast day
    (``max_horizon``), 19 times 14 or 266 models in the study, all on one
    feature row per series and day. The row of day ``t`` holds

    - the sales of the ``min(k, 7)`` days before ``t`` and their mean over the
      ``min(k, 28)`` days before ``t``, so a context of ``k`` days fills every
      sales feature. Early in a warm series the mean is taken over the days
      there are, so the long window does not remove training rows;
    - the availability of the same days, in the same two forms;
    - the weekday of ``t``;
    - the availability and the four regression features of the days ``t`` to
      ``t + horizon - 1`` (the lead columns of `lightgbm_training_rows()`).

    The model of forecast day ``j`` learns the sales of day ``t + j`` from that
    row, and of the availability leads it reads only the one of day ``t + j``.
    A first version read all of them and none of the context: it then took the
    stock of the other forecast days as a signal about the demand, and a full
    shelf on every forecast day lowered its forecast for most series.
    mlforecast serves every model the same feature row, so the model of day
    ``j`` is fitted with the availability leads of the other days held
    constant, and a tree never splits on a constant column.

    Every hyperparameter of LightGBM except ``n_estimators`` is the default of
    the library (31 leaves, learning rate 0.1, at least 20 rows per leaf). The
    study tunes none of them, and it does not tune the model under test either.
    The 19 levels are fitted one by one, so the quantiles of a row can cross:
    `lightgbm_quantiles()` sorts them and `lightgbm_crossed_share()` counts the
    rows this changes.

    Parameters
    ----------
    train
        The warm series, every day before the forecast origin.
    ahead
        The inputs of the forecast days of the same series
        (`src.data.inputs_ahead`). The horizon is its number of dates.
    k
        Number of context days of the series to forecast.
    information
        The information set of the forecasts the model will make.
    n_estimators
        Number of trees of each model.
    n_jobs
        Number of LightGBM threads; ``-1`` uses every core.
    seed
        Seed of LightGBM.

    Returns
    -------
    LightGBMFit or None
        The fitted models. ``None`` for ``k = 0``: mlforecast forecasts a new
        series from rows of that series and cannot forecast one without rows.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales or does not cover the series of ``train``.
    """
    if k == 0:
        return None
    from lightgbm import LGBMRegressor
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from sklearn.base import clone

    models: dict[str, Any] = {
        column: LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
        )
        for quantile, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
    }
    window = RollingMean(window_size=min(k, MAX_ROLLING_WINDOW), min_samples=1)
    rolling_mean: dict[int, list[Any]] = {1: [window]}
    forecaster: Any = MLForecast(
        models=models,
        freq="1d",
        lags=list(range(1, min(k, MAX_LAG) + 1)),
        lag_transforms=rolling_mean,
        date_features=["weekday"],
    )
    rows = lightgbm_training_rows(train, ahead, k=k, information=information)
    horizon = ahead[Column.DS].n_unique()
    features, sales = forecaster.preprocess(
        rows, static_features=[], max_horizon=horizon, return_X_y=True
    )
    leads = [f"availability_lead{day}" for day in range(horizon)]
    forecaster.models_ = {column: [] for column in models}
    for day, lead in enumerate(leads):
        known = ~np.isnan(sales[:, day])
        own_day = features.with_columns(
            pl.lit(0.0).alias(other) for other in leads if other != lead
        ).filter(known)
        for column, model in models.items():
            forecaster.models_[column].append(clone(model).fit(own_day, sales[known, day]))
    return LightGBMFit(forecaster=forecaster, context_days=k)


def lightgbm_raw_quantiles(
    model: LightGBMFit, context: pl.DataFrame, ahead: pl.DataFrame
) -> pl.DataFrame:
    """Predict the quantile columns as the models give them: neither clipped nor sorted.

    Parameters
    ----------
    model
        The fitted model of `fit_lightgbm()`.
    context
        The context windows of the series to forecast, ending the day before
        the origin.
    ahead
        The inputs of the forecast days of the same series
        (`src.data.inputs_ahead`).

    Returns
    -------
    polars.DataFrame
        One row per series and forecast day with ``unique_id``, ``ds`` and the
        `src.names.QUANTILE_COLUMNS`.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales, or if the number of context days or of
        forecast days differs from the one the model was fitted for.
    """
    check_sales_ahead_are_hidden(ahead)
    k, horizon = context[Column.DS].n_unique(), ahead[Column.DS].n_unique()
    fitted = (model.context_days, model.forecaster.ts.max_horizon)
    if (k, horizon) != fitted:
        msg = (
            f"the model was fitted for {fitted[0]} context days and {fitted[1]} forecast days, "
            f"got {k} and {horizon}"
        )
        raise ValueError(msg)
    origin = ahead.select(pl.col(Column.DS).min()).item()
    cold = add_input_leads_and_lags(pl.concat([context, ahead]), horizon, k)
    return model.forecaster.predict(
        h=horizon,
        new_df=cold.filter(pl.col(Column.DS) < origin),
        X_df=cold.filter(pl.col(Column.DS) == origin).drop(Column.Y),
    )


def lightgbm_quantiles(
    model: LightGBMFit | None, context: pl.DataFrame, ahead: pl.DataFrame
) -> pl.DataFrame:
    """Forecast with the LightGBM quantile models of `fit_lightgbm()`.

    mlforecast builds one feature row per series, the row of the forecast
    origin: the sales features and the availability of the context come from
    ``context`` and the lead columns from ``ahead``. Each fitted model of a
    quantile level and forecast day predicts from that row.

    Parameters
    ----------
    model
        The fitted model of `fit_lightgbm()`, or ``None``.
    context
        The context windows of the series to forecast: the same ``k`` days for
        every series, ending the day before the origin.
    ahead
        The inputs of the forecast days of the same series
        (`src.data.inputs_ahead`).

    Returns
    -------
    polars.DataFrame
        The forecasts in the `src.schemas.ForecastSchema` layout with the method
        ``"LightGBM"``. The frame is empty if ``model`` is ``None`` or
        ``context`` has no rows.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales, or if the number of context days or of
        forecast days differs from the one the model was fitted for.
    """
    check_sales_ahead_are_hidden(ahead)
    if model is None or context.height == 0:
        return empty_forecast()
    return sort_and_validate_forecast(
        clip_and_sort_quantiles(lightgbm_raw_quantiles(model, context, ahead), Method.LIGHTGBM)
    )


def lightgbm_crossed_share(
    model: LightGBMFit, context: pl.DataFrame, ahead: pl.DataFrame
) -> float:
    """Measure how often the quantiles of the LightGBM models cross before they are sorted.

    Parameters
    ----------
    model
        The fitted model of `fit_lightgbm()`.
    context
        The context windows of the series to forecast, as in
        `lightgbm_quantiles()`.
    ahead
        The inputs of the forecast days of the same series.

    Returns
    -------
    float
        The share of forecast rows (series and day) in which a quantile of a
        higher level lies below one of a lower level. Sorting changes these
        rows and no other, and it can only lower their pinball loss.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales, or if the number of context days or of
        forecast days differs from the one the model was fitted for.
    """
    raw = lightgbm_raw_quantiles(model, context, ahead)
    crossed = pl.any_horizontal(
        [pl.col(low) > pl.col(high) for low, high in pairwise(QUANTILE_COLUMNS)]
    )
    return float(raw.select(crossed.mean()).item())


def load_chronos() -> Any:
    """Load the Chronos-2 pipeline at `ChronosLocation.REVISION`.

    Returns
    -------
    chronos.Chronos2Pipeline
        The pipeline, on CUDA where it is available, else on MPS, else on the CPU.

    Raises
    ------
    RuntimeError
        If JAX is set to run on CUDA (``JAX_PLATFORMS``) and torch sees no
        GPU: the forecasts of a whole panel would run on the CPU unnoticed.
    """
    import torch
    from chronos import Chronos2Pipeline

    if torch.cuda.is_available():
        device = "cuda"
    elif os.environ.get("JAX_PLATFORMS", "").startswith("cuda"):
        msg = "JAX is set to run on CUDA, and torch sees no GPU for Chronos-2"
        raise RuntimeError(msg)
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return Chronos2Pipeline.from_pretrained(
        ChronosLocation.REPO_ID, revision=ChronosLocation.REVISION, device_map=device
    )


def interleave_cold_and_warm_series(cold: pl.DataFrame, warm: pl.DataFrame) -> pl.DataFrame:
    """Stack two sets of series with the series of the first spread evenly among the second.

    Chronos-2 fills its batches in the order of the series and shares
    information within a batch only. Spreading the cold series puts warm series
    in every batch that holds a cold one.

    Parameters
    ----------
    cold
        The rows of the series to spread.
    warm
        The rows of the other series, with the same columns.

    Returns
    -------
    polars.DataFrame
        The rows of both frames. The rows of a series are adjacent and in the
        order of their days.
    """
    position = (pl.col(Column.UNIQUE_ID).rank("dense") - 1) / pl.col(Column.UNIQUE_ID).n_unique()
    blocks = [
        frame.with_columns(position.alias("position"), pl.lit(block).alias("block"))
        for block, frame in enumerate((cold, warm))
    ]
    return pl.concat(blocks).sort("position", "block", Column.DS).drop("position", "block")


def chronos_quantiles(
    context: pl.DataFrame,
    ahead: pl.DataFrame,
    *,
    pipeline: Any,
    covariates: bool,
    train: pl.DataFrame | None = None,
    train_ahead: pl.DataFrame | None = None,
    batch_size: int = 100,
) -> pl.DataFrame:
    """Forecast with Chronos-2, without training.

    There are four variants:

    - ``covariates=False``: the model reads the sales of the context window
      only. Method ``"Chronos-2"``.
    - ``covariates=True``: the availability and the four regression features
      are covariates, known in the context window and on the forecast days.
      Method ``"Chronos-2 + covariates"``.
    - ``covariates=True`` and ``train``: the warm series, with their sales and
      inputs before the origin, enter the same call with cross-learning, so
      the model shares information across the series of a batch. The cold
      series are spread evenly among the warm ones, so every batch that holds
      a cold series also holds warm series. Only the forecasts of the series
      of ``context`` are returned.

    Chronos-2 requires the future covariates of every series of a call, so the
    cross-learning variant comes in two forms, which differ in the future
    covariates of the warm series:

    - without ``train_ahead`` they are the values of the last day of
      ``train``, repeated over the horizon. These are not the inputs of the
      forecast days: every warm series carries the weekday effects, the
      holiday flag and the availability of one day for the whole horizon.
      Method `Method.CHRONOS_REPEATED`;
    - with ``train_ahead`` they are that frame, the inputs of the forecast
      days of the warm series under the information set of the forecast.
      Method `Method.CHRONOS_AHEAD`.

    Parameters
    ----------
    context
        The context windows of the series to forecast: the same ``k`` days for
        every series, ending the day before the origin.
    ahead
        The inputs of the forecast days of the same series
        (`src.data.inputs_ahead`). The horizon is its number of dates.
    pipeline
        The pipeline of `load_chronos()`, or an object with its ``predict_df``
        method.
    covariates
        Whether the model reads the inputs.
    train
        The warm series, every day before the forecast origin. Requires
        ``covariates=True``.
    train_ahead
        The inputs of the forecast days of the series of ``train``
        (`src.data.inputs_ahead`), on the dates of ``ahead``. Requires
        ``train``.
    batch_size
        Number of time series per batch, where every covariate counts as one
        series. With cross-learning the forecasts depend on it.

    Returns
    -------
    polars.DataFrame
        The forecasts in the `src.schemas.ForecastSchema` layout. The frame is
        empty for ``k = 0``.

    Raises
    ------
    ValueError
        If ``ahead`` or ``train_ahead`` holds sales, if ``train`` is given
        with ``covariates=False``, if ``train_ahead`` is given without
        ``train``, or if it does not cover the series of ``train`` on the
        dates of ``ahead``.
    """
    check_sales_ahead_are_hidden(ahead)
    if train is not None and not covariates:
        msg = "train requires covariates=True"
        raise ValueError(msg)
    if train_ahead is not None and train is None:
        msg = "train_ahead requires train"
        raise ValueError(msg)
    if context.height == 0:
        return empty_forecast()
    columns = COVARIATES if covariates else ()
    past = context.select(Column.UNIQUE_ID, Column.DS, Column.Y, *columns)
    future = ahead.select(Column.UNIQUE_ID, Column.DS, *columns)
    method = Method.CHRONOS_COVARIATES if covariates else Method.CHRONOS
    if train is not None:
        origin = ahead.select(pl.col(Column.DS).min()).item()
        warm = train.filter(pl.col(Column.DS) < origin).sort(Column.UNIQUE_ID, Column.DS)
        if train_ahead is None:
            last_inputs = warm.group_by(Column.UNIQUE_ID, maintain_order=True).last()
            warm_future = last_inputs.select(Column.UNIQUE_ID, *columns).join(
                ahead.select(pl.col(Column.DS).unique()), how="cross"
            )
            method = Method.CHRONOS_REPEATED
        else:
            check_sales_ahead_are_hidden(train_ahead)
            check_ahead_covers_warm_series(warm, train_ahead)
            if not train_ahead[Column.DS].unique().sort().equals(ahead[Column.DS].unique().sort()):
                msg = "train_ahead must hold the dates of ahead"
                raise ValueError(msg)
            warm_future = train_ahead
            method = Method.CHRONOS_AHEAD
        past = interleave_cold_and_warm_series(past, warm.select(past.columns))
        future = pl.concat([future, warm_future.select(future.columns)])
    raw = pipeline.predict_df(
        past.to_pandas(),
        future_df=future.to_pandas() if covariates else None,
        prediction_length=ahead[Column.DS].n_unique(),
        quantile_levels=list(QUANTILES),
        id_column=Column.UNIQUE_ID,
        timestamp_column=Column.DS,
        target=Column.Y,
        cross_learning=train is not None,
        batch_size=batch_size,
        freq="D",
    )
    forecast = pl.from_pandas(raw).join(
        context.select(Column.UNIQUE_ID).unique(), on=Column.UNIQUE_ID
    )
    renamed = forecast.rename(dict(zip(map(str, QUANTILES), QUANTILE_COLUMNS, strict=True)))
    return sort_and_validate_forecast(clip_and_sort_quantiles(renamed, method))


def population_quantiles(
    train: pl.DataFrame, ahead: pl.DataFrame, *, weeks: int = 4
) -> pl.DataFrame:
    """Forecast every series with the recent sales of the warm series on the same weekday.

    The forecast of a date is the 19 empirical quantiles of the sales of
    ``train`` on the same weekday over the last ``weeks`` weeks before the
    forecast origin, pooled over series. It reads no sales of the forecast
    series, so every series gets the same forecast.

    Parameters
    ----------
    train
        The warm series, every day before the forecast origin.
    ahead
        The inputs of the forecast days (`src.data.inputs_ahead`). Only its
        series and dates are read.
    weeks
        Number of weeks before the origin whose sales are pooled.

    Returns
    -------
    polars.DataFrame
        The forecasts in the `src.schemas.ForecastSchema` layout with the method
        ``"population"``.

    Raises
    ------
    ValueError
        If ``ahead`` holds sales.
    """
    check_sales_ahead_are_hidden(ahead)
    origin = pl.lit(ahead.select(pl.col(Column.DS).min()).item())
    weekday = pl.col(Column.DS).dt.weekday().alias("weekday")
    recent = train.filter(
        pl.col(Column.DS) < origin, pl.col(Column.DS) >= origin - pl.duration(weeks=weeks)
    )
    by_weekday = recent.group_by(weekday).agg(
        pl.col(Column.Y).quantile(quantile, interpolation="linear").alias(column)
        for quantile, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
    )
    forecast = ahead.select(Column.UNIQUE_ID, Column.DS, weekday).join(by_weekday, on="weekday")
    return sort_and_validate_forecast(clip_and_sort_quantiles(forecast, Method.POPULATION))
