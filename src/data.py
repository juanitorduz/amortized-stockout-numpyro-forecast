r"""FreshRetailNet-50K: download, validation, features, the panel and its windows.

The data preparation follows the
[fresh retail stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html)
of ``numpyro_forecast``: the sales-weighted availability, the cleaned discount
depth, the launch indicator and the top series by sales. Three things are added
for the cold-start study:

- [pandera](https://pandera.readthedocs.io) schemas for the raw file, the panel
  and the quantile forecasts that every method returns;
- a split of the series into a **warm** set (the population prior is learned
  from it) and a **cold** set (the series that play the new listings);
- the windows of a cold-start forecast: the **context** (the last ``k`` days
  before the forecast origin) and the **forecast window**, with the inputs of
  the days ahead under one of two information sets.

The panel is a long polars frame with the Nixtla column names (``unique_id``,
``ds``, ``y``), so the benchmark libraries read it as is. `to_arrays()` turns it
into the dense arrays the NumPyro model reads: sales as ``(time, series)`` and
the model inputs as ``(input, time, series)``.
"""

from datetime import date, timedelta
from itertools import pairwise
from typing import Literal, NamedTuple

import numpy as np
import pandera.polars as pa
import polars as pl
from huggingface_hub import hf_hub_download
from jaxtyping import Float

REPO_ID = "Dingdong-Inc/FreshRetailNet-50K"
"""The Hugging Face dataset repository."""

FILENAME = "data/train.parquet"
"""The parquet file of the training split inside `REPO_ID`."""

REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"
"""The commit of `REPO_ID` the study uses."""

PLAN_WINDOW = 7
"""Number of most recent days whose mean availability is the planned availability."""

HOURS_PER_DAY = 24
"""Length of the hourly sales and stockout lists of one day."""

DAYS_PER_WEEK = 7
"""Length of the weekly profile."""

LAUNCH_DATE = date(2024, 4, 27)
"""First day of the panel-wide launch step (see the fresh retail stockout example)."""

FEATURES = ("discount_magnitude", "activity_flag", "holiday_flag", "post_launch")
"""The regression features of the model, in the order of the model inputs."""

WEEKDAYS = tuple(f"weekday_{d}" for d in range(DAYS_PER_WEEK))
"""The weekday indicator inputs, Monday first."""

INPUTS = ("availability", *FEATURES, *WEEKDAYS)
"""The model inputs: availability, the features and the weekday indicators."""

QUANTILES = tuple(round(0.05 * i, 2) for i in range(1, 20))
"""The 19 quantile levels every forecast is reduced to: 0.05, 0.10, ..., 0.95."""

QUANTILE_COLUMNS = tuple(f"q{round(100 * q):02d}" for q in QUANTILES)
"""The forecast columns of the quantile levels: ``q05``, ``q10``, ..., ``q95``."""

Information = Literal["planned", "realized"]
"""What a method knows about the availability of the forecast days.

``"realized"`` is the recorded availability. ``"planned"`` replaces it by the
mean availability of the series over the last `PLAN_WINDOW` days of its context
window (`inputs_ahead()`).
"""

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "store_id": pa.Column(pl.Int64),
        "product_id": pa.Column(pl.Int64),
        "dt": pa.Column(pl.String),
        "sale_amount": pa.Column(pl.Float64),
        "hours_sale": pa.Column(pl.List(pl.Float64)),
        "hours_stock_status": pa.Column(pl.List(pl.Int64)),
        "discount": pa.Column(pl.Float64),
        "holiday_flag": pa.Column(pl.Int32),
        "activity_flag": pa.Column(pl.Int32),
    }
)
"""The columns of the FreshRetailNet-50K training split that the study reads."""

PANEL_SCHEMA = pa.DataFrameSchema(
    {
        "unique_id": pa.Column(pl.String),
        "ds": pa.Column(pl.Date),
        "store_id": pa.Column(pl.Int64),
        "product_id": pa.Column(pl.Int64),
        "split": pa.Column(pl.String, pa.Check.isin(["warm", "cold"])),
        "y": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=True),
        "availability": pa.Column(pl.Float64, pa.Check.in_range(0.0, 1.0)),
        "discount_magnitude": pa.Column(pl.Float64, pa.Check.in_range(0.0, 1.0)),
        "activity_flag": pa.Column(pl.Float64, pa.Check.isin([0.0, 1.0])),
        "holiday_flag": pa.Column(pl.Float64, pa.Check.isin([0.0, 1.0])),
        "post_launch": pa.Column(pl.Float64, pa.Check.isin([0.0, 1.0])),
    },
    strict=True,
    unique=["unique_id", "ds"],
)
"""A panel or one of its windows: one row per series and day.

``y`` is null only where a window hides the sales (the forecast days handed to
a method).
"""

FORECAST_SCHEMA = pa.DataFrameSchema(
    {
        "unique_id": pa.Column(pl.String),
        "ds": pa.Column(pl.Date),
        "method": pa.Column(pl.String),
        **{name: pa.Column(pl.Float64, pa.Check.ge(0.0)) for name in QUANTILE_COLUMNS},
    },
    checks=pa.Check(
        lambda data: data.lazyframe.select(
            pl.all_horizontal(
                pl.col(low) <= pl.col(high) for low, high in pairwise(QUANTILE_COLUMNS)
            )
        ),
        error="quantile forecasts must not cross",
    ),
    strict=True,
    unique=["method", "unique_id", "ds"],
)
"""The quantile forecast every method returns: one row per method, series and day."""


class PanelArrays(NamedTuple):
    """Dense arrays of a panel, series in ``unique_id`` order and days in ``ds`` order.

    Attributes
    ----------
    sales
        Daily sales in sale units, shape ``(time, series)``. NaN where the
        panel hides them.
    inputs
        The model inputs in `INPUTS` order, shape ``(input, time, series)``.
    unique_id
        The series labels, length ``series``.
    ds
        The dates, length ``time``.
    """

    sales: Float[np.ndarray, " time series"]
    inputs: Float[np.ndarray, " input time series"]
    unique_id: list[str]
    ds: list[date]


def load_raw() -> pl.LazyFrame:
    """Download the training split (cached by ``huggingface_hub``) and scan it lazily.

    Returns
    -------
    polars.LazyFrame
        The raw frame, with its column names and dtypes checked against `RAW_SCHEMA`.
    """
    path = hf_hub_download(
        repo_id=REPO_ID, filename=FILENAME, repo_type="dataset", revision=REVISION
    )
    return RAW_SCHEMA.validate(pl.scan_parquet(path))


def hourly_sales_weights(raw: pl.LazyFrame) -> Float[np.ndarray, " hours"]:
    """Share of the total sales of ``raw`` that falls in each hour of the day.

    Parameters
    ----------
    raw
        Rows with the hourly sales list ``hours_sale``.

    Returns
    -------
    numpy.ndarray
        The 24 weights, which sum to one.
    """
    hours = [pl.col("hours_sale").list.get(h).sum().alias(str(h)) for h in range(HOURS_PER_DAY)]
    totals = raw.select(hours).collect().to_numpy()[0]
    return totals / totals.sum()


def sales_weighted_availability(weights: Float[np.ndarray, " hours"]) -> pl.Expr:
    """In-stock share of the day, each hour weighted by its share of sales.

    Parameters
    ----------
    weights
        The hourly weights of `hourly_sales_weights()`.

    Returns
    -------
    polars.Expr
        The expression ``availability``, in ``[0, 1]``.
    """
    in_stock = [
        (1 - pl.col("hours_stock_status").list.get(h)) * float(weights[h])
        for h in range(HOURS_PER_DAY)
    ]
    return pl.sum_horizontal(in_stock).clip(0.0, 1.0).alias("availability")


def discount_magnitude() -> pl.Expr:
    """Depth of the discount, with the placeholder days encoded as no discount.

    The raw column is the price ratio, so the depth is ``1 - discount``. Rows
    with ``discount == 0`` are unpriced placeholders, not giveaways, and map to
    zero; depths outside ``[0, 1]`` are clipped.

    Returns
    -------
    polars.Expr
        The expression ``discount_magnitude``.
    """
    return (
        pl.when(pl.col("discount") > 0)
        .then((1 - pl.col("discount")).clip(0.0, 1.0))
        .otherwise(0.0)
        .alias("discount_magnitude")
    )


def build_panel(
    raw: pl.LazyFrame, *, n_series: int, t_train: int, n_cold: int, seed: int
) -> pl.DataFrame:
    """Build the validated panel of the top series that sold before the origin.

    Only the first ``t_train`` days decide which series enter the panel and how
    the hours of the availability feature are weighted, so the forecast window
    decides neither. A series without sales over those days never enters: its
    scale would be zero. A seeded permutation of the series labels assigns
    ``n_cold`` of them to the cold set.

    Parameters
    ----------
    raw
        The raw frame of `load_raw()`.
    n_series
        Largest number of series to keep, ranked by total sales over the first
        ``t_train`` days. Fewer are kept when fewer series sold over those days.
    t_train
        Number of days before the forecast origin, counted from the first date.
    n_cold
        Number of series assigned to the cold set.
    seed
        Seed of the warm/cold assignment.

    Returns
    -------
    polars.DataFrame
        The panel over every date of ``raw``, in the `PANEL_SCHEMA` layout,
        sorted by ``unique_id`` and ``ds``.

    Raises
    ------
    ValueError
        If a series of the panel does not cover every date.
    """
    frame = raw.with_columns(pl.col("dt").str.to_date().alias("ds"))
    first_day = frame.select(pl.col("ds").min()).collect().item()
    train = frame.filter(pl.col("ds") < first_day + timedelta(days=t_train))
    top = (
        train.group_by("store_id", "product_id")
        .agg(pl.col("sale_amount").sum().alias("total_sales"))
        .filter(pl.col("total_sales") > 0)
        .sort("total_sales", "store_id", "product_id", descending=[True, False, False])
        .head(n_series)
        .select("store_id", "product_id")
    )
    panel = (
        frame.join(top, on=["store_id", "product_id"])
        .select(
            pl.concat_str(["store_id", "product_id"], separator="::").alias("unique_id"),
            "ds",
            "store_id",
            "product_id",
            pl.col("sale_amount").alias("y"),
            sales_weighted_availability(hourly_sales_weights(train)),
            discount_magnitude(),
            pl.col("activity_flag").cast(pl.Float64),
            pl.col("holiday_flag").cast(pl.Float64),
            (pl.col("ds") >= LAUNCH_DATE).cast(pl.Float64).alias("post_launch"),
        )
        .collect()
    )
    labels = panel["unique_id"].unique().sort().to_numpy()
    cold = np.random.default_rng(seed).permutation(labels)[:n_cold].tolist()
    split = pl.when(pl.col("unique_id").is_in(cold)).then(pl.lit("cold")).otherwise(pl.lit("warm"))
    panel = panel.with_columns(split.alias("split")).sort("unique_id", "ds")
    if panel.height != panel["unique_id"].n_unique() * panel["ds"].n_unique():
        msg = "every series of the panel must have one row per date"
        raise ValueError(msg)
    return PANEL_SCHEMA.validate(panel.select(list(PANEL_SCHEMA.columns)))


def context_window(panel: pl.DataFrame, origin: date, k: int) -> pl.DataFrame:
    """Return the last ``k`` days before the forecast origin.

    Parameters
    ----------
    panel
        Rows in the `PANEL_SCHEMA` layout.
    origin
        The first forecast day.
    k
        Number of days of history. Zero returns an empty frame.

    Returns
    -------
    polars.DataFrame
        The rows with ``origin - k <= ds < origin``.
    """
    return panel.filter(pl.col("ds") >= origin - timedelta(days=k), pl.col("ds") < origin)


def forecast_window(panel: pl.DataFrame, origin: date, horizon: int) -> pl.DataFrame:
    """Return the ``horizon`` days from the forecast origin on, sales included.

    Parameters
    ----------
    panel
        Rows in the `PANEL_SCHEMA` layout.
    origin
        The first forecast day.
    horizon
        Number of forecast days.

    Returns
    -------
    polars.DataFrame
        The rows with ``origin <= ds < origin + horizon``. This frame holds the
        sales the forecasts are scored against; hand `inputs_ahead()` of it to
        a method, never the frame itself.
    """
    return panel.filter(pl.col("ds") >= origin, pl.col("ds") < origin + timedelta(days=horizon))


def inputs_ahead(
    context: pl.DataFrame,
    future: pl.DataFrame,
    information: Information,
    default_availability: float,
) -> pl.DataFrame:
    """Return the inputs of the forecast days that a method is allowed to read.

    The sales are set to null. Under ``"planned"`` the availability of each
    series is replaced by its mean availability over the last `PLAN_WINDOW`
    days of the context (over the whole context when it is shorter), because
    the recorded availability of a forecast day is partly an outcome of that
    day's demand. Promotions, the discount and the calendar are plans and stay.

    Parameters
    ----------
    context
        The context windows of the series (`context_window()`).
    future
        The forecast windows of the same series (`forecast_window()`).
    information
        ``"planned"`` or ``"realized"``.
    default_availability
        The planned availability of a series without context rows.

    Returns
    -------
    polars.DataFrame
        The rows of ``future`` with null ``y`` and, under ``"planned"``, the
        planned availability.
    """
    ahead = future.with_columns(pl.lit(None, dtype=pl.Float64).alias("y"))
    if information == "realized":
        return ahead
    recent = pl.col("availability").sort_by("ds").tail(PLAN_WINDOW)
    planned = context.group_by("unique_id").agg(recent.mean().alias("planned"))
    return (
        ahead.join(planned, on="unique_id", how="left")
        .with_columns(pl.col("planned").fill_null(default_availability).alias("availability"))
        .drop("planned")
        .sort("unique_id", "ds")
    )


def to_arrays(panel: pl.DataFrame) -> PanelArrays:
    """Pivot a panel or a window into the dense arrays the model reads.

    Parameters
    ----------
    panel
        Rows in the `PANEL_SCHEMA` layout with the same dates for every series.

    Returns
    -------
    PanelArrays
        Sales as ``(time, series)`` and the inputs as ``(input, time, series)``.
    """
    panel = panel.sort("unique_id", "ds")
    unique_id = panel["unique_id"].unique(maintain_order=True).to_list()
    ds = panel["ds"].unique().sort().to_list()
    weekday = pl.col("ds").dt.weekday() - 1
    indicators = [(weekday == d).cast(pl.Float64).alias(name) for d, name in enumerate(WEEKDAYS)]
    wide = panel.with_columns(indicators)
    shape = (len(unique_id), len(ds))
    columns = {
        name: wide[name].to_numpy().astype(np.float32).reshape(shape).T for name in ("y", *INPUTS)
    }
    return PanelArrays(
        sales=columns["y"],
        inputs=np.stack([columns[name] for name in INPUTS]),
        unique_id=unique_id,
        ds=ds,
    )
