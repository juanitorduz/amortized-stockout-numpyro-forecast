r"""FreshRetailNet-50K: download, validation, features, the panel and its windows.

The data preparation follows the
[fresh retail stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html)
of ``numpyro_forecast``: the sales-weighted availability, the cleaned discount
depth, the launch indicator and the top series by sales. Three things are added
for the cold-start study:

- [pandera](https://pandera.readthedocs.io) models of the raw file, the panel
  and the quantile forecasts that every method returns (`src.schemas`);
- a split of the series into a **warm** set (the population prior is learned
  from it) and a **cold** set (the series that play the new listings);
- the windows of a cold-start forecast: the **context** (the last ``k`` days
  before the forecast origin) and the **forecast window**, with the inputs of
  the days ahead under one of two information sets.

The panel is a long polars frame with the Nixtla column names (``unique_id``,
``ds``, ``y``), so the benchmark libraries read it as is. `panel_to_arrays()`
turns it into the dense arrays the NumPyro model reads: sales as
``(time, series)`` and the model inputs as ``(input, time, series)``.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from jaxtyping import Float

from src.names import (
    INPUTS,
    WEEKDAYS,
    Column,
    DataLocation,
    Input,
    RawColumn,
    Split,
)
from src.schemas import PanelSchema, RawSchema
from src.types import Information, PanelArrays

PLAN_WINDOW = 7
"""Number of most recent days whose mean availability is the planned availability."""

SPLIT_STRATUM = 1_000
"""Ranks per stratum of the warm/cold split: the series of the version 1 panel."""

HOURS_PER_DAY = 24
"""Length of the hourly sales and stockout lists of one day."""

LAUNCH_DATE = date(2024, 4, 27)
"""First day of the panel-wide launch step (see the fresh retail stockout example)."""


def load_raw_dataset() -> pl.LazyFrame:
    """Download the training split (cached by ``huggingface_hub``) and scan it lazily.

    Returns
    -------
    polars.LazyFrame
        The raw frame, with its column names and dtypes checked against `RawSchema`.
    """
    path = hf_hub_download(
        repo_id=DataLocation.REPO_ID,
        filename=DataLocation.FILENAME,
        repo_type="dataset",
        revision=DataLocation.REVISION,
    )
    return RawSchema.validate(pl.scan_parquet(path))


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
    hours = [
        pl.col(RawColumn.HOURS_SALE).list.get(h).sum().alias(str(h)) for h in range(HOURS_PER_DAY)
    ]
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
        (1 - pl.col(RawColumn.HOURS_STOCK_STATUS).list.get(h)) * float(weights[h])
        for h in range(HOURS_PER_DAY)
    ]
    return pl.sum_horizontal(in_stock).clip(0.0, 1.0).alias(Input.AVAILABILITY)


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
        pl.when(pl.col(RawColumn.DISCOUNT) > 0)
        .then((1 - pl.col(RawColumn.DISCOUNT)).clip(0.0, 1.0))
        .otherwise(0.0)
        .alias(Input.DISCOUNT_MAGNITUDE)
    )


def series_unique_id() -> pl.Expr:
    """Label ``store::product`` of a series.

    Returns
    -------
    polars.Expr
        The expression ``unique_id``.
    """
    return pl.concat_str([Column.STORE_ID, Column.PRODUCT_ID], separator="::").alias(
        Column.UNIQUE_ID
    )


def post_launch() -> pl.Expr:
    """Mark the days from `LAUNCH_DATE` on.

    Returns
    -------
    polars.Expr
        The expression ``post_launch``, zero or one.
    """
    return (pl.col(Column.DS) >= LAUNCH_DATE).cast(pl.Float64).alias(Input.POST_LAUNCH)


def keep_top_series(frame: pl.LazyFrame, train: pl.LazyFrame, n_series: int) -> pl.LazyFrame:
    """Keep the rows of the series with the largest total sales in ``train``, with their rank.

    A series without sales in ``train`` is never kept: its scale would be zero.

    Parameters
    ----------
    frame
        The rows to filter.
    train
        The rows that rank the series. Ties go to the lower store, then to the
        lower product.
    n_series
        Largest number of series to keep. Fewer are kept when fewer sold.

    Returns
    -------
    polars.LazyFrame
        The rows of ``frame`` that belong to the top series, with the column
        ``rank`` of their series: 0 for the series that sold the most.
    """
    top = (
        train.group_by(Column.STORE_ID, Column.PRODUCT_ID)
        .agg(pl.col(RawColumn.SALE_AMOUNT).sum().alias("total_sales"))
        .filter(pl.col("total_sales") > 0)
        .sort("total_sales", Column.STORE_ID, Column.PRODUCT_ID, descending=[True, False, False])
        .head(n_series)
        .select(Column.STORE_ID, Column.PRODUCT_ID)
        .with_row_index("rank")
    )
    return frame.join(top, on=[Column.STORE_ID, Column.PRODUCT_ID])


def assign_split(panel: pl.DataFrame, n_cold: int, seed: int) -> pl.DataFrame:
    """Add the column ``split`` with a seeded draw of the cold series.

    The labels are sorted before the draw, so it does not depend on the order
    of the rows.

    Parameters
    ----------
    panel
        Rows with the column ``unique_id``.
    n_cold
        Number of series assigned to the cold set. The others are warm.
    seed
        Seed of the draw.

    Returns
    -------
    polars.DataFrame
        ``panel`` with the column ``split``.
    """
    labels = panel[Column.UNIQUE_ID].unique().sort().to_numpy()
    cold = np.random.default_rng(seed).permutation(labels)[:n_cold].tolist()
    is_cold = pl.col(Column.UNIQUE_ID).is_in(cold)
    return panel.with_columns(
        pl.when(is_cold).then(pl.lit(Split.COLD)).otherwise(pl.lit(Split.WARM)).alias(Column.SPLIT)
    )


def assign_split_by_stratum(
    panel: pl.DataFrame, n_cold: int, n_series: int, seed: int
) -> pl.DataFrame:
    """Add the column ``split`` with a seeded draw of the cold series in every stratum of ranks.

    A stratum holds `SPLIT_STRATUM` ranks, and each one gets the share
    ``n_cold / n_series`` of cold series. The first stratum is drawn with
    ``seed`` itself (`assign_split`), so a panel of one stratum keeps the
    split it had before there were strata, and a larger panel keeps the cold
    and the warm series of a smaller one.

    Parameters
    ----------
    panel
        Rows with the columns ``unique_id`` and ``rank``
        (`keep_top_series`).
    n_cold
        Number of cold series of a panel of ``n_series`` series.
    n_series
        Number of series the panel is cut to.
    seed
        Seed of the draw of the first stratum. Stratum ``j`` takes ``seed + j``.

    Returns
    -------
    polars.DataFrame
        ``panel`` with the column ``split``.
    """
    strata = panel.group_by(pl.col("rank") // SPLIT_STRATUM, maintain_order=True)
    return pl.concat(
        assign_split(
            rows, round(rows[Column.UNIQUE_ID].n_unique() * n_cold / n_series), seed + stratum
        )
        for (stratum,), rows in strata
    )


def require_every_date(panel: pl.DataFrame) -> pl.DataFrame:
    """Return the panel unchanged if every series has one row per date.

    Only the number of rows is checked: `PanelSchema` rejects duplicated rows.

    Parameters
    ----------
    panel
        Rows with the columns ``unique_id`` and ``ds``.

    Returns
    -------
    polars.DataFrame
        ``panel``.

    Raises
    ------
    ValueError
        If a series does not cover every date.
    """
    if panel.height != panel[Column.UNIQUE_ID].n_unique() * panel[Column.DS].n_unique():
        msg = "every series of the panel must have one row per date"
        raise ValueError(msg)
    return panel


def build_panel(
    raw: pl.LazyFrame, *, n_series: int, t_train: int, n_cold: int, seed: int
) -> pl.DataFrame:
    """Build the validated panel of the top series that sold before the origin.

    Only the first ``t_train`` days decide which series enter the panel and how
    the hours of the availability feature are weighted, so the forecast window
    decides neither. A seeded draw in every stratum of `SPLIT_STRATUM` ranks
    assigns the share ``n_cold / n_series`` of the series to the cold set
    (`assign_split_by_stratum`).

    Parameters
    ----------
    raw
        The raw frame of `load_raw_dataset()`.
    n_series
        Largest number of series to keep, ranked by total sales over the first
        ``t_train`` days (`keep_top_series`).
    t_train
        Number of days before the forecast origin, counted from the first date.
    n_cold
        Number of series assigned to the cold set when the panel holds
        ``n_series`` series.
    seed
        Seed of the warm/cold assignment.

    Returns
    -------
    polars.DataFrame
        The panel over every date of ``raw``, in the `PanelSchema` layout,
        sorted by ``unique_id`` and ``ds``.

    Raises
    ------
    ValueError
        If a series of the panel does not cover every date.
    """
    frame = raw.with_columns(pl.col(RawColumn.DT).str.to_date().alias(Column.DS))
    first_day = frame.select(pl.col(Column.DS).min()).collect().item()
    train = frame.filter(pl.col(Column.DS) < first_day + timedelta(days=t_train))
    # The weights come from every series of the raw frame, not only from the top ones.
    weights = hourly_sales_weights(train)
    return (
        frame.pipe(keep_top_series, train, n_series)
        .select(
            series_unique_id(),
            Column.DS,
            Column.STORE_ID,
            Column.PRODUCT_ID,
            pl.col(RawColumn.SALE_AMOUNT).alias(Column.Y),
            sales_weighted_availability(weights),
            discount_magnitude(),
            pl.col(Input.ACTIVITY_FLAG, Input.HOLIDAY_FLAG).cast(pl.Float64),
            post_launch(),
            "rank",
        )
        .collect()
        .pipe(assign_split_by_stratum, n_cold, n_series, seed)
        .pipe(require_every_date)
        .select(list(PanelSchema.to_schema().columns))
        .sort(Column.UNIQUE_ID, Column.DS)
        .pipe(PanelSchema.validate)
    )


def context_window(panel: pl.DataFrame, origin: date, k: int) -> pl.DataFrame:
    """Return the last ``k`` days before the forecast origin.

    Parameters
    ----------
    panel
        Rows in the `PanelSchema` layout.
    origin
        The first forecast day.
    k
        Number of days of history. Zero returns an empty frame.

    Returns
    -------
    polars.DataFrame
        The rows with ``origin - k <= ds < origin``.
    """
    return panel.filter(
        pl.col(Column.DS) >= origin - timedelta(days=k), pl.col(Column.DS) < origin
    )


def forecast_window(panel: pl.DataFrame, origin: date, horizon: int) -> pl.DataFrame:
    """Return the ``horizon`` days from the forecast origin on, sales included.

    Parameters
    ----------
    panel
        Rows in the `PanelSchema` layout.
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
    return panel.filter(
        pl.col(Column.DS) >= origin, pl.col(Column.DS) < origin + timedelta(days=horizon)
    )


def planned_availability() -> pl.Expr:
    """Mean availability of the last `PLAN_WINDOW` days of a group of rows.

    Returns
    -------
    polars.Expr
        The aggregation ``planned``. It takes all the rows of a shorter group.
    """
    recent = pl.col(Input.AVAILABILITY).sort_by(Column.DS).tail(PLAN_WINDOW)
    return recent.mean().alias("planned")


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
    ahead = future.with_columns(pl.lit(None, dtype=pl.Float64).alias(Column.Y))
    if information == "realized":
        return ahead
    planned = context.group_by(Column.UNIQUE_ID).agg(planned_availability())
    return (
        ahead.join(planned, on=Column.UNIQUE_ID, how="left")
        .with_columns(pl.col("planned").fill_null(default_availability).alias(Input.AVAILABILITY))
        .drop("planned")
        .sort(Column.UNIQUE_ID, Column.DS)
    )


def weekday_indicators() -> list[pl.Expr]:
    """Mark the day of the week, Monday first.

    Returns
    -------
    list of polars.Expr
        One expression per name in `WEEKDAYS`, zero or one.
    """
    weekday = pl.col(Column.DS).dt.weekday() - 1
    return [(weekday == d).cast(pl.Float64).alias(name) for d, name in enumerate(WEEKDAYS)]


def panel_to_arrays(panel: pl.DataFrame) -> PanelArrays:
    """Pivot a panel or a window into the dense arrays the model reads.

    Parameters
    ----------
    panel
        Rows in the `PanelSchema` layout with the same dates for every series.

    Returns
    -------
    PanelArrays
        Sales as ``(time, series)`` and the inputs as ``(input, time, series)``.
    """
    panel = panel.sort(Column.UNIQUE_ID, Column.DS)
    unique_id = panel[Column.UNIQUE_ID].unique(maintain_order=True).to_list()
    ds = panel[Column.DS].unique().sort().to_list()
    wide = panel.with_columns(weekday_indicators())
    shape = (len(unique_id), len(ds))
    columns = {
        name: wide[name].to_numpy().astype(np.float32).reshape(shape).T
        for name in (Column.Y, *INPUTS)
    }
    return PanelArrays(
        sales=columns[Column.Y],
        inputs=np.stack([columns[name] for name in INPUTS]),
        unique_id=unique_id,
        ds=ds,
    )
