"""From the long frame to model-ready, named panel arrays.

The package convention places time at axis ``-2`` and the series axis last,
so every panel variable is a dense ``(time, series)`` matrix inside an
`xarray.Dataset`. A single sorted ``series_ids`` list defines the series axis
everywhere (data, inputs, store index), so column ``s`` is the same
store-product pair in every array.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr
from jaxtyping import Float, Int

from amortized_stockout.data import features, schema
from amortized_stockout.io import save_npz
from amortized_stockout.typing import typechecked

PANEL_VARIABLES: tuple[str, ...] = (
    schema.COL_SALES,
    schema.COL_AVAILABILITY,
    schema.COL_DISCOUNT_MAGNITUDE,
    schema.COL_ACTIVITY,
    schema.COL_HOLIDAY,
)


@dataclass(frozen=True)
class Panel:
    """A dense store-product panel with named coordinates.

    Attributes
    ----------
    ds
        Dataset with ``(time, series)`` variables: sales, the covariates, the
        launch indicator and, for synthetic data, the hidden true demand.
    store_index
        Integer store of each series, aligned with ``ds.series``.
    store_ids
        The store label of each store index.
    t_train
        Number of training days; the rest of the time axis is the test window.
    """

    ds: xr.Dataset
    store_index: Int[np.ndarray, " n_series"]
    store_ids: list[int]
    t_train: int

    @property
    def series_ids(self) -> list[str]:
        """Series labels in axis order."""
        return [str(s) for s in self.ds["series"].to_numpy()]

    @property
    def n_series(self) -> int:
        """Number of series."""
        return int(self.ds.sizes["series"])

    @property
    def n_stores(self) -> int:
        """Number of distinct stores."""
        return len(self.store_ids)

    @property
    def duration(self) -> int:
        """Total number of days (training plus test)."""
        return int(self.ds.sizes["time"])

    @property
    def horizon(self) -> int:
        """Number of test days."""
        return self.duration - self.t_train

    @property
    def dates(self) -> np.ndarray:
        """The ``datetime64[D]`` time coordinate."""
        return self.ds["time"].to_numpy().astype("datetime64[D]")

    @property
    def dow0(self) -> int:
        """Weekday of the first date, Monday is ``0``."""
        return weekday_of(self.dates[0])

    @property
    def has_true_demand(self) -> bool:
        """Whether the hidden latent demand is available (synthetic data only)."""
        return schema.COL_TRUE_DEMAND in self.ds

    def scale(self) -> Float[np.ndarray, " n_series"]:
        """Mean training-window sales per series (the unit of the scaled axis).

        Floored at one sale resolution (0.1 units) so a series that never sold
        in the training window still has a finite scaled axis.
        """
        mean = (
            self.ds[schema.COL_SALES]
            .isel(time=slice(None, self.t_train))
            .mean("time")
            .to_numpy()
            .astype(np.float64)
        )
        return np.maximum(mean, schema.SALE_RESOLUTION)

    def values(self, name: str) -> Float[np.ndarray, " duration n_series"]:
        """One panel variable as a ``(time, series)`` float64 matrix."""
        return self.ds[name].to_numpy().astype(np.float64)

    def inputs(
        self, feature_names: tuple[str, ...]
    ) -> Float[np.ndarray, " n_inputs duration n_series"]:
        """Stack availability and the named features into the model inputs tensor.

        Availability is always the leading input, followed by ``feature_names``
        in order.
        """
        names = [schema.COL_AVAILABILITY, *feature_names]
        return np.stack([self.values(name) for name in names], axis=0)

    def subset(self, series_ids: list[str]) -> Panel:
        """Restrict the panel to the given series, rebuilding the store index."""
        ds = self.ds.sel(series=series_ids)
        # ``ds.sel`` preserves the requested order; rebuild the store index in that order.
        store_label_of = dict(
            zip(self.series_ids, (self.store_ids[i] for i in self.store_index), strict=True)
        )
        store_labels = np.asarray([store_label_of[sid] for sid in series_ids], dtype=np.int64)
        store_index, store_ids = encode_stores(store_labels)
        return replace(self, ds=ds, store_index=store_index, store_ids=store_ids)


def weekday_of(date: np.datetime64) -> int:
    """Weekday of a ``datetime64`` date, Monday is ``0``."""
    return int((date.astype("datetime64[D]").astype(np.int64) + 3) % 7)


@typechecked
def encode_stores(
    store_labels: Int[np.ndarray, " n_series"],
) -> tuple[Int[np.ndarray, " n_series"], list[int]]:
    """Map store labels to dense integer indices.

    Parameters
    ----------
    store_labels
        The store label of each series.

    Returns
    -------
    tuple
        ``(store_index, store_ids)``: the index of each series' store, and the
        sorted unique store labels (``store_ids[store_index[s]]`` is the store
        of series ``s``).
    """
    store_ids, store_index = np.unique(store_labels, return_inverse=True)
    return store_index.astype(np.int64), [int(s) for s in store_ids]


def pivot_variable(
    panel_df: pl.DataFrame, value: str, series_ids: list[str], dates: np.ndarray
) -> Float[np.ndarray, " duration n_series"]:
    """Build the dense ``(date, series)`` matrix of one panel column.

    Parameters
    ----------
    panel_df
        Long frame with ``dt``, ``unique_id`` and the ``value`` column.
    value
        Column to pivot.
    series_ids
        Series labels defining the column order.
    dates
        Expected date coordinate, one row per date.

    Returns
    -------
    Float[np.ndarray, "duration n_series"]
        The pivot, validated to be complete.

    Raises
    ------
    ValueError
        If the pivot is not one row per date and one column per series without
        missing entries.
    """
    pivot_df = panel_df.pivot(index=schema.COL_DATE, on=schema.COL_UNIQUE_ID, values=value).sort(
        schema.COL_DATE
    )
    matrix = pivot_df.select(series_ids).to_numpy().astype(np.float64)
    if matrix.shape != (len(dates), len(series_ids)) or np.isnan(matrix).any():
        expected = (len(dates), len(series_ids))
        msg = f"Unexpected pivot for {value!r}: shape {matrix.shape}, expected {expected}"
        raise ValueError(msg)
    return matrix


def build_panel(
    lf: pl.LazyFrame,
    *,
    n_series: int,
    t_train: int,
    launch_date: str | None,
    hourly_weights: Float[np.ndarray, " hours"] | None = None,
) -> Panel:
    """Select the modeling panel and build the dense dataset.

    The top ``n_series`` series are ranked on the **training window only**, so
    the test window never decides which series get modeled.

    Parameters
    ----------
    lf
        The long frame (lazy).
    n_series
        Number of series to keep (ranked by training-window sales).
    t_train
        Number of training days; the remaining days are the test window.
    launch_date
        ISO date of the panel-wide launch step, or ``None`` for no step
        (the indicator is then identically zero).
    hourly_weights
        Hourly sales weights; computed from ``lf`` when ``None``.

    Returns
    -------
    Panel
        The panel with sales, availability, cleaned discount, flags, the
        launch indicator and (when present) the true demand.
    """
    weights = features.hourly_sales_weights(lf) if hourly_weights is None else hourly_weights
    date_col = pl.col(schema.COL_DATE).str.to_date()
    in_train_window = date_col < (date_col.min() + pl.duration(days=t_train))
    top_series_df = (
        lf.filter(in_train_window)
        .pipe(features.top_series_by_total_sales, n_series)
        .collect(engine="streaming")
    )
    extra = (
        [schema.COL_TRUE_DEMAND] if schema.COL_TRUE_DEMAND in lf.collect_schema().names() else []
    )
    panel_df = (
        lf.pipe(features.keep_series, top_series_df)
        .with_columns(
            date_col,
            features.series_unique_id(),
            features.sales_weighted_availability(weights),
            features.cleaned_discount_magnitude(),
        )
        .select(
            schema.COL_DATE,
            schema.COL_UNIQUE_ID,
            schema.COL_STORE,
            schema.COL_SALES,
            schema.COL_AVAILABILITY,
            schema.COL_DISCOUNT_MAGNITUDE,
            pl.col(schema.COL_ACTIVITY).cast(pl.Float64),
            pl.col(schema.COL_HOLIDAY).cast(pl.Float64),
            *extra,
        )
        .collect(engine="streaming")
        .sort(schema.COL_UNIQUE_ID, schema.COL_DATE)
    )
    series_ids = panel_df[schema.COL_UNIQUE_ID].unique().sort().to_list()
    dates = panel_df[schema.COL_DATE].unique().sort().to_numpy().astype("datetime64[D]")
    if len(dates) <= t_train:
        msg = f"Need more than t_train={t_train} dates, found {len(dates)}."
        raise ValueError(msg)
    variables = {
        name: (("time", "series"), pivot_variable(panel_df, name, series_ids, dates))
        for name in [*PANEL_VARIABLES, *extra]
    }
    post_ramp = (
        (dates >= np.datetime64(launch_date)).astype(np.float64)
        if launch_date is not None
        else np.zeros(len(dates))
    )
    variables[schema.COL_POST_RAMP] = (
        ("time", "series"),
        np.broadcast_to(post_ramp[:, None], (len(dates), len(series_ids))).copy(),
    )
    ds = xr.Dataset(variables, coords={"time": dates, "series": series_ids})
    series_store = (
        panel_df.select(schema.COL_UNIQUE_ID, schema.COL_STORE).unique().sort(schema.COL_UNIQUE_ID)
    )
    store_index, store_ids = encode_stores(
        series_store[schema.COL_STORE].to_numpy().astype(np.int64)
    )
    return Panel(ds=ds, store_index=store_index, store_ids=store_ids, t_train=t_train)


def split_series(panel: Panel, *, cold_share: float, seed: int) -> tuple[Panel, Panel]:
    """Hold out a random share of series as cold-start series.

    Parameters
    ----------
    panel
        The full panel.
    cold_share
        Share of series held out (never seen by the panel fit).
    seed
        Seed of the random split.

    Returns
    -------
    tuple[Panel, Panel]
        ``(train_panel, cold_panel)``, each with its own store index.
    """
    if not 0.0 < cold_share < 1.0:
        msg = f"cold_share must be in (0, 1), got {cold_share}."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    ids = np.array(panel.series_ids)
    n_cold = max(1, round(cold_share * len(ids)))
    cold = np.sort(rng.choice(ids, size=n_cold, replace=False))
    train = np.array([s for s in ids if s not in set(cold)])
    return panel.subset(train.tolist()), panel.subset(cold.tolist())


def split_series_keep_siblings(
    panel: Panel, *, cold_share: float, seed: int
) -> tuple[Panel, Panel]:
    """Hold out a share of series such that every cold series' store keeps a training series.

    Within each store the series are shuffled and the first
    ``round(cold_share * n_store)`` are held out, capped at ``n_store - 1`` so
    at least one sibling stays in the panel; singleton stores keep their
    series. The result is the "known store" cold start: a store the panel has
    seen through other products (review of the v2 plan, 4.1).

    Parameters
    ----------
    panel
        The full panel (after any new-store hold-out).
    cold_share
        Target share of series held out per store.
    seed
        Seed of the within-store shuffles.

    Returns
    -------
    tuple[Panel, Panel]
        ``(train_panel, cold_panel)``, each with its own store index.
    """
    if not 0.0 < cold_share < 1.0:
        msg = f"cold_share must be in (0, 1), got {cold_share}."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    ids = np.array(panel.series_ids)
    cold: list[str] = []
    for store in range(panel.n_stores):
        members = ids[panel.store_index == store]
        n_cold = min(len(members) - 1, round(cold_share * len(members)))
        if n_cold > 0:
            cold.extend(rng.choice(members, size=n_cold, replace=False).tolist())
    cold_set = set(cold)
    train = [s for s in ids if s not in cold_set]
    return panel.subset(train), panel.subset(sorted(cold))


def save_panel(panel: Panel, path: str | Path) -> None:
    """Save a panel to ``.npz`` (variables, coordinates, store index)."""
    variables = {str(name): panel.ds[name].to_numpy() for name in panel.ds.data_vars}
    save_npz(
        path,
        {
            "time": panel.dates.astype("datetime64[D]").astype(np.int64),
            "series": np.asarray(panel.series_ids),
            "store_index": panel.store_index,
            "store_ids": np.asarray(panel.store_ids, dtype=np.int64),
            "t_train": np.asarray(panel.t_train, dtype=np.int64),
            "variable_names": np.asarray(list(variables)),
            **variables,
        },
    )


def load_panel(path: str | Path) -> Panel:
    """Load a panel saved with `save_panel`."""
    with np.load(path) as data:
        dates = data["time"].astype("datetime64[D]")
        series = [str(s) for s in data["series"]]
        ds = xr.Dataset(
            {name: (("time", "series"), data[name]) for name in data["variable_names"]},
            coords={"time": dates, "series": series},
        )
        return Panel(
            ds=ds,
            store_index=data["store_index"].astype(np.int64),
            store_ids=[int(s) for s in data["store_ids"]],
            t_train=int(data["t_train"]),
        )


def split_by_store(panel: Panel, *, n_stores: int, seed: int) -> tuple[Panel, Panel]:
    """Hold out every series of ``n_stores`` randomly chosen stores.

    Parameters
    ----------
    panel
        The full panel.
    n_stores
        Number of stores held out entirely (the "new store" cold-start series).
    seed
        Seed of the random choice.

    Returns
    -------
    tuple[Panel, Panel]
        ``(remaining_panel, held_out_panel)``; the held-out panel's stores do
        not appear in the remaining one.
    """
    if not 0 < n_stores < panel.n_stores:
        msg = f"n_stores must be in (0, {panel.n_stores}), got {n_stores}."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(panel.n_stores, size=n_stores, replace=False).tolist())
    ids = np.array(panel.series_ids)
    mask = np.isin(panel.store_index, list(held))
    return panel.subset(ids[~mask].tolist()), panel.subset(ids[mask].tolist())
