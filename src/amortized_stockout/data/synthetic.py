"""A schema-faithful synthetic stand-in for FreshRetailNet-50K.

The generator emits the public long frame (daily sales, hourly sales, hourly
stockout flags, promotion and calendar covariates) plus a hidden
``true_demand`` column. It is deliberately **not** the single-series model the
amortizer is trained on:

- stockouts are endogenous (sell-outs are more likely, and start earlier in
  the day, on high-demand days) and operate at the hour level;
- stockout labels carry noise (spurious night-hour flags, sales recorded in
  flagged hours), so the floor at zero availability is positive;
- observation noise is multiplicative Gamma noise on demand, and sales are
  rounded to the data's 0.1-unit resolution;
- the effective availability response is the hour-level mechanism, not the
  parametric floored-exponential curve.

Everything is generated with NumPy on the host; the frame is small.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from jaxtyping import Float, Int

from amortized_stockout.data import schema
from amortized_stockout.data.panel import weekday_of
from amortized_stockout.typing import typechecked


@dataclass(frozen=True)
class SyntheticConfig:
    """Knobs of the synthetic generator.

    Attributes
    ----------
    n_series
        Number of store-product series.
    n_stores
        Number of stores the series are spread over.
    duration
        Number of days per series.
    start_date
        ISO date of the first day.
    launch_date
        ISO date of the panel-wide launch step.
    holiday_block
        ISO ``(start, end)`` dates (inclusive) of a holiday block; weekends
        are holidays too.
    seed
        Seed of the generator.
    """

    n_series: int = 400
    n_stores: int = 120
    duration: int = 90
    start_date: str = "2024-03-28"
    launch_date: str = "2024-04-27"
    holiday_block: tuple[str, str] = ("2024-05-01", "2024-05-05")
    seed: int = 0


_HOURS = np.arange(schema.HOURS_PER_DAY)


def hourly_profile() -> Float[np.ndarray, " hours"]:
    """A bell-shaped share of daily sales per hour, peaking in the afternoon.

    Returns
    -------
    Float[np.ndarray, "hours"]
        Weights summing to one; about 95% of the mass lies in 6:00-22:00.
    """
    raw = np.exp(-0.5 * ((_HOURS - 14.0) / 4.2) ** 2) + 0.004
    return raw / raw.sum()


def zero_sum_pattern(rng: np.random.Generator, n: int, period: int, scale: float) -> np.ndarray:
    """Draw ``n`` zero-sum seasonal patterns of length ``period``."""
    raw = rng.normal(0.0, scale, size=(n, period))
    return raw - raw.mean(axis=1, keepdims=True)


@typechecked
def simulate_demand(
    rng: np.random.Generator,
    cfg: SyntheticConfig,
    covariates: Float[np.ndarray, " n_series duration n_cov"],
    dow: Int[np.ndarray, " duration"],
    store_of: Int[np.ndarray, " n_series"],
) -> tuple[Float[np.ndarray, " n_series duration"], dict[str, np.ndarray]]:
    """Simulate latent full-availability demand in sale units.

    Parameters
    ----------
    rng
        NumPy generator.
    cfg
        Generator configuration.
    covariates
        Regression features ``(discount, activity, holiday, launch)`` per
        series and day.
    dow
        Weekday of each day.
    store_of
        Store of each series; covariate effects are pooled by store.

    Returns
    -------
    tuple
        ``(demand, truth)``: demand in sale units ``(n_series, duration)`` and
        the per-series ground truth (``scale``, ``init_level``,
        ``drift_scale``, ``phi_trend``, ``tau_trend``, ``seasonal`` (weekday
        order), ``b``, plus the store-level ``b_loc_store`` /
        ``b_scale_store`` and the population means ``b_mu``).
    """
    n, t, n_cov = covariates.shape
    b_mu = np.array([1.0, 0.2, 0.25, 0.6])[:n_cov]
    b_loc_store = rng.normal(b_mu, 0.3, size=(cfg.n_stores, n_cov))
    b_scale_store = np.abs(rng.normal(0.0, 0.2, size=(cfg.n_stores, n_cov)))
    b = rng.normal(b_loc_store[store_of], b_scale_store[store_of])
    scale = np.exp(rng.normal(np.log(4.0), 0.4, size=n))
    init_level = rng.normal(1.0, 0.2, size=n)
    drift_scale = np.exp(rng.normal(-3.5, 0.5, size=n))
    phi_trend = rng.beta(8.0, 2.0, size=n)
    tau_trend = np.exp(rng.normal(-4.5, 0.5, size=n))
    seasonal = zero_sum_pattern(rng, n, 7, 0.12)

    drift = rng.normal(0.0, 1.0, size=(n, t)) * drift_scale[:, None]
    eta = rng.normal(0.0, 1.0, size=(n, t)) * tau_trend[:, None]
    slope = np.zeros((n, t))
    prev = np.zeros(n)
    for step in range(t):
        prev = phi_trend * prev + eta[:, step]
        slope[:, step] = prev
    level = init_level[:, None] + np.cumsum(drift, axis=1) + np.cumsum(slope, axis=1)
    mu = level + seasonal[:, dow] + np.einsum("ntc,nc->nt", covariates, b)
    mu = np.maximum(mu, 0.05)
    truth = {
        "scale": scale,
        "init_level": init_level,
        "drift_scale": drift_scale,
        "phi_trend": phi_trend,
        "tau_trend": tau_trend,
        "seasonal": seasonal,
        "b": b,
        "b_loc_store": b_loc_store,
        "b_scale_store": b_scale_store,
        "b_mu": b_mu,
    }
    return mu * scale[:, None], truth


@typechecked
def simulate_stockout_flags(
    rng: np.random.Generator,
    demand_ratio: Float[np.ndarray, " n_series duration"],
) -> tuple[
    Int[np.ndarray, " n_series duration hours"],
    Float[np.ndarray, " n_series duration hours"],
    Float[np.ndarray, " n_series"],
]:
    """Simulate hour-level stockout labels and the share of demand still sold in flagged hours.

    An episode starts with probability rising in the day's demand relative to
    the series average; it sells out earlier on strong days and persists to the
    end of the day, with a chance of running through the whole next day. Label
    noise adds spurious flags at night and lets a small share of demand be
    sold during flagged hours.

    Parameters
    ----------
    rng
        NumPy generator.
    demand_ratio
        Demand divided by the series' mean demand.

    Returns
    -------
    tuple
        ``(flags, leak, propensity)``: 0/1 stockout flags ``(n_series,
        duration, 24)``, the share of hourly demand still sold when the hour is
        flagged, and the per-series stockout log-odds at average demand.
    """
    n, t = demand_ratio.shape
    propensity = rng.normal(-1.0, 0.8, size=n)
    logits = propensity[:, None] + 1.5 * (demand_ratio - 1.0)
    episode = rng.random((n, t)) < 1.0 / (1.0 + np.exp(-logits))
    start = np.clip(np.round(21.0 - 6.0 * (demand_ratio - 1.0) + rng.normal(0, 2, (n, t))), 7, 23)
    hours = _HOURS[None, None, :]
    genuine = episode[:, :, None] & (hours >= start[:, :, None])
    # A sell-out persists overnight until the morning restock of the next day;
    # a share of episodes runs through the whole next day.
    restock = rng.integers(5, 9, size=(n, t))
    overnight = np.zeros((n, t), dtype=bool)
    overnight[:, 1:] = episode[:, :-1]
    restock_next = np.zeros((n, t), dtype=np.int64)
    restock_next[:, 1:] = restock[:, :-1]
    genuine |= overnight[:, :, None] & (hours < restock_next[:, :, None])
    carry_over = episode & (rng.random((n, t)) < 0.12)
    full_next = np.zeros((n, t), dtype=bool)
    full_next[:, 1:] = carry_over[:, :-1]
    genuine |= full_next[:, :, None]
    night = (_HOURS >= 22) | (_HOURS <= 5)
    noise_rate = np.where(night, 0.03, 0.005)
    spurious = rng.random((n, t, schema.HOURS_PER_DAY)) < noise_rate[None, None, :]
    flags = genuine | spurious
    # Genuine stockout hours sell nothing on 85% of the days and a small share
    # otherwise (back-room stock, same-hour restock); hours flagged only by
    # label noise were in stock and sell in full.
    leak_day = np.where(rng.random((n, t, 1)) < 0.15, rng.uniform(0.1, 0.5, (n, t, 1)), 0.0)
    leak = np.where(genuine, np.broadcast_to(leak_day, flags.shape), 1.0)
    return flags.astype(np.int64), leak, propensity


@typechecked
def simulate_covariates(
    rng: np.random.Generator, cfg: SyntheticConfig, dates: np.ndarray
) -> tuple[Float[np.ndarray, " n_series duration 4"], Float[np.ndarray, " n_series duration"]]:
    """Simulate the promotion and calendar covariates.

    Parameters
    ----------
    rng
        NumPy generator.
    cfg
        Generator configuration.
    dates
        ``datetime64[D]`` dates.

    Returns
    -------
    tuple
        ``(features, raw_discount)``: the features
        ``(discount_magnitude, activity, holiday, launch)`` per series and day,
        and the raw ``discount`` column (``1 - magnitude``, with a few
        ``0`` placeholders).
    """
    n, t = cfg.n_series, len(dates)
    dow = np.array([weekday_of(d) for d in dates])
    weekend = (dow >= 5).astype(np.float64)
    block = (dates >= np.datetime64(cfg.holiday_block[0])) & (
        dates <= np.datetime64(cfg.holiday_block[1])
    )
    holiday = np.maximum(weekend, block.astype(np.float64))
    launch = (dates >= np.datetime64(cfg.launch_date)).astype(np.float64)

    p_discount = rng.beta(2.0, 2.0, size=n)
    magnitude_level = rng.beta(2.0, 15.0, size=n)
    discount_days = rng.random((n, t)) < p_discount[:, None]
    # Persist discounts in runs of a few days.
    for lag in (1, 2):
        discount_days[:, lag:] |= discount_days[:, :-lag] & (rng.random((n, t - lag)) < 0.6)
    magnitude = discount_days * np.clip(
        magnitude_level[:, None] + rng.normal(0, 0.02, (n, t)), 0.0, 0.6
    )
    placeholder = rng.random((n, t)) < 0.01
    raw_discount = np.where(placeholder, 0.0, 1.0 - magnitude)
    magnitude = np.where(placeholder, 0.0, magnitude)

    p_activity = rng.beta(2.0, 4.0, size=n)
    activity = np.zeros((n, t))
    for s in range(n):
        day = 0
        while day < t:
            if rng.random() < p_activity[s] / 4.0:
                length = rng.integers(3, 8)
                activity[s, day : day + length] = 1.0
                day += length
            day += 1
    features = np.stack(
        [magnitude, activity, np.broadcast_to(holiday, (n, t)), np.broadcast_to(launch, (n, t))],
        axis=-1,
    )
    return features, raw_discount


def within_store_rank(store_of: Int[np.ndarray, " n_series"]) -> Int[np.ndarray, " n_series"]:
    """Number the series of each store ``0, 1, ...`` so ``(store, product)`` pairs are unique.

    Product ids repeat across stores, as in the real data, where one product is
    sold in many stores.
    """
    rank = np.zeros_like(store_of)
    for store in np.unique(store_of):
        members = np.flatnonzero(store_of == store)
        rank[members] = np.arange(len(members))
    return rank


def generate_long_frame(cfg: SyntheticConfig) -> pl.DataFrame:
    """Generate the synthetic long frame (see `generate_synthetic` for the truth as well)."""
    return generate_synthetic(cfg)[0]


def generate_synthetic(cfg: SyntheticConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate the synthetic long frame and the per-series ground truth.

    Parameters
    ----------
    cfg
        Generator configuration.

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        The long frame (one row per series and day with the public columns
        and ``true_demand``) and the truth frame (one row per series:
        ``unique_id``, ``store_id``, ``product_id``, ``scale``,
        ``init_level``, ``drift_scale``, ``phi_trend``, ``tau_trend``,
        ``stockout_logit``, ``seasonal_0..6`` in weekday order and
        ``b_discount_magnitude``, ``b_activity_flag``, ``b_holiday_flag``,
        ``b_post_ramp``).
    """
    rng = np.random.default_rng(cfg.seed)
    dates = np.arange(
        np.datetime64(cfg.start_date), np.datetime64(cfg.start_date) + cfg.duration
    ).astype("datetime64[D]")
    dow = np.array([weekday_of(d) for d in dates])
    store_of = rng.integers(0, cfg.n_stores, size=cfg.n_series)
    features, raw_discount = simulate_covariates(rng, cfg, dates)
    demand, truth = simulate_demand(rng, cfg, features, dow, store_of)
    demand_ratio = demand / demand.mean(axis=1, keepdims=True)
    flags, leak, propensity = simulate_stockout_flags(rng, demand_ratio)

    profile = hourly_profile()
    noise = rng.gamma(16.0, 1.0 / 16.0, size=demand.shape)
    hourly_demand = (demand * noise)[:, :, None] * profile[None, None, :]
    sold_share = np.where(flags == 1, leak, 1.0)
    hours_sale = (
        np.round(hourly_demand * sold_share / schema.SALE_RESOLUTION) * schema.SALE_RESOLUTION
    )
    sale_amount = hours_sale.sum(axis=2)
    daytime = slice(*schema.DAYTIME_HOURS)
    stock_daytime = flags[:, :, daytime].sum(axis=2)

    n, t = demand.shape
    product_of = within_store_rank(store_of)
    series_idx = np.repeat(np.arange(n), t)
    day_idx = np.tile(np.arange(t), n)
    truth_frame = pl.DataFrame(
        {
            schema.COL_UNIQUE_ID: [f"{s}::{p}" for s, p in zip(store_of, product_of, strict=True)],
            schema.COL_STORE: store_of.astype(np.int64),
            schema.COL_PRODUCT: product_of.astype(np.int64),
            "scale": truth["scale"],
            "init_level": truth["init_level"],
            "drift_scale": truth["drift_scale"],
            "phi_trend": truth["phi_trend"],
            "tau_trend": truth["tau_trend"],
            "stockout_logit": propensity,
            **{f"seasonal_{d}": truth["seasonal"][:, d] for d in range(7)},
            **{f"b_{name}": truth["b"][:, i] for i, name in enumerate(schema.PANEL_FEATURE_NAMES)},
        }
    )
    long_frame = pl.DataFrame(
        {
            "city_id": (store_of[series_idx] % 18).astype(np.int64),
            schema.COL_STORE: store_of[series_idx].astype(np.int64),
            "management_group_id": np.zeros(n * t, dtype=np.int64),
            "first_category_id": np.zeros(n * t, dtype=np.int64),
            "second_category_id": np.zeros(n * t, dtype=np.int64),
            "third_category_id": np.zeros(n * t, dtype=np.int64),
            schema.COL_PRODUCT: product_of[series_idx].astype(np.int64),
            schema.COL_DATE: np.datetime_as_string(dates[day_idx], unit="D").tolist(),
            schema.COL_SALES: sale_amount[series_idx, day_idx],
            schema.COL_HOURS_SALE: hours_sale[series_idx, day_idx].tolist(),
            schema.COL_STOCK_DAYTIME: stock_daytime[series_idx, day_idx].astype(np.int32),
            schema.COL_HOURS_STOCK: flags[series_idx, day_idx].tolist(),
            schema.COL_DISCOUNT: raw_discount[series_idx, day_idx],
            schema.COL_HOLIDAY: features[series_idx, day_idx, 2].astype(np.int32),
            schema.COL_ACTIVITY: features[series_idx, day_idx, 1].astype(np.int32),
            "precpt": np.zeros(n * t),
            "avg_temperature": np.full(n * t, 20.0),
            "avg_humidity": np.full(n * t, 60.0),
            "avg_wind_level": np.full(n * t, 2.0),
            schema.COL_TRUE_DEMAND: demand[series_idx, day_idx],
        }
    ).with_columns(pl.col(schema.COL_HOURS_STOCK).cast(pl.List(pl.Int64)))
    return long_frame, truth_frame
