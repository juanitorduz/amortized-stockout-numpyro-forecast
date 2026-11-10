"""Decisions built on the filtered model: ordering, lost sales, availability value, alerts.

All functions work in sale units on ``(days, series)`` observations (the
panel's layout) or ``(samples, series, days)`` / ``(draws, series)``
forecasts, and are scored against the synthetic generator's hidden true
demand where it exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from jaxtyping import Bool, Float

STOCKOUT: float = 0.9
"""A day with availability below this lost part of its demand (partial or severe stockout)."""

IN_STOCK: float = 0.95
"""Days eligible for an injected phantom-inventory event: recorded as (almost) fully in stock."""


# --- lost sales ---


def lost_sales(
    demand: Float[np.ndarray, "draws series days"],
    sales: Float[np.ndarray, "days series"],
    availability: Float[np.ndarray, "days series"],
) -> Float[np.ndarray, "draws series"]:
    """Units lost per series: expected demand minus sales, summed over stockout days."""
    stockout = (availability < STOCKOUT).T[None]
    return np.where(stockout, demand - sales.T[None], 0.0).sum(axis=-1)


def naive_lost_sales(
    sales: Float[np.ndarray, "days series"], availability: Float[np.ndarray, "days series"]
) -> Float[np.ndarray, " series"]:
    """The usual heuristic: mean in-stock sales times the share of the day out of stock."""
    in_stock = availability >= STOCKOUT
    rate = np.where(in_stock, sales, 0.0).sum(axis=0) / np.maximum(in_stock.sum(axis=0), 1)
    stockout = availability < STOCKOUT
    return np.where(stockout, rate[None] * (1.0 - availability), 0.0).sum(axis=0)


def true_lost_sales(
    true_demand: Float[np.ndarray, "days series"],
    sales: Float[np.ndarray, "days series"],
    availability: Float[np.ndarray, "days series"],
) -> Float[np.ndarray, " series"]:
    """The generator's truth: true demand minus sales, summed over stockout days."""
    return np.where(availability < STOCKOUT, true_demand - sales, 0.0).sum(axis=0)


# --- ordering ---


def critical_ratio(underage: float, overage: float) -> float:
    """The newsvendor's optimal service level ``c_u / (c_u + c_o)``."""
    return underage / (underage + overage)


def order_quantities(
    demand_samples: Float[np.ndarray, "samples series days"], ratio: float
) -> Float[np.ndarray, "series days"]:
    """Order up to the ``ratio`` quantile of the demand forecast (non-negative)."""
    return np.maximum(np.quantile(demand_samples, ratio, axis=0), 0.0)


@dataclass(frozen=True)
class OrderOutcome:
    """Units short and units left over when ordering ``orders`` against ``demand``."""

    lost: Float[np.ndarray, "series days"]
    waste: Float[np.ndarray, "series days"]
    demand: Float[np.ndarray, "series days"]

    def cost(self, underage: float, overage: float) -> float:
        """Total cost: lost margin plus waste."""
        return float(underage * self.lost.sum() + overage * self.waste.sum())

    @property
    def fill_rate(self) -> float:
        """Share of demand served."""
        return float(1.0 - self.lost.sum() / self.demand.sum())


def order_outcome(
    orders: Float[np.ndarray, "series days"], demand: Float[np.ndarray, "series days"]
) -> OrderOutcome:
    """Lost units ``max(D - Q, 0)`` and waste ``max(Q - D, 0)`` per series and day."""
    return OrderOutcome(
        lost=np.maximum(demand - orders, 0.0), waste=np.maximum(orders - demand, 0.0), demand=demand
    )


def ordering_curves(
    policies: dict[str, Float[np.ndarray, "samples series days"]],
    demand: Float[np.ndarray, "series days"],
    ratios: Float[np.ndarray, " ratios"],
) -> pl.DataFrame:
    """Lost and wasted units per policy as the service level varies."""
    rows = []
    for name, samples in policies.items():
        for ratio in ratios:
            outcome = order_outcome(order_quantities(samples, float(ratio)), demand)
            rows.append(
                {
                    "policy": name,
                    "service_level": float(ratio),
                    "lost_units": float(outcome.lost.sum()),
                    "waste_units": float(outcome.waste.sum()),
                    "fill_rate": outcome.fill_rate,
                }
            )
    return pl.DataFrame(rows)


def ordering_table(
    policies: dict[str, Float[np.ndarray, "samples series days"]],
    demand: Float[np.ndarray, "series days"],
    *,
    underage: float,
    overage: float,
) -> pl.DataFrame:
    """Each policy at the newsvendor's critical ratio: lost, waste, fill rate and cost."""
    ratio = critical_ratio(underage, overage)
    rows = []
    for name, samples in policies.items():
        outcome = order_outcome(order_quantities(samples, ratio), demand)
        rows.append(
            {
                "policy": name,
                "service level": ratio,
                "lost units": float(outcome.lost.sum()),
                "wasted units": float(outcome.waste.sum()),
                "fill rate": outcome.fill_rate,
                "cost": outcome.cost(underage, overage),
            }
        )
    return pl.DataFrame(rows)


# --- the value of availability ---


def availability_value(
    sales_realized: Float[np.ndarray, "draws horizon series"],
    sales_in_stock: Float[np.ndarray, "draws horizon series"],
) -> Float[np.ndarray, "draws series"]:
    """Extra units sold over the horizon if the product had been in stock every day."""
    return (sales_in_stock - sales_realized).sum(axis=1)


# --- phantom inventory ---


@dataclass(frozen=True)
class PhantomInjection:
    """Sales with injected phantom-inventory events (zero sales while recorded in stock).

    Attributes
    ----------
    sales
        Sales with the events ``(days, series)``.
    mask
        Injected days ``(days, series)``.
    first_day
        The first day of each event ``(days, series)``.
    """

    sales: Float[np.ndarray, "days series"]
    mask: Bool[np.ndarray, "days series"]
    first_day: Bool[np.ndarray, "days series"]


def inject_phantom_inventory(
    sales: Float[np.ndarray, "days series"],
    availability: Float[np.ndarray, "days series"],
    *,
    start: int,
    n_series: int,
    run_length: int = 2,
    min_sales: float = 2.0,
    rng: np.random.Generator,
) -> PhantomInjection:
    """Set sales to zero on ``run_length`` consecutive in-stock days of ``n_series`` series.

    The days are drawn after ``start`` (the test window) among runs that are
    fully in stock and sold at least ``min_sales`` units, so an alert has
    something to detect; availability is left untouched (the stock record
    says the product was there).
    """
    days, total = sales.shape
    out = sales.copy()
    mask = np.zeros_like(sales, dtype=bool)
    first = np.zeros_like(sales, dtype=bool)
    candidates = []
    for s in range(total):
        starts = [
            t
            for t in range(start + 1, days - run_length + 1)
            if (availability[t : t + run_length, s] >= IN_STOCK).all()
            and (sales[t : t + run_length, s] >= min_sales).all()
        ]
        if starts:
            candidates.append((s, starts))
    picks = rng.choice(len(candidates), size=min(n_series, len(candidates)), replace=False)
    for i in picks:
        s, starts = candidates[i]
        t = int(rng.choice(starts))
        out[t : t + run_length, s] = 0.0
        mask[t : t + run_length, s] = True
        first[t, s] = True
    return PhantomInjection(sales=out, mask=mask, first_day=first)


def alert_summary(
    alarm: Bool[np.ndarray, "days series"],
    injection: PhantomInjection,
    availability: Float[np.ndarray, "days series"],
    *,
    days: slice,
) -> pl.DataFrame:
    """Alert rates on injected, normal and genuine-stockout days of a window."""
    alarm, mask, first = alarm[days], injection.mask[days], injection.first_day[days]
    in_stock = availability[days] >= STOCKOUT
    clean = ~mask
    groups = {
        "phantom inventory, first day": first,
        "phantom inventory, second day": mask & ~first,
        "normal in-stock days": clean & in_stock,
        "genuine stockout days": clean & ~in_stock,
    }
    return pl.DataFrame(
        [
            {
                "days": name,
                "n": int(m.sum()),
                "alert rate": float(alarm[m].mean()) if m.any() else float("nan"),
            }
            for name, m in groups.items()
        ]
    )


def zero_sales_rule(
    sales: Float[np.ndarray, "days series"],
    history: Float[np.ndarray, "history series"],
    *,
    share: float = 0.2,
) -> Bool[np.ndarray, "days series"]:
    """The simple alert: sales below ``share`` of the series' recent mean (availability ignored)."""
    return sales < share * history.mean(axis=0, keepdims=True)
