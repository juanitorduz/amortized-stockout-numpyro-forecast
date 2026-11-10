"""Names, order and colours of the methods, shared by every table and figure.

Each method keeps one colour everywhere (a categorical palette in a fixed
order, never cycled); text stays in neutral inks.
"""

from __future__ import annotations

from typing import Any

from matplotlib.typing import RcKeyType

METHODS: tuple[str, ...] = (
    "final",
    "final_r0",
    "final_r1",
    "mixture_prior",
    "reference_vi",
    "v1",
    "v2",
    "seasonal_naive_adjusted",
    "seasonal_naive",
    "store_siblings",
)
"""Every method, in reporting order."""

LABELS: dict[str, str] = {
    "final": "final (ensemble)",
    "final_r0": "final, replicate 0",
    "final_r1": "final, replicate 1",
    "mixture_prior": "mixture-prior amortizer",
    "reference_vi": "reference VI",
    "v1": "v1 (frozen)",
    "v2": "v2 (frozen)",
    "seasonal_naive_adjusted": "seasonal naive, availability-adjusted",
    "seasonal_naive": "seasonal naive",
    "store_siblings": "store siblings (day 0)",
    "kalman": "path filtered (dynestyx Kalman)",
    "latent": "path sampled (innovations)",
    "hierarchical": "hierarchical predictive",
    "mixture": "Gaussian mixture",
    "panel_last_window": "panel series (last 28 training days)",
}

COLORS: dict[str, str] = {
    "final": "#2a78d6",
    "final_r0": "#7fb0ea",
    "final_r1": "#7fb0ea",
    "v1": "#eb6834",
    "v2": "#1baf7a",
    "reference_vi": "#6250d6",
    "mixture_prior": "#e87ba4",
    "seasonal_naive_adjusted": "#eda100",
    "seasonal_naive": "#8a8984",
    "store_siblings": "#008300",
    "kalman": "#2a78d6",
    "latent": "#eb6834",
    "hierarchical": "#2a78d6",
    "mixture": "#e87ba4",
    "panel_last_window": "#52514e",
}

SPLIT_TITLES: dict[str, str] = {"cold_known": "known store", "cold_new": "new store"}

INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
INK_MUTED: str = "#8a8984"
GRID: str = "#e4e3df"
STOCKOUT: str = "#e34948"

RC: dict[RcKeyType, Any] = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlesize": 10,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "legend.frameon": False,
    "font.size": 9,
    "figure.dpi": 100,
    "savefig.dpi": 130,
}
"""Matplotlib settings every figure is drawn under (thin marks, recessive grid)."""


def label(key: str) -> str:
    """Display name of a method, path or prior."""
    return LABELS.get(key, key)


def context_label(k: int) -> str:
    """``"day 0"`` or ``"k = 14"``."""
    return "day 0" if k == 0 else f"k = {k}"
