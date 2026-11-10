"""Shared fixtures."""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import jax
import numpy as np
import polars as pl
import pytest

from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, build_panel
from amortized_stockout.data.synthetic import SyntheticConfig, generate_long_frame


@pytest.fixture(scope="session")
def key() -> jax.Array:
    return jax.random.PRNGKey(0)


@pytest.fixture(scope="session")
def tiny_frame() -> pl.DataFrame:
    """A small synthetic long frame (12 series x 40 days)."""
    return generate_long_frame(SyntheticConfig(n_series=12, n_stores=4, duration=40, seed=1))


@pytest.fixture(scope="session")
def tiny_panel(tiny_frame: pl.DataFrame) -> Panel:
    return build_panel(tiny_frame.lazy(), n_series=12, t_train=30, launch_date="2024-04-20")


@pytest.fixture
def schema_frame() -> pl.DataFrame:
    """A hand-built frame with the public schema: 2 series x 3 days, known hourly values."""
    hours = schema.HOURS_PER_DAY
    rows = []
    for store, product in [(1, 10), (2, 10)]:
        for day, date in enumerate(["2024-03-28", "2024-03-29", "2024-03-30"]):
            flags = [0] * hours
            if store == 1 and day == 1:
                flags = [1] * hours  # a full-day stockout with (noisy) positive sales
            if store == 2 and day == 2:
                flags[20:] = [1] * 4  # evening stockout
            hourly = [0.0] * hours
            hourly[10], hourly[14], hourly[18] = 1.0, 2.0, 1.0
            if store == 1 and day == 1:
                hourly = [0.0] * hours
                hourly[14] = 0.5
            rows.append(
                {
                    schema.COL_STORE: store,
                    schema.COL_PRODUCT: product,
                    schema.COL_DATE: date,
                    schema.COL_SALES: float(sum(hourly)),
                    schema.COL_HOURS_SALE: hourly,
                    schema.COL_HOURS_STOCK: flags,
                    schema.COL_STOCK_DAYTIME: int(sum(flags[6:22])),
                    schema.COL_DISCOUNT: [0.9, 0.0, 1.2][day],
                    schema.COL_ACTIVITY: 1 if day == 0 else 0,
                    schema.COL_HOLIDAY: 1 if day == 2 else 0,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col(schema.COL_HOURS_STOCK).cast(pl.List(pl.Int64)))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


N_STORES_TOY: int = 3
N_DRAWS_TOY: int = 200


@pytest.fixture(scope="session")
def toy_hyper() -> dict[str, np.ndarray]:
    """A hand-built hyperposterior of the panel model (`HYPER_SITES`, 200 draws, 3 stores)."""
    rng = np.random.default_rng(3)
    s, n_cov = N_DRAWS_TOY, len(schema.PANEL_FEATURE_NAMES)
    return {
        "mu_init_level": rng.normal(1.0, 0.02, s),
        "mu_sigma": rng.normal(-1.4, 0.02, s),
        "tau_init_level": np.abs(rng.normal(0.3, 0.01, s)),
        "tau_sigma": np.abs(rng.normal(0.2, 0.01, s)),
        "u_drift_scale": rng.normal(-3.3, 0.05, s),
        "u_phi_trend": rng.normal(1.4, 0.1, s),
        "u_tau_trend": rng.normal(-4.2, 0.05, s),
        "seasonal_scale": np.abs(rng.normal(0.1, 0.005, s)),
        "b_mu": rng.normal([1.0, 0.2, 0.25, 0.6], 0.02, (s, n_cov)),
        "b_tau": np.abs(rng.normal(0.3, 0.01, (s, n_cov))),
        "b_scale_store": np.abs(rng.normal(0.15, 0.01, (s, n_cov, N_STORES_TOY))),
    }


@pytest.fixture(scope="session")
def toy_prior(toy_hyper: dict[str, np.ndarray]):
    """The hierarchical prior of `toy_hyper`."""
    from amortized_stockout.model.hier_prior import HierarchicalPrior

    return HierarchicalPrior.from_hyperposterior(
        toy_hyper,
        scale=np.exp(np.random.default_rng(4).normal(np.log(5.0), 0.5, 40)),
        covariate_index=[schema.PANEL_FEATURE_NAMES.index(n) for n in schema.FEATURE_NAMES],
        level_offset_index=[schema.PANEL_FEATURE_NAMES.index(schema.COL_POST_RAMP)],
    )
