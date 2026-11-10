"""Helpers shared by the test modules (importable because pytest puts ``tests/`` on the path)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from amortized_stockout.model.series import SeriesParams


def one_series(**overrides: float) -> SeriesParams:
    """A fixed parameter set for one series with three features."""
    values = {
        "log_scale": jnp.asarray(np.log(4.0)),
        "drift_scale": jnp.asarray(0.03),
        "phi_trend": jnp.asarray(0.8),
        "tau_trend": jnp.asarray(0.01),
        "b_avail": jnp.asarray(2.5),
        "floor": jnp.asarray(0.1),
        "sigma": jnp.asarray(0.25),
        "seasonal": jnp.asarray(np.arange(7.0) - 3.0) * 0.05,
        "b": jnp.asarray([0.8, 0.2, 0.1]),
    }
    values.update({k: jnp.asarray(v) for k, v in overrides.items()})
    return SeriesParams(**values)
