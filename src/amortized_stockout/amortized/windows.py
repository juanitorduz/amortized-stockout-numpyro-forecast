"""Covariate windows for simulation: bootstrapped from a panel or parametric.

Covariates (availability, discount, activity, holiday) are exogenous and known
at forecast time, so the simulator reuses real covariate paths. The
`CovariateWindowSampler` draws random ``(window, dow0)`` pairs from a pool
built from a panel; `ParametricCovariateSampler` draws synthetic paths for
tests and for running without any panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Int

from amortized_stockout.data.panel import Panel
from amortized_stockout.typing import Array, Key, typechecked


class CovariateWindows:
    """A batch of covariate windows ``windows[b, t, i]`` and each window's first weekday."""

    def __init__(
        self, windows: Float[Array, " batch duration n_inputs"], dow0: Int[Array, " batch"]
    ) -> None:
        self.windows = windows
        self.dow0 = dow0


@typechecked
def build_window_pool(
    panel: Panel, feature_names: tuple[str, ...], window_length: int, *, t_end: int | None = None
) -> tuple[Float[np.ndarray, " n_pool duration n_inputs"], Int[np.ndarray, " n_pool"]]:
    """Every contiguous window of length ``window_length`` in the panel's covariates.

    Parameters
    ----------
    panel
        Source panel.
    feature_names
        Regression features (after availability) to include.
    window_length
        Length of each window.
    t_end
        Only windows ending at or before this day are used (defaults to the
        training window, so test-period covariates never enter the pool).

    Returns
    -------
    tuple
        ``(windows, dow0)`` with ``n_pool = n_series * n_starts`` windows.
    """
    end = panel.t_train if t_end is None else t_end
    inputs = panel.inputs(feature_names)[:, :end, :]
    n_inputs, t, n_series = inputs.shape
    n_starts = t - window_length + 1
    if n_starts <= 0:
        msg = f"window_length={window_length} exceeds the available {t} days."
        raise ValueError(msg)
    starts = np.arange(n_starts)
    idx = starts[:, None] + np.arange(window_length)[None, :]
    # inputs[:, idx, :] is (n_inputs, n_starts, window_length, n_series);
    # reorder to (n_series, n_starts, window_length, n_inputs) so the flattened
    # pool is series-major, matching the tiled dow0 below.
    windows = np.transpose(inputs[:, idx, :], (3, 1, 2, 0)).reshape(-1, window_length, n_inputs)
    dow0 = np.tile((panel.dow0 + starts) % 7, n_series)
    return windows.astype(np.float32), dow0.astype(np.int64)


@dataclass(frozen=True)
class CovariateWindowSampler:
    """Bootstrap sampler of covariate windows from a pool.

    Attributes
    ----------
    pool
        Windows ``(n_pool, duration, n_inputs)``.
    dow0
        Weekday of the first day of each pooled window.
    """

    pool: Float[np.ndarray, " n_pool duration n_inputs"]
    dow0: Int[np.ndarray, " n_pool"]

    @classmethod
    def from_panel(
        cls, panel: Panel, feature_names: tuple[str, ...], window_length: int
    ) -> CovariateWindowSampler:
        """Build the pool from a panel's training window (see `build_window_pool`)."""
        pool, dow0 = build_window_pool(panel, feature_names, window_length)
        return cls(pool=pool, dow0=dow0)

    @property
    def n_inputs(self) -> int:
        """Number of inputs per step (availability plus features)."""
        return int(self.pool.shape[-1])

    @property
    def duration(self) -> int:
        """Window length."""
        return int(self.pool.shape[1])

    @typechecked
    def sample(self, key: Key, n: int) -> CovariateWindows:
        """Draw ``n`` windows with replacement."""
        idx = jax.random.randint(key, (n,), 0, self.pool.shape[0])
        return CovariateWindows(
            windows=jnp.asarray(self.pool)[idx], dow0=jnp.asarray(self.dow0)[idx]
        )


@dataclass(frozen=True)
class ParametricCovariateSampler:
    """Synthetic covariate windows: persistent availability dips and promotion flags.

    Attributes
    ----------
    duration
        Window length.
    n_features
        Number of regression features (``discount, activity, holiday`` are
        emulated for the first three; extras are Bernoulli flags).
    """

    duration: int
    n_features: int = 3

    @property
    def n_inputs(self) -> int:
        """Number of inputs per step (availability plus features)."""
        return 1 + self.n_features

    @typechecked
    def sample(self, key: Key, n: int) -> CovariateWindows:
        """Draw ``n`` synthetic windows."""
        k_full, k_partial, k_zero, k_feat, k_dow = jax.random.split(key, 5)
        shape = (n, self.duration)
        full = jax.random.bernoulli(k_full, 0.75, shape)
        partial = jax.random.beta(k_partial, 4.0, 1.5, shape)
        zero = jax.random.bernoulli(k_zero, 0.05, shape)
        availability = jnp.where(full, 1.0, jnp.where(zero, 0.0, partial))
        feature_keys = jax.random.split(k_feat, self.n_features)
        features = []
        for i, fk in enumerate(feature_keys):
            if i == 0:
                active = jax.random.bernoulli(fk, 0.5, shape)
                features.append(
                    active * jax.random.beta(jax.random.fold_in(fk, 1), 2.0, 15.0, shape)
                )
            else:
                features.append(jax.random.bernoulli(fk, 0.35, shape).astype(jnp.float32))
        windows = jnp.stack([availability, *features], axis=-1).astype(jnp.float32)
        dow0 = jax.random.randint(k_dow, (n,), 0, 7)
        return CovariateWindows(windows=windows, dow0=dow0)
