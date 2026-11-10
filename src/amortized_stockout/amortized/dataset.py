"""Simulated training sets for the amortizer and the featurization of real contexts.

A window is simulated for ``k_max`` days, after a burn-in that runs the state
from panel day 0 to the window (so the window's state has its panel
distribution at the forecast origin); a context length ``k ~ U{k_min, ...,
k_max}`` is drawn and only the last ``k`` days are marked observed. The
summary input is left-padded to ``k_max`` so the forecast origin is the last
position for every ``k``: an ``observed`` channel carries the mask and every
other channel is zero where unobserved. A real context of ``k`` days is
featurized the same way (`summary_features`), so training and inference see
identical inputs.

The inference target is `inference_targets`: the unconstrained static
parameters followed by the level and slope on the last context day.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Int

from amortized_stockout.amortized.windows import CovariateWindowSampler, ParametricCovariateSampler
from amortized_stockout.io import load_npz, save_npz
from amortized_stockout.model.priors import SeriesPrior
from amortized_stockout.model.series import (
    SEASON_PERIOD,
    SeriesParams,
    SeriesState,
    n_unconstrained,
    params_to_unconstrained,
    simulate_series_batch,
    unconstrained_names,
)
from amortized_stockout.typing import Array, ArrayLike, Key, typechecked

STATE_NAMES: tuple[str, ...] = ("level_last", "slope_last")
"""The inferred latent state entries appended to the static vector."""


@dataclass(frozen=True)
class SimulationConfig:
    """Shape of a simulated set.

    Attributes
    ----------
    n_sim
        Number of simulated windows.
    k_min, k_max
        Range of context lengths; windows are simulated for ``k_max`` days.
    burn_in
        Unobserved steps from panel day 0 to the window's first day
        (``t_train - k_max`` puts the window's last day on the forecast origin).
    fixed_context
        When set, every window gets this context length (held-out sets for
        per-``k`` diagnostics).
    """

    n_sim: int = 49_152
    k_min: int = 1
    k_max: int = 28
    burn_in: int = 48
    fixed_context: int | None = None

    def with_context(self, k: int, n_sim: int) -> SimulationConfig:
        """The same settings with every window of context length ``k``."""
        return replace(self, n_sim=n_sim, fixed_context=k)


def inference_variable_names(n_cov: int, feature_names: tuple[str, ...] | None = None) -> list[str]:
    """Names of the inference vector entries: unconstrained statics, then the terminal state."""
    return [*unconstrained_names(n_cov, feature_names), *STATE_NAMES]


def n_inference_variables(n_cov: int) -> int:
    """Length of the inference vector."""
    return n_unconstrained(n_cov) + len(STATE_NAMES)


@typechecked
def inference_targets(
    params: SeriesParams, state_last: SeriesState
) -> Float[Array, " batch n_targets"]:
    """Concatenate the unconstrained statics and the terminal state."""
    return jnp.concatenate(
        [params_to_unconstrained(params), state_last.level[..., None], state_last.slope[..., None]],
        axis=-1,
    )


@typechecked
def split_targets(
    theta: Float[ArrayLike, " ... n_targets"],
) -> tuple[Float[Array, " ... n_unconstrained"], SeriesState]:
    """Split an inference vector into the static part and the terminal state."""
    theta = jnp.asarray(theta)
    return theta[..., :-2], SeriesState(level=theta[..., -2], slope=theta[..., -1])


def summary_channel_names(feature_names: tuple[str, ...]) -> list[str]:
    """Names of the per-step channels of the summary variables."""
    return ["log1p_sales", "observed", "availability", *feature_names, "dow_sin", "dow_cos"]


@typechecked
def left_pad_features(
    y_raw: Float[ArrayLike, " batch k_max"],
    covariates: Float[ArrayLike, " batch k_max n_inputs"],
    dow_position0: Int[ArrayLike, " batch"],
    context_length: Int[ArrayLike, " batch"],
) -> Float[Array, " batch k_max channels"]:
    """Per-step channels with the last ``context_length`` positions observed, the rest zero.

    Parameters
    ----------
    y_raw
        Sales over the full ``k_max`` window (sale units).
    covariates
        Availability first, then the regression features, over the window.
    dow_position0
        Weekday of position 0 of each window.
    context_length
        Observed days per window (``1..k_max``).

    Returns
    -------
    Float[Array, "batch k_max channels"]
        ``[log1p(sales), observed, covariates..., sin(dow), cos(dow)]``, zero
        where not observed (except the mask channel itself).
    """
    y = jnp.asarray(y_raw, dtype=jnp.float32)
    cov = jnp.asarray(covariates, dtype=jnp.float32)
    k_max = y.shape[1]
    position = jnp.arange(k_max)[None, :]
    observed = (position >= (k_max - jnp.asarray(context_length)[:, None])).astype(jnp.float32)
    dow = (jnp.asarray(dow_position0)[:, None] + position) % SEASON_PERIOD
    angle = 2.0 * jnp.pi * dow.astype(jnp.float32) / SEASON_PERIOD
    channels = jnp.concatenate(
        [
            jnp.log1p(jnp.maximum(y, 0.0))[..., None],
            observed[..., None],
            cov,
            jnp.sin(angle)[..., None],
            jnp.cos(angle)[..., None],
        ],
        axis=-1,
    )
    mask = observed[..., None].at[:, :, 1].set(1.0)
    return channels * mask


@typechecked
def summary_features(
    y_context: Float[ArrayLike, " batch k"],
    cov_context: Float[ArrayLike, " batch k n_inputs"],
    dow0_context: Int[ArrayLike, " batch"],
    *,
    k_max: int,
) -> Float[Array, " batch k_max channels"]:
    """Featurize real contexts of length ``k`` exactly as simulated ones (left-padded).

    Parameters
    ----------
    y_context
        Context sales (sale units).
    cov_context
        Context inputs, availability first.
    dow0_context
        Weekday of the first context day.
    k_max
        The amortizer's padded length.

    Returns
    -------
    Float[Array, "batch k_max channels"]
        The padded channels; the forecast origin is the last position.
    """
    y = np.asarray(y_context, dtype=np.float32)
    cov = np.asarray(cov_context, dtype=np.float32)
    n, k = y.shape
    if k > k_max:
        msg = f"Context length {k} exceeds k_max={k_max}; pass the last {k_max} days."
        raise ValueError(msg)
    pad = k_max - k
    y_full = np.concatenate([np.zeros((n, pad), np.float32), y], axis=1)
    cov_full = np.concatenate([np.zeros((n, pad, cov.shape[-1]), np.float32), cov], axis=1)
    dow_position0 = (np.asarray(dow0_context) - pad) % SEASON_PERIOD
    return left_pad_features(y_full, cov_full, dow_position0, np.full(n, k))


@dataclass(frozen=True)
class SimulatedSet:
    """A simulated set (see `simulate_set`)."""

    summary_variables: Float[np.ndarray, " n k_max channels"]
    inference_variables: Float[np.ndarray, " n n_targets"]
    context_lengths: Int[np.ndarray, " n"]
    y_raw: Float[np.ndarray, " n k_max"]
    covariates: Float[np.ndarray, " n k_max n_inputs"]
    dow0: Int[np.ndarray, " n"]

    @property
    def n(self) -> int:
        """Number of windows."""
        return int(self.inference_variables.shape[0])

    def as_bayesflow(self) -> dict[str, np.ndarray]:
        """The dict BayesFlow's ``OfflineDataset`` and ``fit`` consume."""
        return {
            "summary_variables": self.summary_variables,
            "inference_variables": self.inference_variables,
        }

    def save(self, path: str | Path) -> None:
        """Save to ``.npz``."""
        save_npz(path, dict(self.__dict__))

    @classmethod
    def load(cls, path: str | Path) -> SimulatedSet:
        """Load a set saved with `save`."""
        return cls(**load_npz(path))


@typechecked
def simulate_set(
    key: Key,
    prior: SeriesPrior,
    sampler: CovariateWindowSampler | ParametricCovariateSampler,
    cfg: SimulationConfig,
) -> SimulatedSet:
    """Simulate ``cfg.n_sim`` variable-length windows from a prior.

    Parameters
    ----------
    key
        PRNG key.
    prior
        The new-series prior.
    sampler
        Covariate windows of length ``cfg.k_max``.
    cfg
        Settings.

    Returns
    -------
    SimulatedSet
        The simulated set.
    """
    if sampler.duration != cfg.k_max:
        msg = f"The sampler yields windows of length {sampler.duration}, need k_max={cfg.k_max}."
        raise ValueError(msg)
    k_prior, k_cov, k_sim, k_len = jax.random.split(key, 4)
    n = cfg.n_sim
    params, state0 = prior.sample(k_prior, n)
    windows = sampler.sample(k_cov, n)
    path = simulate_series_batch(
        jax.random.split(k_sim, n),
        params,
        state0,
        windows.windows,
        windows.dow0,
        burn_in=cfg.burn_in,
    )
    if cfg.fixed_context is None:
        context_lengths = np.asarray(jax.random.randint(k_len, (n,), cfg.k_min, cfg.k_max + 1))
    else:
        context_lengths = np.full(n, cfg.fixed_context)
    summary = left_pad_features(path.y_raw, windows.windows, windows.dow0, context_lengths)
    return SimulatedSet(
        summary_variables=np.asarray(summary, dtype=np.float32),
        inference_variables=np.asarray(inference_targets(params, path.state_last), np.float32),
        context_lengths=context_lengths.astype(np.int64),
        y_raw=np.asarray(path.y_raw, dtype=np.float32),
        covariates=np.asarray(windows.windows, dtype=np.float32),
        dow0=np.asarray(windows.dow0, dtype=np.int64),
    )
