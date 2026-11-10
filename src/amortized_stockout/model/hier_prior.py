"""The prior for a new series: the panel model's posterior predictive.

A new (store, product) series' parameters are drawn as
``p(theta_new | panel) = ∫ p(theta_new | hyper) p(hyper | panel) d hyper``:
pick a posterior draw of the panel's global sites, then draw the series
from the population that draw describes. Every scalar site is represented
the same way, as a Normal on its unconstrained scale with a location and a
spread per posterior draw:

- population sites (`POPULATION_SITES`): the drawn population location and
  spread;
- shared sites (`SHARED_SITES`): the drawn shared value, zero spread (the
  panel's uncertainty about it is carried by the draws);
- per-series sites with a fixed prior (`SERIES_SITES`): the prior's centre
  and scale (the model's predictive for them is its prior);
- the weekly profile: ``ZeroSumNormal(seasonal_scale)``; the regression
  coefficients: the global level ``b_mu`` with the between-store and
  within-store spreads combined (a new series in a new store);
- the initial level folds in the launch step (``level_offset_index``) when
  the panel models one.

Two quantities the panel model does not carry come from the panel series
directly: the series scale in sale units (``log_scale``: a Normal with the
median and the MAD-based sd of the log training means, robust to the few
series that die in the training window).

The same prior is available as a density (`HierarchicalPrior.as_normal`)
for the reference VI: the mixture over posterior draws, matched by a single
diagonal Normal on ``[unconstrained statics, initial level]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float

from amortized_stockout.io import load_npz, save_npz
from amortized_stockout.model.panel_model import (
    POPULATION_SITES,
    PRIORS,
    SERIES_SITES,
    SHARED_SITES,
)
from amortized_stockout.model.series import (
    SCALAR_NAMES,
    SEASON_PERIOD,
    SeriesParams,
    SeriesState,
    unconstrained_to_params,
)
from amortized_stockout.typing import Key, typechecked

STATIC_SITES: tuple[str, ...] = (
    "drift_scale",
    "phi_trend",
    "tau_trend",
    "b_avail",
    "floor",
    "sigma",
)
"""Scalar sites in the order of the unconstrained vector after ``log_scale``."""


@dataclass(frozen=True)
class HierarchicalPrior:
    """The posterior predictive of the panel model for a new series in a new store.

    Attributes
    ----------
    n_cov
        Number of single-series regression features.
    covariate_index
        Positions of those features among the panel's coefficients.
    level_offset_index
        Panel coefficients folded into the initial level (the launch step).
    loc, spread
        Per posterior draw ``(S,)``, the location and spread of every scalar
        site in `STATIC_SITES` and of ``init_level``, on the unconstrained scale.
    seasonal_scale
        Weekly-profile scale draws ``(S,)``.
    b_loc, b_spread
        Coefficient location and total spread per draw ``(S, n_cov_panel)``.
    log_scale_loc, log_scale_scale
        Normal for the log series scale (sale units).
    """

    n_cov: int
    covariate_index: tuple[int, ...]
    level_offset_index: tuple[int, ...]
    loc: dict[str, Float[np.ndarray, " S"]]
    spread: dict[str, Float[np.ndarray, " S"]]
    seasonal_scale: Float[np.ndarray, " S"]
    b_loc: Float[np.ndarray, " S n_cov_panel"]
    b_spread: Float[np.ndarray, " S n_cov_panel"]
    log_scale_loc: float
    log_scale_scale: float

    @property
    def n_draws(self) -> int:
        """Number of posterior draws."""
        return int(self.seasonal_scale.shape[0])

    @classmethod
    def from_hyperposterior(
        cls,
        hyper: dict[str, np.ndarray],
        *,
        scale: Float[np.ndarray, " n_series"],
        covariate_index: list[int] | tuple[int, ...],
        level_offset_index: list[int] | tuple[int, ...],
    ) -> HierarchicalPrior:
        """Build the prior from `amortized_stockout.model.panel_fit.hyperposterior` draws.

        Parameters
        ----------
        hyper
            Draws of `amortized_stockout.model.panel_model.HYPER_SITES`.
        scale
            Training-window mean sales of the panel series (sale units).
        covariate_index
            Positions of the single-series features among the panel's.
        level_offset_index
            Panel features folded into the initial level.

        Returns
        -------
        HierarchicalPrior
            The predictive.
        """
        n_draws = np.asarray(hyper["seasonal_scale"]).shape[0]
        loc: dict[str, np.ndarray] = {}
        spread: dict[str, np.ndarray] = {}
        for name in POPULATION_SITES:
            loc[name] = np.asarray(hyper[f"mu_{name}"], dtype=np.float64)
            spread[name] = np.asarray(hyper[f"tau_{name}"], dtype=np.float64)
        for name in SHARED_SITES:
            loc[name] = np.asarray(hyper[f"u_{name}"], dtype=np.float64)
            spread[name] = np.zeros(n_draws)
        for name in SERIES_SITES:
            centre, prior_scale, _ = PRIORS[name]
            loc[name] = np.full(n_draws, centre)
            spread[name] = np.full(n_draws, prior_scale)
        b_tau = np.asarray(hyper["b_tau"], dtype=np.float64)
        within = np.sqrt((np.asarray(hyper["b_scale_store"], dtype=np.float64) ** 2).mean(-1))
        log_scale = np.log(np.asarray(scale, dtype=np.float64))
        median = float(np.median(log_scale))
        return cls(
            n_cov=len(covariate_index),
            covariate_index=tuple(int(i) for i in covariate_index),
            level_offset_index=tuple(int(i) for i in level_offset_index),
            loc=loc,
            spread=spread,
            seasonal_scale=np.asarray(hyper["seasonal_scale"], dtype=np.float64),
            b_loc=np.asarray(hyper["b_mu"], dtype=np.float64),
            b_spread=np.sqrt(b_tau**2 + within**2),
            log_scale_loc=median,
            log_scale_scale=float(1.4826 * np.median(np.abs(log_scale - median))),
        )

    def _initial_level(self) -> tuple[np.ndarray, np.ndarray]:
        """Location and spread per draw of the initial level, launch step included."""
        loc = self.loc["init_level"].copy()
        var = self.spread["init_level"] ** 2
        for j in self.level_offset_index:
            loc = loc + self.b_loc[:, j]
            var = var + self.b_spread[:, j] ** 2
        return loc, np.sqrt(var)

    @typechecked
    def sample(self, key: Key, n: int) -> tuple[SeriesParams, SeriesState]:
        """Draw ``n`` new series: parameters and the state at panel day 0 (zero slope)."""
        rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
        draw = rng.integers(0, self.n_draws, size=n)
        columns = [self.log_scale_loc + self.log_scale_scale * rng.normal(size=n)]
        for name in STATIC_SITES:
            columns.append(self.loc[name][draw] + self.spread[name][draw] * rng.normal(size=n))
        seasonal_free = self.seasonal_scale[draw][:, None] * rng.normal(size=(n, SEASON_PERIOD - 1))
        idx = list(self.covariate_index)
        b = self.b_loc[draw][:, idx] + self.b_spread[draw][:, idx] * rng.normal(
            size=(n, self.n_cov)
        )
        theta = np.concatenate([np.stack(columns, axis=1), seasonal_free, b], axis=1)
        level_loc, level_spread = self._initial_level()
        level = level_loc[draw] + level_spread[draw] * rng.normal(size=n)
        return unconstrained_to_params(jnp.asarray(theta, dtype=jnp.float32)), SeriesState(
            level=jnp.asarray(level, dtype=jnp.float32), slope=jnp.zeros((n,), jnp.float32)
        )

    def as_normal(self) -> tuple[Float[np.ndarray, " dim"], Float[np.ndarray, " dim"]]:
        """Diagonal Normal on ``[unconstrained statics, initial level]`` matching the predictive.

        The predictive is a uniform mixture over posterior draws of diagonal
        Normals; it is matched by its first two moments, ``loc = mean(loc_d)``
        and ``scale^2 = mean(scale_d^2) + var(loc_d)``.

        Returns
        -------
        tuple
            ``(loc, scale)`` of length ``n_unconstrained + 1``.
        """
        n = self.n_draws
        idx = list(self.covariate_index)
        level_loc, level_spread = self._initial_level()
        locs = np.concatenate(
            [
                np.full((n, 1), self.log_scale_loc),
                np.stack([self.loc[name] for name in STATIC_SITES], axis=1),
                np.zeros((n, SEASON_PERIOD - 1)),
                self.b_loc[:, idx],
                level_loc[:, None],
            ],
            axis=1,
        )
        scales = np.concatenate(
            [
                np.full((n, 1), self.log_scale_scale),
                np.stack([self.spread[name] for name in STATIC_SITES], axis=1),
                np.repeat(self.seasonal_scale[:, None], SEASON_PERIOD - 1, axis=1),
                self.b_spread[:, idx],
                level_spread[:, None],
            ],
            axis=1,
        )
        loc = locs.mean(axis=0)
        scale = np.sqrt((scales**2).mean(axis=0) + locs.var(axis=0))
        return loc.astype(np.float32), np.maximum(scale, 1e-4).astype(np.float32)

    def save(self, path: str | Path) -> None:
        """Save the prior to ``.npz``."""
        arrays: dict[str, np.ndarray] = {
            "n_cov": np.asarray(self.n_cov),
            "covariate_index": np.asarray(self.covariate_index, dtype=np.int64),
            "level_offset_index": np.asarray(self.level_offset_index, dtype=np.int64),
            "seasonal_scale": self.seasonal_scale,
            "b_loc": self.b_loc,
            "b_spread": self.b_spread,
            "log_scale": np.asarray([self.log_scale_loc, self.log_scale_scale]),
        }
        for name in self.loc:
            arrays[f"loc_{name}"] = self.loc[name]
            arrays[f"spread_{name}"] = self.spread[name]
        save_npz(path, arrays)

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalPrior:
        """Load a prior saved with `save`."""
        data = load_npz(path)
        names = [key.removeprefix("loc_") for key in data if key.startswith("loc_")]
        return cls(
            n_cov=int(data["n_cov"]),
            covariate_index=tuple(int(i) for i in data["covariate_index"]),
            level_offset_index=tuple(int(i) for i in data["level_offset_index"]),
            loc={name: data[f"loc_{name}"] for name in names},
            spread={name: data[f"spread_{name}"] for name in names},
            seasonal_scale=data["seasonal_scale"],
            b_loc=data["b_loc"],
            b_spread=data["b_spread"],
            log_scale_loc=float(data["log_scale"][0]),
            log_scale_scale=float(data["log_scale"][1]),
        )


def _assert_layout() -> None:
    """`STATIC_SITES` must follow the unconstrained vector after ``log_scale``."""
    expected = tuple(name.split("_", 1)[1] for name in SCALAR_NAMES[1:])
    if expected != STATIC_SITES:
        msg = f"STATIC_SITES {STATIC_SITES} do not match the unconstrained layout {expected}."
        raise RuntimeError(msg)


_assert_layout()
