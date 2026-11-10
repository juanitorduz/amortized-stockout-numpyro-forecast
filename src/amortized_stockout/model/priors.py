"""Priors for a new series: the simulator's first stage.

Two priors are interchangeable wherever a `SeriesPrior` is expected (both
draw ``(SeriesParams, SeriesState)`` with the state at panel day 0):

- `amortized_stockout.model.hier_prior.HierarchicalPrior`: the panel model's
  posterior predictive (the final system's prior);
- `MixturePrior`: a Gaussian mixture on the unconstrained parameters fitted
  to the panel's pooled per-series posterior draws (`pooled_panel_draws`),
  the construction v1 used, kept as an ablation. It keeps correlations
  between parameters that the predictive (independent per site) does not,
  but it fits the spread of posterior *means plus posterior uncertainty*,
  not the population spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float
from sklearn.mixture import GaussianMixture

from amortized_stockout.io import load_npz, save_npz
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.series import (
    SeriesParams,
    SeriesState,
    n_unconstrained,
    params_to_unconstrained,
    unconstrained_to_params,
)
from amortized_stockout.typing import Array, Key, typechecked


@dataclass(frozen=True)
class MixturePrior:
    """A Gaussian mixture on ``[unconstrained static params, initial level]``.

    Attributes
    ----------
    n_cov
        Number of regression features.
    weights
        Mixture weights ``(n_components,)``.
    means
        Component means ``(n_components, dim)``.
    covs
        Component covariances ``(n_components, dim, dim)``.
    """

    n_cov: int
    weights: Float[np.ndarray, " n_components"]
    means: Float[np.ndarray, " n_components dim"]
    covs: Float[np.ndarray, " n_components dim dim"]

    @property
    def dim(self) -> int:
        """Dimension of the mixture (``n_unconstrained + 1``)."""
        return n_unconstrained(self.n_cov) + 1

    @classmethod
    def fit(
        cls, params: SeriesParams, state0: SeriesState, *, n_components: int = 4, seed: int = 0
    ) -> MixturePrior:
        """Fit the mixture by EM to pooled draws (`pooled_panel_draws`)."""
        theta = np.asarray(params_to_unconstrained(params), dtype=np.float64)
        level = np.asarray(state0.level, dtype=np.float64).reshape(-1, 1)
        z = np.concatenate([theta, level], axis=1)
        if z.shape[0] < n_components * (z.shape[1] + 1):
            msg = (
                f"Too few draws ({z.shape[0]}) for {n_components} components in {z.shape[1]} dims."
            )
            raise ValueError(msg)
        gmm = GaussianMixture(
            n_components=n_components, covariance_type="full", random_state=seed, reg_covar=1e-5
        ).fit(z)
        return cls(
            n_cov=int(params.b.shape[-1]),
            weights=np.asarray(gmm.weights_),
            means=np.asarray(gmm.means_),
            covs=np.asarray(gmm.covariances_),
        )

    @typechecked
    def sample(self, key: Key, n: int) -> tuple[SeriesParams, SeriesState]:
        """Draw ``n`` parameter sets and states at panel day 0 (zero slope)."""
        k_comp, k_norm = jax.random.split(key)
        component = jax.random.categorical(k_comp, jnp.log(jnp.asarray(self.weights)), shape=(n,))
        chols = jnp.asarray(np.linalg.cholesky(self.covs), dtype=jnp.float32)
        eps = jax.random.normal(k_norm, (n, self.dim))
        z = jnp.asarray(self.means, dtype=jnp.float32)[component] + jnp.einsum(
            "nij,nj->ni", chols[component], eps
        )
        return unconstrained_to_params(z[:, :-1]), SeriesState(
            level=z[:, -1], slope=jnp.zeros((n,))
        )

    def save(self, path: str | Path) -> None:
        """Save the prior to ``.npz``."""
        save_npz(
            path,
            {
                "n_cov": np.asarray(self.n_cov),
                "weights": self.weights,
                "means": self.means,
                "covs": self.covs,
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> MixturePrior:
        """Load a prior saved with `save`."""
        data = load_npz(path)
        return cls(
            n_cov=int(data["n_cov"]),
            weights=data["weights"],
            means=data["means"],
            covs=data["covs"],
        )


SeriesPrior = HierarchicalPrior | MixturePrior
"""Any prior that draws new series."""

PriorKind = Literal["hierarchical", "mixture"]
"""The two new-series priors: the panel's posterior predictive, and the mixture ablation."""


def load_prior(kind: PriorKind, path: str | Path) -> SeriesPrior:
    """Load a prior of the given kind saved with its ``save``."""
    if kind == "hierarchical":
        return HierarchicalPrior.load(path)
    return MixturePrior.load(path)


def pooled_panel_draws(
    series_posterior: dict[str, np.ndarray],
    scale: Float[np.ndarray, " n_series"],
    *,
    covariate_index: list[int] | tuple[int, ...],
    level_offset_index: list[int] | tuple[int, ...] = (),
    dow0: int = 0,
) -> tuple[SeriesParams, SeriesState]:
    """Pool a panel's per-series posterior draws into one batch of `SeriesParams`.

    Parameters
    ----------
    series_posterior
        Output of `amortized_stockout.model.panel_fit.series_posterior`.
    scale
        Per-series scale of the panel (sale units of an average day).
    covariate_index
        Which entries of the panel's ``b`` to keep, in the order the
        single-series model expects.
    level_offset_index
        Entries of the panel's ``b`` folded into the initial level (the
        panel-wide launch step, constant over the cold-start windows).
    dow0
        Weekday of the panel's first training day: the panel indexes its
        weekly profile by panel day, the single-series model by weekday, so
        entry ``w`` of the pooled profile is the panel's ``(w - dow0) % 7``.

    Returns
    -------
    tuple
        ``(params, state0)`` with ``sample * n_series`` draws; the state is the
        initial level (plus the folded coefficients) with a zero slope.
    """
    n_sample, n_series = series_posterior["floor"].shape
    log_scale = np.broadcast_to(np.log(scale)[None, :], (n_sample, n_series))
    init_level = series_posterior["init_level"]
    for index in level_offset_index:
        init_level = init_level + series_posterior["b"][:, index, :]

    def pool(x: np.ndarray) -> Array:
        return jnp.asarray(x.reshape(n_sample * n_series, *x.shape[2:]), dtype=jnp.float32)

    b = np.moveaxis(series_posterior["b"], 1, -1)[:, :, list(covariate_index)]
    params = SeriesParams(
        log_scale=pool(log_scale),
        drift_scale=pool(series_posterior["drift_scale"]),
        phi_trend=pool(series_posterior["phi_trend"]),
        tau_trend=pool(series_posterior["tau_trend"]),
        b_avail=pool(series_posterior["b_avail"]),
        floor=pool(series_posterior["floor"]),
        sigma=pool(series_posterior["sigma"]),
        seasonal=pool(np.roll(series_posterior["seasonal"], dow0, axis=-1)),
        b=pool(b),
    )
    level = pool(init_level)
    return params, SeriesState(level=level, slope=jnp.zeros_like(level))
