"""Building, training, saving and loading the BayesFlow neural posterior estimator.

The estimator maps a left-padded context window (`amortized_stockout.amortized.dataset`)
through a unidirectional GRU summary network to a coupling flow over the
inference vector. Replicates (`EstimatorConfig.seed`) differ in their
initialisation and data order; `sample_ensemble` pools their posteriors.

BayesFlow and Keras are imported where they are used, so that importing the
configuration (or the reporting layer) does not load them. Keras must run on
the JAX backend; `configure_backend` sets the environment variable (the
package does so on import too) before ``keras`` is first imported.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float

if TYPE_CHECKING:
    import bayesflow as bf


def configure_backend() -> None:
    """Select the JAX backend for Keras (must run before importing ``keras``)."""
    os.environ.setdefault("KERAS_BACKEND", "jax")


@dataclass(frozen=True)
class EstimatorConfig:
    """Architecture and training settings.

    Attributes
    ----------
    summary_dim
        Dimension of the learned summary statistics.
    filters
        Convolutional filters of the time-series summary network.
    recurrent_dim
        Hidden units of the GRU in the summary network.
    flow_depth
        Number of coupling layers.
    flow_width
        Width of each coupling subnet's hidden layers.
    epochs
        Training epochs over the offline set.
    batch_size
        Minibatch size.
    learning_rate
        Peak learning rate of the cosine-decayed Adam optimizer.
    validation_split
        Share of the training set held out for validation.
    seed
        Seed of the network initialisation and the training data order.
    """

    summary_dim: int = 32
    filters: int = 32
    recurrent_dim: int = 64
    flow_depth: int = 5
    flow_width: int = 128
    epochs: int = 25
    batch_size: int = 256
    learning_rate: float = 1e-3
    validation_split: float = 1 / 16
    seed: int = 0


def build_estimator(cfg: EstimatorConfig) -> bf.BasicEstimator:
    """Build the (uncompiled, unbuilt) estimator.

    Parameters
    ----------
    cfg
        Architecture settings (``cfg.seed`` seeds Keras before the build).

    Returns
    -------
    bf.BasicEstimator
        A time-series summary network feeding an affine coupling flow; the
        inference and summary variables are standardized by the estimator.
    """
    configure_backend()
    import bayesflow as bf
    import keras

    keras.utils.set_random_seed(cfg.seed)
    adapter = bf.Adapter().to_array().convert_dtype("float64", "float32")
    summary_network = bf.networks.TimeSeriesNetwork(
        summary_dim=cfg.summary_dim,
        filters=cfg.filters,
        recurrent_dim=cfg.recurrent_dim,
        skip_steps=1,
        # One direction: with left-padded variable-length contexts a backward
        # GRU would end its pass on the padding (review of the v2 plan, 3.1).
        bidirectional=False,
    )
    inference_network = bf.networks.CouplingFlow(
        depth=cfg.flow_depth,
        subnet_kwargs={"widths": (cfg.flow_width, cfg.flow_width)},
    )
    return bf.BasicEstimator(
        adapter=adapter,
        inference_network=inference_network,
        summary_network=summary_network,
        standardize=["inference_variables", "summary_variables"],
    )


def train_estimator(
    estimator: bf.BasicEstimator,
    data: dict[str, np.ndarray],
    cfg: EstimatorConfig,
    *,
    verbose: int = 0,
) -> dict[str, list[float]]:
    """Train the estimator offline on a simulated set.

    Parameters
    ----------
    estimator
        From `build_estimator`.
    data
        ``{"summary_variables": ..., "inference_variables": ...}``.
    cfg
        Training settings.
    verbose
        Keras verbosity.

    Returns
    -------
    dict[str, list[float]]
        The Keras history (``loss`` and, when validated, ``val_loss``).
    """
    n = data["inference_variables"].shape[0]
    # Keep every batch full-shaped (one compile per shape on the JAX backend):
    # the validation size is rounded to a multiple of the batch size.
    n_val = round(cfg.validation_split * n / cfg.batch_size) * cfg.batch_size
    train = {k: v[: n - n_val] for k, v in data.items()}
    validation = {k: v[n - n_val :] for k, v in data.items()} if n_val > 0 else None
    steps = max(1, (n - n_val) // cfg.batch_size) * cfg.epochs
    import bayesflow as bf
    import keras

    schedule = keras.optimizers.schedules.CosineDecay(cfg.learning_rate, steps, alpha=0.05)
    estimator.compile(optimizer=keras.optimizers.Adam(schedule))
    dataset = bf.OfflineDataset(
        data=train, batch_size=cfg.batch_size, adapter=estimator.adapter, drop_last=True
    )
    kwargs: dict[str, object] = {}
    if validation is not None:
        kwargs["validation_data"] = bf.OfflineDataset(
            data=validation, batch_size=cfg.batch_size, adapter=estimator.adapter, drop_last=True
        )
    history = estimator.fit(dataset=dataset, epochs=cfg.epochs, verbose=verbose, **kwargs)
    return {k: [float(x) for x in v] for k, v in history.history.items()}


def sample_posterior(
    estimator: bf.BasicEstimator,
    summary_variables: Float[np.ndarray, " batch context channels"],
    *,
    num_samples: int,
    seed: int = 0,
) -> Float[np.ndarray, " batch num_samples n_targets"]:
    """Draw posterior samples of the inference vector for each window.

    Parameters
    ----------
    estimator
        A trained estimator.
    summary_variables
        Context windows featurized with `summary_features`.
    num_samples
        Posterior draws per window.
    seed
        Sampling seed.

    Returns
    -------
    Float[np.ndarray, "batch num_samples n_targets"]
        Posterior draws on the inference (unconstrained) scale.
    """
    inputs = {"summary_variables": np.asarray(summary_variables, dtype=np.float32)}
    draws = estimator.sample(num_samples=num_samples, conditions=inputs, seed=seed)
    return np.asarray(draws["inference_variables"], dtype=np.float32)


def sample_ensemble(
    estimators: list[bf.BasicEstimator],
    summary_variables: Float[np.ndarray, " batch context channels"],
    *,
    num_samples: int,
    seed: int = 0,
) -> Float[np.ndarray, " batch num_samples n_targets"]:
    """Pool posterior draws of several replicates (an equal-weight mixture).

    ``num_samples`` is split evenly across the replicates (the remainder goes
    to the first ones), so the ensemble costs what one estimator costs.
    """
    counts = [num_samples // len(estimators)] * len(estimators)
    for i in range(num_samples - sum(counts)):
        counts[i] += 1
    parts = [
        sample_posterior(est, summary_variables, num_samples=count, seed=seed + i)
        for i, (est, count) in enumerate(zip(estimators, counts, strict=True))
    ]
    return np.concatenate(parts, axis=1)


def save_estimator(estimator: bf.BasicEstimator, path: str | Path) -> None:
    """Save a trained estimator to a ``.keras`` file."""
    estimator.save(str(path))


def load_estimator(path: str | Path) -> bf.BasicEstimator:
    """Load an estimator saved with `save_estimator`."""
    configure_backend()
    import bayesflow  # noqa: F401 - registers BayesFlow's serializable classes
    import keras

    return keras.saving.load_model(str(path))
