r"""Amortized posterior of a new series with BayesFlow.

A network is trained once on simulations of the panel model and then returns,
for any new series with 1 to ``k_max`` days of sales, draws of

$$
\theta = (\log m, \ell_T, \delta_T, \text{static coordinates}),
$$

the log scale, the level and slope on the last day before the forecast origin
and the static coordinates of ``u``. This is the layout of the prior of a
series without history, so `forecast_from_draws()` continues the series over
the forecast days by running the model from $\theta$.

The pieces:

- `simulate_windows()` draws parameters and a sales window from the model with
  NumPyro's ``Predictive``, under the real inputs of warm series.
- `network_inputs()` lays a window out for the network, the same way for a
  simulated and for a real series: one row per day, left-padded to ``k_max``
  rows, with a mask of the observed rows.
- `build_workflow()` assembles a ``bayesflow.BasicWorkflow``: a recurrent
  summary network that skips the padded rows through BayesFlow's
  ``summary_mask``, and a coupling flow.
"""

from collections.abc import Mapping
from typing import NamedTuple

import bayesflow as bf
import jax
import keras
import numpy as np
from jax import random
from jaxtyping import Bool, Float

from src.model import Prior, end_of_window, simulate
from src.names import EFFECT_COORDINATES, TARGETS, Coordinate, Site, TrainingSet

Array = jax.Array


class Windows(NamedTuple):
    """Simulated series: parameters, the context window and the days after it.

    Attributes
    ----------
    theta
        The targets in `TARGETS` order, shape ``(series, dim)``: the log scale,
        the state on the last context day and the static coordinates.
    sales
        The simulated sales of the context window, shape ``(k, series)``.
    future
        The simulated sales of the days after the context, shape
        ``(horizon, series)``; ``horizon`` is zero when the inputs end with
        the context.
    """

    theta: Float[np.ndarray, " series dim"]
    sales: Float[np.ndarray, " k series"]
    future: Float[np.ndarray, " horizon series"]


def simulate_windows(
    rng_key: Array, inputs: Float[np.ndarray, " inputs duration series"], *, prior: Prior, k: int
) -> Windows:
    """Draw one series per column of ``inputs`` from the prior.

    Parameters
    ----------
    rng_key
        The random key.
    inputs
        The model inputs of the ``k`` context days followed by any number of
        later days, shape ``(input, duration, series)``.
    prior
        The prior of a series whose window starts ``k`` days before the origin
        (`~src.inference.population_prior`).
    k
        Number of context days.

    Returns
    -------
    Windows
        The targets, the context sales and the sales of the later days.
    """
    draw = {
        name: np.asarray(value[0])
        for name, value in simulate(rng_key, inputs, prior=prior).items()
    }
    theta = end_of_window(draw[Site.U], draw[Site.LEVEL][:k], draw[Site.SLOPE][:k])
    return Windows(theta=theta, sales=draw[Site.OBS][:k], future=draw[Site.OBS][k:])


def network_inputs(
    sales: Float[np.ndarray, " k series"],
    inputs: Float[np.ndarray, " inputs k series"],
    *,
    k_max: int,
) -> tuple[Float[np.ndarray, " series k_max channels"], Bool[np.ndarray, " series k_max"]]:
    """Lay context windows out for the summary network.

    One row per day and one channel for ``asinh(sales)`` followed by one per
    model input. Windows shorter than ``k_max`` are padded with zero rows at the
    start; the mask is true on the observed rows.

    Parameters
    ----------
    sales
        Sales of the context window in sale units, shape ``(k, series)``.
    inputs
        The model inputs of the same days, shape ``(input, k, series)``.
    k_max
        Number of rows of the output.

    Returns
    -------
    tuple
        The network input ``(series, k_max, 1 + input)`` and the mask
        ``(series, k_max)``.

    Raises
    ------
    ValueError
        If the window is empty or longer than ``k_max``.
    """
    k, num_series = sales.shape
    if not 1 <= k <= k_max:
        msg = f"a context window needs between 1 and {k_max} days, got {k}"
        raise ValueError(msg)
    channels = np.concatenate([np.arcsinh(sales)[None], inputs], axis=0).transpose(2, 1, 0)
    padding = (k_max - k, 0)
    context = np.pad(channels.astype(np.float32), ((0, 0), padding, (0, 0)))
    observed = np.pad(np.ones((num_series, k), dtype=bool), ((0, 0), padding))
    return context, observed


def simulate_training_set(
    rng_key: Array,
    inputs: Float[np.ndarray, " inputs time series"],
    priors: Mapping[int, Prior],
    *,
    num_per_k: int,
) -> dict[str, np.ndarray]:
    """Simulate windows of every context length and lay them out for training.

    For each ``k`` of ``priors``, ``num_per_k`` series are drawn under the
    inputs that randomly chosen warm series had on the last ``k`` days.

    Parameters
    ----------
    rng_key
        The random key.
    inputs
        The model inputs of the warm series up to the forecast origin, shape
        ``(input, time, series)``.
    priors
        The prior of each context length ``k``; the largest key is ``k_max``.
    num_per_k
        Number of simulated series per context length.

    Returns
    -------
    dict
        ``"theta"`` ``(n, dim)``, ``"context"`` ``(n, k_max, channels)``,
        ``"observed"`` ``(n, k_max)`` and ``"k"`` ``(n,)``, in the order of
        ``k``. BayesFlow shuffles the set at every epoch.
    """
    k_max = max(priors)
    theta: list[np.ndarray] = []
    context: list[np.ndarray] = []
    observed: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    keys = random.split(rng_key, len(priors))
    for key, (k, prior) in zip(keys, sorted(priors.items()), strict=True):
        key_series, key_simulate = random.split(key)
        series = np.asarray(random.choice(key_series, inputs.shape[-1], (num_per_k,)))
        window = inputs[:, inputs.shape[1] - k :][:, :, series]
        windows = simulate_windows(key_simulate, window, prior=prior, k=k)
        rows, mask = network_inputs(windows.sales, window, k_max=k_max)
        theta.append(windows.theta)
        context.append(rows)
        observed.append(mask)
        lengths.append(np.full(num_per_k, k))
    return {
        TrainingSet.THETA: np.concatenate(theta).astype(np.float32),
        TrainingSet.CONTEXT: np.concatenate(context),
        TrainingSet.OBSERVED: np.concatenate(observed),
        TrainingSet.K: np.concatenate(lengths),
    }


def build_workflow(
    *,
    seed: int,
    summary_dim: int = 32,
    hidden_dim: int = 128,
    flow_depth: int = 6,
    learning_rate: float = 5e-4,
) -> bf.BasicWorkflow:
    """Assemble the BayesFlow workflow of the amortized posterior.

    The summary network is a two-layer GRU that reads the days in order and
    skips the padded rows; the inference network is a coupling flow. Only the
    targets are standardized, so padded rows stay zero.

    Keras warns that the recurrent layers do not support masking. The mask
    does act: a test checks that the padded rows do not change the draws.

    Parameters
    ----------
    seed
        Seed of the network initialization and of the training order.
    summary_dim
        Size of the learned summary of a context window.
    hidden_dim
        Width of each recurrent layer.
    flow_depth
        Number of coupling layers.
    learning_rate
        The rate BayesFlow's default schedule warms up to, from a tenth of it,
        before its cosine decay.

    Returns
    -------
    bayesflow.BasicWorkflow
        The untrained workflow. It reads data with the keys ``"theta"``,
        ``"context"`` and ``"observed"``.
    """
    keras.utils.set_random_seed(seed)
    adapter = (
        bf.Adapter()
        .rename(TrainingSet.THETA, "inference_variables")
        .rename(TrainingSet.CONTEXT, "summary_variables")
        .rename(TrainingSet.OBSERVED, "summary_mask")
    )
    summary_network = bf.networks.RecurrentNetwork(
        summary_dim=summary_dim,
        hidden_dim=(hidden_dim, hidden_dim),
        recurrent_type="gru",
        bidirectional=False,
        time_embed_dim=16,
        dropout=0.05,
    )
    inference_network = bf.networks.CouplingFlow(
        depth=flow_depth, transform="affine", permutation="random", use_actnorm=True
    )
    return bf.BasicWorkflow(
        adapter=adapter,
        inference_network=inference_network,
        summary_network=summary_network,
        standardize="inference_variables",
        initial_learning_rate=learning_rate,
    )


def train(
    workflow: bf.BasicWorkflow,
    training: Mapping[str, np.ndarray],
    validation: Mapping[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int = 256,
) -> dict[str, list[float]]:
    """Train the workflow on a simulated set.

    Parameters
    ----------
    workflow
        The workflow of `build_workflow()`.
    training, validation
        Simulated sets of `simulate_training_set()`.
    epochs
        Number of passes over the training set.
    batch_size
        Number of simulated series per step.

    Returns
    -------
    dict
        The training and validation loss of each epoch, under ``"loss"`` and
        ``"val_loss"``.
    """
    keys = (TrainingSet.THETA, TrainingSet.CONTEXT, TrainingSet.OBSERVED)
    history = workflow.fit_offline(
        data={key: training[key] for key in keys},
        epochs=epochs,
        batch_size=batch_size,
        validation_data={key: validation[key] for key in keys},
        verbose=0,
    )
    return {name: [float(value) for value in values] for name, values in history.history.items()}


def sample_posterior(
    estimator: bf.BasicEstimator,
    context: Float[np.ndarray, " series k_max channels"],
    observed: Bool[np.ndarray, " series k_max"],
    *,
    num_draws: int,
    seed: int,
) -> Float[np.ndarray, " series draws dim"]:
    """Draw the amortized posterior of each series.

    Parameters
    ----------
    estimator
        A trained estimator: ``workflow.estimator`` or one loaded from disk.
    context, observed
        The network inputs of `network_inputs()`.
    num_draws
        Number of posterior draws per series.
    seed
        Seed of the draws.

    Returns
    -------
    numpy.ndarray
        Draws of `TARGETS`, shape ``(series, draws, dim)``.
    """
    conditions = {TrainingSet.CONTEXT: context, TrainingSet.OBSERVED: observed}
    return np.asarray(
        estimator.sample(num_samples=num_draws, conditions=conditions, seed=seed)[
            TrainingSet.THETA
        ]
    )


def forecast_from_draws(
    rng_key: Array,
    theta: Float[np.ndarray, " series draws dim"],
    inputs: Float[np.ndarray, " inputs horizon series"],
) -> Float[np.ndarray, " draws horizon series"]:
    """Continue each series over the forecast days from its posterior draws.

    Parameters
    ----------
    rng_key
        The random key.
    theta
        Draws of `TARGETS` for each series, shape ``(series, draws, dim)``.
    inputs
        The model inputs of the forecast days, shape ``(input, horizon, series)``.

    Returns
    -------
    numpy.ndarray
        Sales draws in sale units, shape ``(draws, horizon, series)``.
    """
    return np.asarray(simulate(rng_key, inputs, u=np.swapaxes(theta, 0, 1))[Site.OBS])


def demand_level(theta: Float[np.ndarray, " *batch dim"]) -> Float[np.ndarray, " *batch"]:
    """Return the expected daily demand at the origin, in sale units.

    The scale times the sum of the level and the launch effect, at full
    availability and before the weekday and promotion effects. The data
    identify this product. They do not identify its factors one by one: the
    scale trades off against the level, and after the launch date the launch
    effect is a constant added to the level.

    Parameters
    ----------
    theta
        Vectors in `TARGETS` order.

    Returns
    -------
    numpy.ndarray
        The demand level of each vector.
    """
    level = theta[..., TARGETS.index(Coordinate.LEVEL)]
    launch = theta[..., TARGETS.index(EFFECT_COORDINATES[-1])]
    return np.asarray(np.exp(theta[..., TARGETS.index(Coordinate.LOG_SCALE)]) * (level + launch))
