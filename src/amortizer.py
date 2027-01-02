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
- `draw_warm_inputs()` chooses the warm series whose inputs a simulated window gets.
- `network_inputs()` lays a window out for the network, the same way for a
  simulated and for a real series: one row per day, left-padded to ``k_max``
  rows, with a mask of the observed rows. `lay_out_windows()` is its jitted part.
- `build_workflow()` assembles a ``bayesflow.BasicWorkflow``: a recurrent
  summary network that skips the padded rows through BayesFlow's
  ``summary_mask``, and a coupling flow.
- `summary_distances()` measures how far a window is from the simulations the
  network was trained on, in the space of its learned summaries.
"""

from collections.abc import Mapping
from functools import partial

import bayesflow as bf
import jax
import jax.numpy as jnp
import keras
import numpy as np
from jax import random
from jaxtyping import Array, Bool, Float, PRNGKeyArray, Shaped
from scipy.spatial.distance import cdist

from src.model import move_state_to_window_end, simulate_panel
from src.names import EFFECT_COORDINATES, TARGETS, Coordinate, Site, TrainingSet
from src.types import MultivariateNormalPrior, Windows


def simulate_windows(
    rng_key: PRNGKeyArray,
    inputs: Float[np.ndarray, " inputs duration series"],
    *,
    prior: MultivariateNormalPrior,
    k: int,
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
        for name, value in simulate_panel(rng_key, inputs, prior=prior).items()
    }
    theta = move_state_to_window_end(draw[Site.U], draw[Site.LEVEL][:k], draw[Site.SLOPE][:k])
    return Windows(theta=theta, sales=draw[Site.OBS][:k], future=draw[Site.OBS][k:])


@partial(jax.jit, static_argnames="k_max")
def lay_out_windows(
    asinh_sales: Float[Array, " k series"], inputs: Float[Array, " inputs k series"], *, k_max: int
) -> tuple[Float[Array, " series k_max channels"], Bool[Array, " series k_max"]]:
    """Stack the channels of context windows, pad them at the start and mark the observed rows.

    This is the jitted part of `network_inputs()`, which transforms the sales
    and checks the length of the window. It compiles once per shape and ``k_max``.

    Parameters
    ----------
    asinh_sales
        The transformed sales of the context window, shape ``(k, series)``.
        They become the first channel.
    inputs
        The model inputs of the same days, shape ``(input, k, series)``. They
        become the other channels, in the same order.
    k_max
        Number of rows of the output, at least ``k``.

    Returns
    -------
    tuple
        The channels ``(series, k_max, 1 + input)``, with the ``k`` days in the
        last rows and zeros before them, and the mask ``(series, k_max)``, true
        on the last ``k`` rows.
    """
    channels = jnp.concatenate([asinh_sales[None], inputs]).transpose(2, 1, 0)
    num_series, k, _ = channels.shape
    context = jnp.pad(channels, ((0, 0), (k_max - k, 0), (0, 0)))
    observed = jnp.broadcast_to(jnp.arange(k_max) >= k_max - k, (num_series, k_max))
    return context, observed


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
    k = sales.shape[0]
    if not 1 <= k <= k_max:
        msg = f"a context window needs between 1 and {k_max} days, got {k}"
        raise ValueError(msg)
    # The arcsinh of JAX differs from the one of NumPy in the last bit, which the networks read.
    context, observed = lay_out_windows(np.arcsinh(sales), inputs, k_max=k_max)
    return np.asarray(context), np.asarray(observed)


def draw_warm_inputs(
    rng_key: PRNGKeyArray, inputs: Float[Array, " inputs time warm"], *, num_series: int
) -> tuple[PRNGKeyArray, Float[Array, " inputs time series"]]:
    """Draw warm series with replacement and return their inputs.

    A simulated series gets the inputs that one warm series had, on all days
    and for all inputs together. `simulate_training_set()` maps this function
    over one key per context length with ``jax.vmap``.

    Parameters
    ----------
    rng_key
        The random key. One half of its split chooses the series.
    inputs
        The model inputs of the warm series, shape ``(input, time, warm)``.
    num_series
        Number of series to draw. It can exceed the number of warm series.

    Returns
    -------
    tuple
        The other half of the split, a key for the simulation of the drawn
        series, and their inputs, shape ``(input, time, num_series)``.
    """
    key_series, key_simulate = random.split(rng_key)
    series = random.choice(key_series, inputs.shape[-1], (num_series,))
    return key_simulate, inputs[:, :, series]


def simulate_training_set(
    rng_key: PRNGKeyArray,
    inputs: Float[np.ndarray, " inputs time series"],
    priors: Mapping[int, MultivariateNormalPrior],
    *,
    num_per_k: int,
) -> dict[str, Shaped[np.ndarray, " n ..."]]:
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

    Notes
    -----
    The simulation is one call per context length, without ``jit`` or ``vmap``.
    Both keep the random draws, but XLA then rounds the sales differently in
    the last bit, and a study run again would train on other numbers. The draw
    of the inputs only picks and copies values, so one call serves every length.
    """
    lengths = sorted(priors)
    k_max = lengths[-1]
    draw = jax.jit(jax.vmap(partial(draw_warm_inputs, num_series=num_per_k), in_axes=(0, None)))
    keys, drawn = draw(random.split(rng_key, len(lengths)), inputs[:, -k_max:])
    theta: list[Float[np.ndarray, " num_per_k dim"]] = []
    context: list[Float[np.ndarray, " num_per_k k_max channels"]] = []
    observed: list[Bool[np.ndarray, " num_per_k k_max"]] = []
    for key, recent, k in zip(keys, np.asarray(drawn), lengths, strict=True):
        window = recent[:, recent.shape[1] - k :]
        windows = simulate_windows(key, window, prior=priors[k], k=k)
        rows, mask = network_inputs(windows.sales, window, k_max=k_max)
        theta.append(windows.theta)
        context.append(rows)
        observed.append(mask)
    return {
        TrainingSet.THETA: np.concatenate(theta).astype(np.float32),
        TrainingSet.CONTEXT: np.concatenate(context),
        TrainingSet.OBSERVED: np.concatenate(observed),
        TrainingSet.K: np.repeat(lengths, num_per_k),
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


def train_workflow(
    workflow: bf.BasicWorkflow,
    training: Mapping[str, Shaped[np.ndarray, " n_training ..."]],
    validation: Mapping[str, Shaped[np.ndarray, " n_validation ..."]],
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


def summary_distances(
    estimator: bf.BasicEstimator,
    windows: Mapping[str, Shaped[np.ndarray, " series ..."]],
    reference: Mapping[str, Shaped[np.ndarray, " simulations ..."]],
) -> Float[np.ndarray, " series"]:
    """Measure how far each window is from a reference set in the learned summary space.

    This is the Mahalanobis distance of the out-of-distribution test of
    [Li et al. (2024)](https://arxiv.org/abs/2409.04332): the summaries of the
    reference windows give the mean and the covariance. BayesFlow's
    ``mahalanobis_distance`` returns the mean over a set of windows, and the
    test needs the distance of each one.

    Parameters
    ----------
    estimator
        A trained estimator.
    windows
        The network inputs of `network_inputs()` under the keys ``"context"``
        and ``"observed"``.
    reference
        Simulated windows under the same keys, for example the training
        simulations of one context length.

    Returns
    -------
    numpy.ndarray
        The distance of each window to the mean of the reference summaries.
    """
    keys = (TrainingSet.CONTEXT, TrainingSet.OBSERVED)
    summaries = np.asarray(estimator.summarize({key: windows[key] for key in keys}))
    cloud = np.asarray(estimator.summarize({key: reference[key] for key in keys}))
    inverse = np.linalg.pinv(np.cov(cloud, rowvar=False), hermitian=True)
    center = cloud.mean(axis=0, keepdims=True)
    return cdist(summaries, center, "mahalanobis", VI=inverse)[:, 0]


def forecast_from_draws(
    rng_key: PRNGKeyArray,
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
    return np.asarray(simulate_panel(rng_key, inputs, u=jnp.swapaxes(theta, 0, 1))[Site.OBS])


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
