"""The cold-start experiment: the cold series' data and every forecasting method.

A cold series is one the panel fit never saw. Its context is the last ``k``
training days (a slice of a running series) and its forecast covers the 14
test days given the realized future covariates, availability included, so
sales forecasts are conditional on realized availability. Methods that infer
a posterior also forecast the counterfactual expected demand at full
availability, scored against the synthetic data's hidden true demand.

Every method returns a `Forecast`; `Forecast.scores` reduces it to
`amortized_stockout.evaluation.scoring.DailyScores`, from which every
reported number is aggregated.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Bool, Float, Int

from amortized_stockout.amortized.dataset import summary_features
from amortized_stockout.amortized.estimator import sample_ensemble
from amortized_stockout.amortized.inference import draws_to_posterior, forecast_posterior
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, weekday_of
from amortized_stockout.evaluation import baselines
from amortized_stockout.evaluation.scoring import MIN_SCALE, DailyScores
from amortized_stockout.model.hier_prior import HierarchicalPrior
from amortized_stockout.model.priors import SeriesPrior
from amortized_stockout.model.reference_vi import ReferenceConfig, fit_reference
from amortized_stockout.model.series import SEASON_PERIOD, simulate_series_batch
from amortized_stockout.typing import Key

STOCKOUT_THRESHOLD: float = 0.5
"""A context day with availability below this is a severe stockout day."""


def _store_labels(panel: Panel) -> Int[np.ndarray, " n_series"]:
    """Store label of each series of a panel."""
    return np.asarray([panel.store_ids[i] for i in panel.store_index], dtype=np.int64)


@dataclass(frozen=True)
class ColdStartData:
    """Context and test windows of the cold series.

    Attributes
    ----------
    series_ids
        Series labels.
    y_context, cov_context, dow0_context
        The ``k``-day context: sales (sale units), inputs (availability first)
        and the weekday of its first day.
    y_test, cov_test, dow0_test
        The horizon: observed sales, realized inputs, weekday of the first day.
    demand_test
        Hidden true demand over the horizon (synthetic data), else ``None``.
    demand_origin
        Hidden true demand on the last context day, else ``None``.
    training_scale
        Mean sales over the training window per series (the scoring
        normalizer; never an input to a method).
    store_id
        Store label of each series.
    t_train
        Panel day of the first test day; the context starts at ``t_train - k``.
    """

    series_ids: list[str]
    y_context: Float[np.ndarray, " n_series k"]
    cov_context: Float[np.ndarray, " n_series k n_inputs"]
    dow0_context: Int[np.ndarray, " n_series"]
    y_test: Float[np.ndarray, " n_series horizon"]
    cov_test: Float[np.ndarray, " n_series horizon n_inputs"]
    dow0_test: Int[np.ndarray, " n_series"]
    demand_test: Float[np.ndarray, " n_series horizon"] | None
    demand_origin: Float[np.ndarray, " n_series"] | None
    training_scale: Float[np.ndarray, " n_series"]
    store_id: Int[np.ndarray, " n_series"]
    t_train: int

    @property
    def n_series(self) -> int:
        """Number of series."""
        return len(self.series_ids)

    @property
    def context_length(self) -> int:
        """Days of context ``k``."""
        return int(self.y_context.shape[1])

    @property
    def horizon(self) -> int:
        """Forecast horizon."""
        return int(self.y_test.shape[1])

    @property
    def first_day(self) -> int:
        """Panel day of the first context day."""
        return self.t_train - self.context_length

    @property
    def stockout_in_context(self) -> Bool[np.ndarray, " n_series"]:
        """Whether the context contains at least one severe stockout day."""
        if self.context_length == 0:
            return np.zeros(self.n_series, dtype=bool)
        return self.cov_context[:, :, 0].min(axis=1) < STOCKOUT_THRESHOLD

    @property
    def low_volume(self) -> Bool[np.ndarray, " n_series"]:
        """Series selling less than `MIN_SCALE` units per day on average."""
        return self.training_scale < MIN_SCALE

    @property
    def dow_origin(self) -> Int[np.ndarray, " n_series"]:
        """Weekday of the last context day (the forecast origin)."""
        return (self.dow0_context + self.context_length - 1) % SEASON_PERIOD

    def strata(self) -> dict[str, Bool[np.ndarray, " n_series"]]:
        """The reporting strata (``all`` first)."""
        stockout = self.stockout_in_context
        return {
            "all": np.ones(self.n_series, dtype=bool),
            "stockout_in_context": stockout,
            "no_stockout_in_context": ~stockout,
            "low_volume": self.low_volume,
            "regular_volume": ~self.low_volume,
        }


def make_coldstart_data(
    panel: Panel, feature_names: tuple[str, ...], context_length: int
) -> ColdStartData:
    """Cut the last ``context_length`` training days and the test window out of a panel.

    ``context_length=0`` is the day-0 cold start: an empty context.
    """
    if not 0 <= context_length <= panel.t_train:
        msg = f"context_length={context_length} must be in [0, t_train={panel.t_train}]."
        raise ValueError(msg)
    inputs = np.transpose(panel.inputs(feature_names), (2, 1, 0))  # (series, time, input)
    sales = panel.values(schema.COL_SALES).T
    t0, t1 = panel.t_train - context_length, panel.t_train
    demand = panel.values(schema.COL_TRUE_DEMAND).T if panel.has_true_demand else None
    return ColdStartData(
        series_ids=list(panel.series_ids),
        y_context=sales[:, t0:t1].astype(np.float32),
        cov_context=inputs[:, t0:t1, :].astype(np.float32),
        dow0_context=np.full(panel.n_series, weekday_of(panel.dates[t0]), dtype=np.int64),
        y_test=sales[:, t1:].astype(np.float32),
        cov_test=inputs[:, t1:, :].astype(np.float32),
        dow0_test=np.full(panel.n_series, weekday_of(panel.dates[t1]), dtype=np.int64),
        demand_test=None if demand is None else demand[:, t1:].astype(np.float32),
        demand_origin=None if demand is None else demand[:, t1 - 1].astype(np.float32),
        training_scale=panel.scale().astype(np.float32),
        store_id=_store_labels(panel),
        t_train=panel.t_train,
    )


@dataclass(frozen=True)
class Forecast:
    """Forecast samples of one method for every cold series.

    Attributes
    ----------
    name
        Method label.
    sales
        Sales samples given realized availability ``(n_series, n_samples, horizon)``.
    demand
        Expected full-availability demand samples, or ``None``.
    theta
        Posterior draws of the inference vector, or ``None``.
    seconds
        Wall-clock for all series (a second, compiled call where it compiles).
    seconds_first
        Wall-clock of the first call (compilation included).
    """

    name: str
    sales: Float[np.ndarray, " n_series n_samples horizon"]
    demand: Float[np.ndarray, " n_series n_samples horizon"] | None
    theta: Float[np.ndarray, " n_series n_samples n_targets"] | None
    seconds: float
    seconds_first: float

    def scores(self, data: ColdStartData) -> DailyScores:
        """Reduce to daily scores against the realized sales (and true demand)."""
        return DailyScores.from_samples(
            self.name,
            data.series_ids,
            self.sales,
            data.y_test,
            demand=self.demand,
            demand_test=data.demand_test,
            seconds=self.seconds,
        )


def forecasts_from_theta(
    key: Key, theta: Float[np.ndarray, " n_series n_samples n_targets"], data: ColdStartData
) -> tuple[np.ndarray, np.ndarray]:
    """Sales (realized availability) and expected-demand samples from posterior draws.

    One key drives both, so each draw's sales and counterfactual demand share
    their latent path; the demand samples are the posterior of the *expected*
    full-availability demand (no observation noise), the quantity the hidden
    true demand of the synthetic data is.
    """
    sales, demand = forecast_posterior(
        key, draws_to_posterior(theta), data.cov_test, data.dow0_test
    )
    return np.asarray(sales), np.asarray(demand)


def _timed[T](run: Callable[[], T], repeat: bool) -> tuple[T, float, float]:
    """Run ``run`` once (or twice, timing the second, compiled call)."""
    t0 = time.perf_counter()
    out = run()
    first = time.perf_counter() - t0
    if not repeat:
        return out, first, first
    t0 = time.perf_counter()
    out = run()
    return out, time.perf_counter() - t0, first


def amortized_forecast(
    estimators: list,
    data: ColdStartData,
    *,
    k_max: int,
    name: str,
    n_samples: int,
    key: Key,
    seed: int = 0,
    repeat: bool = True,
) -> Forecast:
    """Amortized posterior (pooled over replicates) and forecasts from a context of any length.

    Parameters
    ----------
    estimators
        Trained estimators; one is a single network, several an ensemble.
    data
        Cold-start data with a context of ``k <= k_max`` days.
    k_max
        The estimators' padded length.
    name
        Method label.
    n_samples
        Posterior draws per series (split across replicates).
    key
        PRNG key of the forecast simulation.
    seed
        Posterior sampling seed.
    repeat
        Time a second, compiled call.

    Returns
    -------
    Forecast
        Samples, posterior draws and timings.
    """
    x = np.asarray(
        summary_features(data.y_context, data.cov_context, data.dow0_context, k_max=k_max)
    )

    def run() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = sample_ensemble(estimators, x, num_samples=n_samples, seed=seed)
        sales, demand = forecasts_from_theta(key, theta, data)
        return theta, sales, demand

    (theta, sales, demand), seconds, first = _timed(run, repeat)
    return Forecast(name, sales, demand, theta, seconds, first)


def reference_forecast(
    prior: HierarchicalPrior,
    data: ColdStartData,
    cfg: ReferenceConfig,
    *,
    name: str,
    key: Key,
) -> Forecast:
    """Per-series VI under the prior with the context filtered exactly (`fit_reference`)."""
    loc, scale = prior.as_normal()
    k_fit, k_fc = jax.random.split(key)

    def run() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta, _ = fit_reference(
            k_fit,
            loc,
            scale,
            data.cov_context,
            data.dow0_context,
            data.y_context,
            first_day=data.first_day,
            cfg=cfg,
        )
        sales, demand = forecasts_from_theta(k_fc, theta, data)
        return theta, sales, demand

    (theta, sales, demand), seconds, first = _timed(run, repeat=False)
    return Forecast(name, sales, demand, theta, seconds, first)


def day0_forecast(
    prior: SeriesPrior, data: ColdStartData, *, name: str, n_samples: int, key: Key
) -> Forecast:
    """The day-0 forecast: the prior's predictive run from panel day 0 to the horizon."""
    n = data.n_series
    k_prior, k_sim = jax.random.split(key)

    def run() -> tuple[np.ndarray, np.ndarray]:
        params, state0 = prior.sample(k_prior, n * n_samples)
        path = simulate_series_batch(
            jax.random.split(k_sim, n * n_samples),
            params,
            state0,
            jnp.repeat(jnp.asarray(data.cov_test), n_samples, axis=0),
            jnp.repeat(jnp.asarray(data.dow0_test), n_samples),
            burn_in=data.t_train,
        )
        return (
            np.asarray(path.y_raw).reshape(n, n_samples, -1),
            np.asarray(path.demand_raw).reshape(n, n_samples, -1),
        )

    (sales, demand), seconds, first = _timed(run, repeat=False)
    return Forecast(name, sales, demand, None, seconds, first)


def baseline_forecasts(
    data: ColdStartData, *, n_samples: int, rng: np.random.Generator
) -> list[Forecast]:
    """The model-free baselines: seasonal naive, plain and on availability-adjusted sales."""
    t0 = time.perf_counter()
    naive = baselines.seasonal_naive_samples(
        data.y_context, data.horizon, n_samples=n_samples, rng=rng, period=SEASON_PERIOD
    )
    t_naive = time.perf_counter() - t0
    t0 = time.perf_counter()
    adjusted = baselines.availability_adjusted_seasonal_naive_samples(
        data.y_context,
        data.cov_context[:, :, 0],
        data.cov_test[:, :, 0],
        n_samples=n_samples,
        rng=rng,
        period=SEASON_PERIOD,
    )
    t_adj = time.perf_counter() - t0
    return [
        Forecast("seasonal_naive", naive, None, None, t_naive, t_naive),
        Forecast("seasonal_naive_adjusted", adjusted, None, None, t_adj, t_adj),
    ]


def sibling_forecast(
    train_panel: Panel, data: ColdStartData, *, name: str, n_samples: int, rng: np.random.Generator
) -> Forecast:
    """The model-free day-0 baseline: training sales of the store's panel series by weekday."""
    t0 = time.perf_counter()
    sales = baselines.store_sibling_samples(
        train_panel.values(schema.COL_SALES)[: train_panel.t_train].T,
        _store_labels(train_panel),
        train_panel.dow0,
        data.store_id,
        data.dow0_test,
        data.horizon,
        n_samples=n_samples,
        rng=rng,
    )
    seconds = time.perf_counter() - t0
    return Forecast(name, sales, None, None, seconds, seconds)


def sibling_counts(train_panel: Panel, data: ColdStartData) -> Int[np.ndarray, " n_series"]:
    """Number of panel-training series in each cold series' store (``0``: a new store)."""
    train_stores = _store_labels(train_panel)
    return np.asarray([(train_stores == s).sum() for s in data.store_id], dtype=np.int64)
