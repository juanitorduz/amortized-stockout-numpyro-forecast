"""Everything the applications notebook shows, computed once from a fitted `Study`.

`Analysis` re-runs dynestyx's filter and smoother for a subset of posterior
draws and derives the forecasts and decisions from them. Each quantity is a
cached property, computed on first use, so the notebook only reads them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from amortized_stockout.applications import decisions
from amortized_stockout.applications.filtering import (
    DrawParams,
    Predictive,
    StatePath,
    filter_states,
    observation_terms,
    one_step_moments,
    predict_observation,
    simulate_horizon,
    update_states,
)
from amortized_stockout.applications.study import Study, model_inputs
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.evaluation import baselines, metrics
from amortized_stockout.model.observation import availability_factor

UNDERAGE: float = 1.0
"""Margin lost per unit of unmet demand (relative units)."""

OVERAGE: float = 0.5
"""Cost of a unit ordered and not sold (a perishable written off)."""

ALERT_LEVEL: float = 0.005
"""An alert fires when the recorded sales are below the forecast's 0.5% quantile."""

PRIOR_FITS: tuple[str, ...] = ("kalman", "kalman_example_prior")
"""The filtered fits that differ only in the availability-curve prior."""

AVAILABILITY_BINS: tuple[float, ...] = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
"""Availability bins of the empirical sales-to-demand ratio."""


@dataclass
class Analysis:
    """Filtered states, forecasts and decisions of a study's fits.

    Attributes
    ----------
    study
        The fitted study.
    draws
        Posterior draws used (the first ``draws`` of each fit).
    seed
        Seed of the forecast simulations and the phantom-inventory injection.
    """

    study: Study
    draws: int = 100
    seed: int = 0

    # --- data ---

    @property
    def panel(self) -> Panel:
        """The panel the study was fitted on (training window, then test window)."""
        return self.study.panel

    @property
    def t_train(self) -> int:
        """Training days."""
        return self.panel.t_train

    @property
    def horizon(self) -> int:
        """Test days."""
        return self.panel.horizon

    @cached_property
    def scale(self) -> np.ndarray:
        """Training-window mean sales per series (sale units per scaled unit)."""
        return self.panel.scale()

    @cached_property
    def sales(self) -> np.ndarray:
        """Sales ``(days, series)`` over both windows."""
        return self.panel.values(schema.COL_SALES)

    @cached_property
    def availability(self) -> np.ndarray:
        """Sales-weighted availability ``(days, series)``."""
        return self.panel.values(schema.COL_AVAILABILITY)

    @cached_property
    def true_demand(self) -> np.ndarray:
        """The generator's hidden demand ``(days, series)``."""
        if not self.panel.has_true_demand:
            msg = "The applications are scored against the synthetic true demand."
            raise ValueError(msg)
        return self.panel.values(schema.COL_TRUE_DEMAND)

    @cached_property
    def covariates(self) -> jax.Array:
        """Model inputs over both windows."""
        return model_inputs(self.panel, self.study.feature_names)

    @cached_property
    def covariates_naive(self) -> jax.Array:
        """Model inputs with availability pinned to one (the naive fit's view)."""
        return model_inputs(self.panel, self.study.feature_names, naive=True)

    def scaled(self, sales: np.ndarray) -> jax.Array:
        """Sales ``(days, series)`` on the model's scaled axis."""
        return jnp.asarray(sales / self.scale, dtype=jnp.float32)

    def params(self, fit: str) -> DrawParams:
        """The first `draws` posterior draws of a fit."""
        return DrawParams.from_fit(self.study.fits[fit].params, self.draws)

    # --- states ---

    @property
    def prior_fits(self) -> tuple[str, ...]:
        """The fits of `PRIOR_FITS` in the study."""
        return tuple(fit for fit in PRIOR_FITS if fit in self.study.fits)

    @cached_property
    def smoothed(self) -> dict[str, StatePath]:
        """RTS-smoothed states over the training window, per filtered fit (`prior_fits`)."""
        t = self.t_train
        y = self.scaled(self.sales)[:t]
        return {
            fit: filter_states(self.params(fit), self.covariates[:, :t], y, smooth=True)
            for fit in self.prior_fits
        }

    @cached_property
    def filtered(self) -> StatePath:
        """Filtered states over both windows: the state after each day's sales."""
        return filter_states(self.params("kalman"), self.covariates, self.scaled(self.sales))

    @cached_property
    def filtered_naive(self) -> StatePath:
        """The naive fit's filtered states over both windows (availability ignored)."""
        return filter_states(
            self.params("kalman_naive"), self.covariates_naive, self.scaled(self.sales)
        )

    # --- the random walk, filtered vs sampled ---

    @cached_property
    def demand_paths(self) -> dict[str, np.ndarray]:
        """Expected demand ``(draws, series, t_train)`` in sale units over the training window.

        Filtered fits: from the smoothed level; ``latent``: from the sampled level paths.
        """
        t = self.t_train
        out: dict[str, np.ndarray] = {}
        for fit, path in self.smoothed.items():
            terms = observation_terms(self.params(fit), self.covariates[:, :t], day0=0)
            level = np.asarray(path.mean[..., 0] + terms.offset)
            out[fit] = level * self.scale[None, :, None]
        latent = self.study.fits["latent"]
        if latent.level_path is not None:
            params = self.params("latent")
            terms = observation_terms(params, self.covariates[:, :t], day0=0)
            level = np.swapaxes(latent.level_path[: self.draws], 1, 2)  # (draws, series, t)
            out["latent"] = (level + np.asarray(terms.offset)) * self.scale[None, :, None]
        return out

    # --- forecasts of the test window ---

    def _test_slice(self, predictive_days: int) -> slice:
        """Test days within a one-step forecast that covers days ``1 .. days - 1``."""
        return slice(self.t_train - 1, predictive_days)

    @cached_property
    def demand_daily(self) -> np.ndarray:
        """Demand forecasts updated daily ``(samples, series, horizon)`` in sale units."""
        predictive = one_step_moments(
            self.params("kalman"), self.filtered, self.covariates, day0=0, target="demand"
        ).scaled(self.scale)
        samples = predictive.sample(jax.random.PRNGKey(self.seed), per_draw=5)
        return np.asarray(samples[:, :, self.t_train - 1 :])

    def _fixed_origin(self, fit: str, target: str, availability: float | None = None) -> np.ndarray:
        """Forecast paths from the filtered state at the forecast origin, in sale units."""
        path = self.filtered_naive if fit == "kalman_naive" else self.filtered
        covariates = self.covariates_naive if fit == "kalman_naive" else self.covariates
        origin_mean, origin_cov = path.day(self.t_train - 1)
        paths = simulate_horizon(
            jax.random.PRNGKey(self.seed + 1),
            self.params(fit),
            origin_mean,
            origin_cov,
            covariates[:, self.t_train :],
            day0=self.t_train,
            target=target,
            availability=availability,
        )
        return np.maximum(np.asarray(paths), 0.0) * self.scale[None, None, :]

    @cached_property
    def demand_fixed(self) -> dict[str, np.ndarray]:
        """Two-week demand forecasts from the origin ``(draws, series, horizon)``, per fit."""
        return {
            fit: np.swapaxes(self._fixed_origin(fit, "demand"), 1, 2)
            for fit in ("kalman", "kalman_naive")
        }

    @cached_property
    def seasonal_naive_demand(self) -> np.ndarray:
        """Seasonal naive on sales, the usual stand-in for demand ``(samples, series, horizon)``."""
        rng = np.random.default_rng(self.seed)
        samples = baselines.seasonal_naive_samples(
            self.sales[: self.t_train].T, self.horizon, n_samples=500, rng=rng
        )
        return np.swapaxes(samples, 0, 1)

    @cached_property
    def sales_scenarios(self) -> dict[str, np.ndarray]:
        """Two-week sales forecasts ``(draws, horizon, series)``: as realized, and in stock."""
        return {
            "realized availability": self._fixed_origin("kalman", "sales"),
            "always in stock": self._fixed_origin("kalman", "sales", availability=1.0),
        }

    # --- decisions ---

    @property
    def test_demand(self) -> np.ndarray:
        """True demand over the test window ``(series, horizon)``."""
        return self.true_demand[self.t_train :].T

    @cached_property
    def ordering_policies(self) -> dict[str, np.ndarray]:
        """Demand forecasts each ordering policy orders against ``(samples, series, horizon)``."""
        return {
            "filtered model, updated daily": self.demand_daily,
            "filtered model, two-week forecast": self.demand_fixed["kalman"],
            "same model ignoring availability": self.demand_fixed["kalman_naive"],
            "seasonal naive on sales": self.seasonal_naive_demand,
        }

    @cached_property
    def lost_sales(self) -> dict[str, np.ndarray]:
        """Units lost over the training window per series.

        Model draws ``(draws, series)`` per filtered fit (`prior_fits`), then
        the heuristic and the truth ``(series,)``.
        """
        t = self.t_train
        sales, availability = self.sales[:t], self.availability[:t]
        out = {
            fit: decisions.lost_sales(self.demand_paths[fit], sales, availability)
            for fit in self.prior_fits
        }
        out["heuristic"] = decisions.naive_lost_sales(sales, availability)
        out["truth"] = decisions.true_lost_sales(self.true_demand[:t], sales, availability)
        return out

    # --- the availability curve ---

    @cached_property
    def availability_curves(self) -> dict[str, np.ndarray]:
        """Fitted availability factor on a grid ``(series, grid)`` per filtered fit.

        Each series' curve is its posterior mean over the draws; ``"grid"``
        holds the availability values.
        """
        grid = np.linspace(0.0, 1.0, 51)
        out: dict[str, np.ndarray] = {"grid": grid}
        for fit in self.prior_fits:
            params = self.params(fit)
            factor = availability_factor(
                jnp.asarray(grid, dtype=jnp.float32)[None, None, :],
                params.b_avail[..., None],
                params.floor[..., None],
            )
            out[fit] = np.asarray(factor).mean(axis=0)
        return out

    @cached_property
    def empirical_availability_curve(self) -> dict[str, np.ndarray]:
        """Sales over true demand per availability bin (training window): the truth.

        Returns the bin centres (mean availability in the bin), the ratios and
        the number of series-days per bin.
        """
        t = self.t_train
        a, sales, demand = self.availability[:t], self.sales[:t], self.true_demand[:t]
        edges = np.asarray(AVAILABILITY_BINS)
        index = np.clip(np.digitize(a, edges[1:-1]), 0, len(edges) - 2)
        centres, ratios, counts = [], [], []
        for i in range(len(edges) - 1):
            mask = index == i
            centres.append(float(a[mask].mean()))
            ratios.append(float(sales[mask].sum() / demand[mask].sum()))
            counts.append(int(mask.sum()))
        return {
            "availability": np.asarray(centres),
            "ratio": np.asarray(ratios),
            "count": np.asarray(counts),
        }

    @cached_property
    def availability_value(self) -> dict[str, np.ndarray]:
        """Extra units over the test window if always in stock: model draws and the truth."""
        t = self.t_train
        scenarios = self.sales_scenarios
        truth = np.where(
            self.availability[t:] < decisions.STOCKOUT,
            self.true_demand[t:] - self.sales[t:],
            0.0,
        ).sum(axis=0)
        return {
            "model": decisions.availability_value(
                scenarios["realized availability"], scenarios["always in stock"]
            ),
            "truth": truth,
        }

    # --- phantom inventory ---

    @cached_property
    def phantom(self) -> decisions.PhantomInjection:
        """Phantom-inventory events injected into the test window of 40 series."""
        return decisions.inject_phantom_inventory(
            self.sales,
            self.availability,
            start=self.t_train,
            n_series=40,
            rng=np.random.default_rng(self.seed + 2),
        )

    @cached_property
    def phantom_predictive(self) -> Predictive:
        """Each day's sales forecast from the day before, filtering the sales with the events.

        The filter runs on the injected sales, as it would in production;
        covers days ``1 .. days - 1`` on the scaled axis.
        """
        y = self.scaled(self.phantom.sales)
        params = self.params("kalman")
        path = filter_states(params, self.covariates, y)
        return one_step_moments(params, path, self.covariates, day0=0)

    @cached_property
    def phantom_lower_tail(self) -> np.ndarray:
        """``P(Y <= y)`` of each day's sales under the previous day's forecast ``(days, series)``.

        Day 0 has no forecast (``nan``).
        """
        y = self.scaled(self.phantom.sales)
        tail = np.asarray(self.phantom_predictive.cdf(y[1:].T)).T  # (days - 1, series)
        return np.concatenate([np.full((1, tail.shape[1]), np.nan), tail], axis=0)

    @cached_property
    def monitor(self) -> dict[str, np.ndarray]:
        """The daily production loop over the test window, on the sales with the events.

        Each day: forecast today's sales from yesterday's state, alert if the
        recorded sales are improbably low (``P(Y <= y) < ALERT_LEVEL``), then
        update the state, skipping the day if it raised an alert so that a
        suspected phantom-inventory day does not drag the level down.
        Returns the lower-tail probabilities, alerts and 90% forecast bands
        ``(days, series)`` (``nan`` before the test window).
        """
        params = self.params("kalman")
        y = self.scaled(self.phantom.sales)
        t = self.t_train
        mean, cov = filter_states(params, self.covariates[:, :t], y[:t]).last()
        total, n_series = y.shape
        tail = np.full((total, n_series), np.nan)
        lo = np.full((total, n_series), np.nan)
        hi = np.full((total, n_series), np.nan)
        key = jax.random.PRNGKey(self.seed + 4)
        for day in range(t, total):
            predictive = predict_observation(
                params, mean, cov, self.covariates[:, day : day + 1], day0=day
            )
            p_low = np.asarray(predictive.cdf(y[day : day + 1].T))[:, 0]
            tail[day] = p_low
            samples = predictive.scaled(self.scale).sample(jax.random.fold_in(key, day), 10)
            band = np.quantile(np.maximum(np.asarray(samples)[:, :, 0], 0.0), [0.05, 0.95], axis=0)
            lo[day], hi[day] = band
            alarm = p_low < ALERT_LEVEL
            step = update_states(
                params,
                mean,
                cov,
                self.covariates[:, day : day + 1],
                y[day : day + 1],
                day0=day,
                skip=alarm[None, :],
            )
            mean, cov = step.last()
        return {"lower_tail": tail, "alert": tail < ALERT_LEVEL, "lo": lo, "hi": hi}

    @cached_property
    def alert_rules(self) -> dict[str, np.ndarray]:
        """Alerts per rule ``(days, series)``: the filtered forecast, and a sales-drop rule."""
        t = self.t_train
        drop = decisions.zero_sales_rule(self.phantom.sales, self.sales[t - 28 : t])
        return {
            "daily monitor (skips alerted days)": self.monitor["alert"],
            "filtered forecast (learns from every day)": self.phantom_lower_tail < ALERT_LEVEL,
            "sales below 20% of the 4-week mean": drop,
        }

    # --- the production loop ---

    def daily_update_check(self, days: int = 7) -> dict[str, float]:
        """Filter up to ``days`` before the end, then update one day at a time.

        Returns the largest difference from filtering the whole window at once
        (means and covariances) and the time of one daily update for every
        series and draw once compiled.
        """
        params = self.params("kalman")
        y = self.scaled(self.sales)
        total = y.shape[0]
        start = total - days
        path = filter_states(params, self.covariates[:, :start], y[:start])
        mean, cov = path.last()
        timings, means, covs = [], [], []
        for t in range(start, total):
            t0 = time.perf_counter()
            step = update_states(
                params, mean, cov, self.covariates[:, t : t + 1], y[t : t + 1], day0=t
            )
            jax.block_until_ready(step.mean)
            timings.append(time.perf_counter() - t0)
            mean, cov = step.last()
            means.append(mean)
            covs.append(cov)
        batch = self.filtered
        return {
            "days updated": float(days),
            "max |mean difference|": float(
                jnp.abs(jnp.stack(means, axis=2) - batch.mean[:, :, start:]).max()
            ),
            "max |cov difference|": float(
                jnp.abs(jnp.stack(covs, axis=2) - batch.cov[:, :, start:]).max()
            ),
            "seconds per daily update (all series, all draws)": float(np.median(timings[1:])),
            "series": float(y.shape[1]),
            "draws": float(params.n_draws),
        }

    @cached_property
    def forecast_accuracy_by_horizon(self) -> dict[str, np.ndarray]:
        """Demand CRPS per test day (scaled by the training mean): daily vs two-week forecasts."""
        truth = self.test_demand
        scale = np.maximum(self.scale, 1.0)[:, None]
        out = {}
        for name, samples in (
            ("updated daily", self.demand_daily),
            ("two-week forecast from the origin", self.demand_fixed["kalman"]),
        ):
            crps = metrics.crps(np.swapaxes(samples, 0, 1), truth) / scale
            out[name] = crps.mean(axis=0)
        return out
