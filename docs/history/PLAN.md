# Plan: small custom amortized models for cold-start retail forecasting under stockouts

## 0. The question

A hierarchical, availability-aware demand model (the `numpyro_forecast`
*fresh retail stockout* example) learns, per store-product series, a demand
level, weekly seasonality, promotion effects, and a **floored saturating
availability factor** that turns censored sales into a full-availability demand
forecast. The cost is that every new series (a new product, a new store) needs
the whole panel refit, and a series with a few days of history is weakly
identified on its own.

The idea: train a **small amortized posterior estimator** (BayesFlow, JAX
backend) on simulations from the *single-series* version of that generative
model, using either the original priors or the **population posterior** of the
fitted panel as the simulator's prior. At inference time a new series with
`k` days of history gets a full posterior over its interpretable parameters
(demand level, floor, saturation rate, noise, seasonality, promotion effects)
and a forecast — censored and counterfactual full-availability — in
milliseconds, no refit.

Why this is a showcase of *small custom models*: time-series foundation
models forecast the observed, censored sales. Covariate-aware ones (Chronos-2,
for instance) can condition on availability as a generic regressor and may
well be competitive on censored-sales accuracy; that is not the claim. What
they do not return is a posterior over the structural parameters (`floor`,
`b_avail`, the uncensored demand level), a counterfactual full-availability
demand forecast derived from a mechanism, or a prior learned from the
retailer's own fitted panel. The amortizer here is a few hundred thousand
parameters, trains on a laptop CPU, and answers exactly those questions.

> Revised after the adversarial review (`REVIEW_PLAN.md`): "cold start" means
> a slice of a running series, the simulator has a burn-in, inference is
> variational throughout (no MCMC, by decision), the population prior is a
> mixture that is never evaluated on the series that built it, the sales
> scores are conditional on realized availability, and every result is
> labelled synthetic. All numbers live in `RESULTS.md`.

## 1. Data

Source A (`--source huggingface`): `Dingdong-Inc/FreshRetailNet-50K`,
`data/train.parquet`, downloaded with `huggingface_hub` exactly as in the
example. Source B (`--source synthetic`): a schema-faithful generator
(`data/synthetic.py`) that emits the same long frame
(`store_id, product_id, dt, sale_amount, hours_sale, hours_stock_status,
stock_hour6_22_cnt, discount, activity_flag, holiday_flag, ...`) plus a hidden
`true_demand` column. The sandbox used to build this repository cannot reach
huggingface.co, so every number reported in `RESULTS.md` comes from source B.

Synthetic generator design (ground truth known, deliberately *not* the
single-series model the amortizer is trained on):

- Demand on the unit axis: random-walk level + damped slope + zero-sum weekly
  profile + store-pooled discount/activity/holiday effects + one panel-wide
  launch step on day 30 (mirrors 2024-04-27), times a per-series scale
  (log-normal, median ~5 units).
- Stockouts are **endogenous**: the daily probability of a stockout episode
  rises with demand relative to the series mean (sell-outs happen on good days,
  the EDA's documented endogeneity). Episodes are hour-level, persistent, and
  concentrated late in the day; label noise adds flagged night hours and makes
  ~15% of all-day-flagged days still record positive sales.
- Observed sales: `true_demand * factor(availability)` with a floor of ~0.04
  at zero availability, Gamma-shaped noise, rounded to 0.1 units, non-negative.
- Covariates: discount magnitude on ~half the days, activity blocks, holiday =
  weekends + one 5-day block.

Feature engineering ports the example's polars expressions as pure functions
(`data/features.py`): stockout hours, sales-weighted availability with a
global hourly profile, cleaned discount magnitude (placeholder `discount == 0`
→ no discount, clip at 1), per-series scaling on the training window only.

Panel (`data/panel.py`): top-N series by training-window sales → dense
`(time, series)` arrays in an `xarray.Dataset`, store index via
`np.unique(return_inverse=True)`, launch indicator, inputs tensor
`(input, time, series)` with `availability` first. A **series split** holds
out a share of series (`cold_share`, default 0.2) that the panel model never
sees: these are the cold-start test series.

## 2. Panel model (numpyro_forecast custom model)

`model/panel_model.py` reproduces the example's `make_fresh_retail_model`
exactly (damped trend, `innovations`, `markov_series`, `predict`,
`LocScaleReparam`, store-pooled coefficients, floored availability factor,
basal noise 0.02). `model/panel_fit.py` fits it with `SVI` + `AutoNormal` and
the optax one-cycle + `reduce_on_plateau` chain, draws the posterior with
`draw_posterior`, forecasts with `forecast`, and exports with `to_datatree`.
Evaluation uses `eval_crps` / `eval_coverage` against a seasonal-naive
baseline — the warm reference.

## 3. Single-series generative model (the simulator)

`model/series.py`:

- `SeriesParams` (static, per series): `log_scale, drift_scale, phi_trend,
  tau_trend, b_avail, floor, sigma, noise_loading, seasonal[7] (zero-sum),
  b[n_cov]`.
- `SeriesState`: `(level, slope)` at a point in time.
- `simulate_series(key, params, state0, covariates, dow0)` runs the dynamics
  for `duration` steps and returns scaled sales, raw sales, the latent path,
  the full-availability demand, and the terminal state. Observation noise is a
  **rectified Gaussian** (`max(mu + sigma_t * eps, 0)`), so simulated sales are
  non-negative like real sales. The same function produces training windows
  (`state0 = (init_level, 0)`) and forecasts (`state0 = inferred terminal
  state`).
- Unconstrained parameter vector for the neural posterior:
  `[log_scale, level_T, slope_T, log drift_scale, logit phi_trend, log
  tau_trend, log b_avail, logit floor, log sigma, log noise_loading,
  seasonal_free[6], b[n_cov]]` (19 + n_cov dims). Zero-sum seasonality uses an
  orthonormal basis of the zero-sum subspace (round-trip tested).

Including the terminal state `(level_T, slope_T)` in the inferred vector is
what makes the posterior directly usable for forecasting without a second
inference pass.

## 4. Priors for the simulator

`model/priors.py` exposes one protocol `sample(key, n, n_cov) -> SeriesParams`
with two implementations:

- `BasePrior`: the example's priors (`init_level ~ N(1, 0.5)`, `floor ~
  Beta(2, 18)`, `b_avail ~ LogNormal(1, 0.5)`, ... ; `b` drawn hierarchically
  through store-level loc/scale), plus `log_scale ~ Normal(log 5, 0.4)`.
- `PopulationPrior`: a Gaussian in unconstrained space fitted to the pooled
  per-series posterior draws of the panel fit (optionally variance-inflated).
  This is "the posterior of the forecasting model" turned into a prior for a
  new series; it preserves the cross-parameter correlations the panel learned.

## 5. Covariate windows

Covariates are exogenous and known, so simulation windows reuse real ones:
`CovariateWindowSampler` draws `(window, dow0)` pairs from a pool built from
the *training* series' covariate paths (availability, discount, activity,
holiday). A parametric fallback (`ParametricCovariateSampler`) exists for
tests and for running without any panel.

## 6. Amortizer (BayesFlow, JAX backend)

`amortized/dataset.py` simulates `n_sim` windows of length `k` with
`jax.vmap` and builds the BayesFlow dict:
`summary_variables` of shape `(n, k, 12)` with channels
`[log1p(sales), availability, discount, activity, holiday, dow one-hot(7)]`,
`inference_variables` of shape `(n, 19 + n_cov)`.

`amortized/estimator.py` builds `bf.BasicEstimator` with a
`TimeSeriesNetwork` summary network and a `CouplingFlow` inference network
(both standardized by the estimator), trains offline, saves/loads a `.keras`
file. `amortized/inference.py` maps posterior draws back to `SeriesParams` +
`SeriesState` and calls `simulate_series` with future covariates for the
forecast (`availability` as observed, or pinned to 1 for the counterfactual).

Two amortizers are trained with identical architecture: one on `BasePrior`,
one on `PopulationPrior`.

## 7. Evaluation

1. **Simulation-based diagnostics** on a held-out simulated test set:
   recovery, z-score/contraction, calibration ECDF, calibration error — using
   BayesFlow's diagnostics.
2. **Cold-start forecasting** on the held-out series: context = the `k` days
   before the test split, horizon = the 14 test days, known future covariates.
   Methods: amortized (base prior), amortized (population prior), per-series
   mean-field SVI on the same single-series model (base and population prior;
   the non-amortized route, approximate because it is mean-field), seasonal
   naive, availability-adjusted seasonal naive, prior predictive. Inference is
   variational throughout (no MCMC), as in the panel example. Metrics: CRPS and
   90% coverage in sale units (via `numpyro_forecast.evaluate`), MAE of the
   median, wall-clock per series.
3. **Warm vs cold** on training series: the panel model's forecast (76 days +
   pooling) vs the amortized forecast from the last `k` days.
4. **Counterfactual demand** (synthetic only): the full-availability forecast
   scored against the hidden `true_demand`, which no observed-sales forecaster
   can target.

## 8. Scripts, config, outputs

`scripts/00_make_data.py` → `01_fit_panel.py` → `02_build_prior.py` →
`03_train_amortizer.py --prior {base,population}` → `04_evaluate.py` →
`05_figures.py`; a `Makefile` chains them. `config.py` holds a frozen
`Config` dataclass with a `fast` preset for tests/CI and a `full` preset.
Everything is seeded; outputs go to `outputs/` (npz, parquet, keras, png,
json) and are summarized in `RESULTS.md`.

## 9. Engineering

- `src/amortized_stockout/` package (uv, `uv_build`), numpy docstrings.
- `jaxtyping` shapes on every array signature; runtime checks through
  `@jaxtyped(typechecker=beartype)` on the pure functions.
- `ruff` (lint + format) and `ty` clean; `pytest` with small functional
  units: feature expressions, panel building, availability factor invariants,
  parameter transforms round-trip, simulator shapes and invariants
  (availability 1 → factor 1, floor at 0, non-negative sales), forecast
  consistency, prior sampling, metrics, baselines, dataset building.

## 10. Known risks

- The synthetic stand-in shares structure with the simulator; results are an
  in-family check with deliberate misspecification, not a real-data claim.
- `phi_trend`, `tau_trend`, `drift_scale` are weakly identified from 14 days;
  the amortizer should return near-prior posteriors for them (the calibration
  check verifies it does so honestly).
- Scale identification: `log_scale` and `level_T` trade off; the
  `log1p(sales)` channel plus the prior resolve it, and the recovery plot
  shows how well.
- CPU budget: 2 cores. Panel SVI steps, simulation counts and epochs are
  reduced from the example's 60k steps; the config records what was run.
