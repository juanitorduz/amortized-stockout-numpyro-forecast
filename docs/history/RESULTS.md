# Results

> **Every number below is from synthetic data.** The build environment could
> not reach huggingface.co, so FreshRetailNet-50K was replaced by a
> schema-faithful synthetic stand-in (`data/synthetic.py`) that reproduces the
> dataset's structure: hourly stockout labels with label noise, endogenous
> sell-outs, a sales-weighted availability feature with a positive empirical
> floor, promotion/holiday covariates and a panel-wide launch step. **No
> foundation model was run.** The claim this repository supports is about
> *what the amortizer returns* (a posterior over the availability mechanism
> and a counterfactual demand forecast, in milliseconds, for a series the
> panel never saw), not about beating anything on censored-sales accuracy.
> Inference is variational throughout (no MCMC). All numbers reproduce with
> `make all`; `outputs/full/summary.md` holds the raw tables and
> `outputs/full/figures/` the figures. Two reviews shaped what is reported:
> `REVIEW_PLAN.md` (plan) and `REVIEW_CODE.md` (code, with a resolution table).

## 1. Setup

| | |
|---|---|
| Data | 600 synthetic store-product series × 90 days (2024-03-28 to 2024-06-25), 145 stores; 76 training days + 14 test days. 54% of days have availability ≥ 0.99, 3.7% have exactly zero availability, and 13% of those zero days still record positive sales (empirical floor 0.036 of demand), close to the real dataset's 15% and 0.037. |
| Series split | 300 panel-training series (the only ones the panel model and the population prior ever see), 60 cold-validation, **240 cold-test** (reported). The split is random over the 600 series, so cold series live in known stores and are, like the real example's panel, high-volume series: this is the "new product in an existing store" scenario, not "new store". |
| Panel model | The `numpyro_forecast` fresh-retail model verbatim (damped-trend level, zero-sum weekly profile, store-pooled discount/activity/holiday/launch effects, floored saturating availability factor, Normal likelihood with basal noise 0.02), `AutoNormal` SVI from `init_to_median` with the one-cycle Adam + `reduce_on_plateau` chain of *Forecasting Hierarchical Models – Part III*, 40 000 steps, **252 s** on 2 CPU cores. Warm reference on its own training series' test window: CRPS 1.32 (seasonal naive 2.11), 90%-interval coverage 0.89. |
| Single-series simulator | The per-series slice of that model with a rectified-Gaussian observation (`max(mu + sigma eps, 0)`), 28 burn-in days before the 14-day context so the window is a slice of a running series, optional endogenous availability. |
| Priors | `base`: the panel model's priors. `population`: a 4-component Gaussian mixture in unconstrained space fitted to the 150 000 pooled per-series posterior draws of the panel (300 series × 500 draws), the weekly profile rotated to weekday order and the launch coefficient folded into the level. |
| Amortizer | BayesFlow 2.1, JAX backend: `TimeSeriesNetwork` (conv + bidirectional GRU, 64 units, summary dim 32) → 5-layer affine `CouplingFlow` (width 128), 323 568 parameters, inputs and targets standardized. Inputs: per-day `[log1p(sales), availability, discount, activity, holiday, sin/cos weekday]`. Targets (19 dims): unconstrained statics + the terminal `(level, slope)`. 32 768 simulated windows, 40 epochs, **6–6.5 min** per amortizer on 2 CPU cores. Three amortizers: `base`, `population`, `population_endogenous`. |
| Non-amortized comparator | The same single-series model as a NumPyro program (same prior, same burn-in, same rectified-Gaussian density; the prior-predictive moments of both are checked equal in `tests/test_consistency.py`), **mean-field** `AutoNormal` SVI per series, vectorized over series with `jax.vmap`, 10 000 one-cycle steps from `init_to_median`. Approximate by construction (no posterior correlations); 7–9% of the series' ELBOs were still falling at the end of the run. |
| Cold start | Context = the last 14 training days of a held-out series; horizon = the 14 test days with **realized** future covariates, availability included. Sales scores are therefore conditional on realized availability (a nowcast of sales given availability). The counterfactual forecast pins availability to 1, is the posterior of the *expected* demand path (no observation noise), and is scored against the hidden true expected demand. |
| Scores | CRPS in sale units and scaled by the series' training-window mean (floored at 1 unit), 90% central-interval coverage, median absolute error, interval width; paired bootstrap over series (2 000 replicates) against `amortized_base`; strata by a *severe* stockout day in the context (availability < 0.5; 48% of cold-test contexts) and by volume (8 series sell < 1 unit/day). |

## 2. Simulation-based diagnostics (1 000 held-out simulated windows per amortizer)

Calibration errors (median absolute gap between nominal and empirical
interval coverage over all 20 targets) range **0.003–0.021** and posterior
z-scores **−0.24 to 0.22** for all three amortizers: within the simulator the
posteriors are calibrated and unbiased. Contraction (median over windows,
relative to each amortizer's own prior) says what 14 days identify:

| quantity (unconstrained) | base | population | note |
|---|---|---|---|
| `log_demand_last = log_scale + log(level_last)` | 0.96 | 0.99 | the identified product; recovery `r` = 0.89–0.96 |
| `level_last` / `log_scale` separately | 0.92 / 0.55 | 0.87 / 0.92 | the split is prior-driven: which one "contracts" depends on which prior is tighter |
| `slope_last` | 0.59 | 0.62 | |
| `b_holiday`, `b_activity` | 0.56, 0.37 | 0.58, 0.47 | holidays and activity blocks recur inside 14 days |
| `log_sigma` | 0.25 | 0.26 | |
| `logit_floor` | 0.13 | 0.21 | windows **with** a severe stockout day: 0.14 (base) / **0.57** (population); without: 0.13 / 0.10 |
| `log_b_avail` | 0.00 | 0.10 | the saturation rate is not learned from 14 days |
| `logit_phi_trend`, `log_drift_scale`, `log_tau_trend`, `b_discount`, seasonal | ≤ 0.16 | ≤ 0.50 (prior-driven) | essentially **no information gained**; the population prior's contraction here reflects its own narrowness, not the data |

The stratified `floor` numbers are the honest version of "an interpretable
posterior over the stockout floor": it exists only for series whose context
contains a severe stockout day, and only once the prior has been narrowed by
the panel; the base prior `Beta(2, 18)` is about as informative as 14 days of
data on their own.

## 3. Cold-start forecasts on the 240 cold-test series

Scaled CRPS (lower is better), 90%-interval coverage, the scaled CRPS of the
counterfactual expected-demand forecast against the hidden true demand, and
the wall-clock for all 240 series after compilation (500 posterior draws and
the forecast simulation each).

| method | CRPS (units) | CRPS scaled | coverage | demand CRPS scaled | seconds, 240 series (warm / first call) |
|---|---|---|---|---|---|
| amortized, population prior | 1.385 | **0.211** | 0.907 | **0.174** | 2.0 / 2.0 |
| amortized, population prior, endogenous availability | 1.392 | 0.213 | 0.899 | 0.177 | 2.0 / 2.0 |
| mean-field SVI per series, population prior | 1.402 | 0.217 | 0.922 | 0.175 | 18.7 / 30.7 |
| amortized, base prior | 1.461 | 0.222 | 0.935 | 0.176 | 2.0 / 9.7 |
| mean-field SVI per series, base prior | 1.477 | 0.226 | 0.951 | 0.187 | 22.0 / 46.6 |
| seasonal naive, availability-adjusted (severe days imputed) | 2.030 | 0.302 | 0.725 | – | 0.02 |
| seasonal naive | 2.746 | 0.394 | 0.719 | – | 0.02 |
| prior predictive, population (no data) | 3.246 | 0.633 | 0.817 | 0.667 | – |
| prior predictive, base (no data) | 3.471 | 0.635 | 0.982 | 0.661 | – |

Paired bootstrap over series of the scaled-CRPS difference to
`amortized_base` (negative = better than the base amortizer):

| method | sales: mean diff [95% CI] | series better | demand: mean diff [95% CI] |
|---|---|---|---|
| amortized, population | **−0.010 [−0.015, −0.006]** | 68% | −0.002 [−0.013, +0.009] |
| amortized, population, endogenous | **−0.009 [−0.014, −0.004]** | 68% | +0.001 [−0.009, +0.012] |
| SVI, population | −0.005 [−0.010, +0.000] | 61% | −0.001 [−0.010, +0.010] |
| SVI, base | +0.004 [−0.000, +0.009] | 45% | +0.011 [+0.000, +0.022] |
| seasonal naive, availability-adjusted | +0.080 [+0.068, +0.093] | 17% | – |
| seasonal naive | +0.172 [+0.155, +0.191] | 8% | – |

Stratified (scaled CRPS, sales): with a severe stockout day in the context —
amortized population 0.226, SVI population 0.231, amortized base 0.240, SVI
base 0.247, adjusted naive 0.316, naive 0.458; without — 0.198, 0.203, 0.204,
0.206, 0.289, 0.334. The ordering is the same in both strata; the
structure-free baselines lose most where the context is censored. The 8
low-volume series (< 1 unit/day) contribute almost nothing in sale units
(CRPS 0.02–0.04 for every model); the regular-volume stratum reproduces the
overall table.

The 60 cold-validation series (never used for any decision; every knob was
fixed in `config.py` beforehand) give the same picture: scaled CRPS 0.207 /
0.209 / 0.218 for the three amortizers, 0.32–0.38 for the naive baselines.

## 4. Warm vs cold on the panel's own 300 training series

| forecaster | history used | CRPS (units) | CRPS scaled | coverage | time for the batch |
|---|---|---|---|---|---|
| panel model (hierarchical, 76 days, store pooling) | 76 days | **1.322** | **0.218** | 0.889 | 252 s refit |
| base amortizer, cold context | last 14 days | 1.419 | 0.233 | 0.935 | 3.2 s warm / 10.8 s incl. compile |

The warm hierarchical fit keeps a 7% CRPS edge over the cold amortizer on
the panel's own series, as it should: 62 more days plus pooling across
stores buy sharper intervals (width 7.5 vs 10.1 units). The cold amortizer
is what you have for a series the panel never saw, at 1/80 of the refit
time. (Only the base amortizer is used here: the population prior was built
from these very series.)

## 5. Takeaways

1. **The amortizer does the job it was built for.** For a series the panel
   never saw, from 14 days of history, it returns a calibrated (within the
   simulator) posterior over the single-series model and both a sales
   forecast and a counterfactual expected-demand forecast, for 240 series in
   about **2 seconds** (≈8 ms per series, 500 posterior draws plus the
   forecast simulation), against 19–22 s for vectorized mean-field SVI of the
   same model and 252 s for a panel refit. The counterfactual demand forecast
   tracks the hidden true demand with scaled CRPS 0.17, a quantity no
   observed-sales forecaster is scored on
   (`figures/coldstart_forecast_fans.png`: on zero-availability days the
   sales forecast drops to zero while the expected-demand forecast stays
   with the true demand).
2. **Amortized ≈ per-series variational inference, at 10× the speed.**
   Against mean-field SVI on the identical model and prior, the amortized
   posteriors forecast at least as well (sales CRPS difference ≤ 0.005
   scaled, intervals overlapping or excluding zero in the amortizer's favour)
   and their availability-factor posteriors overlap
   (`figures/coldstart_factor_posteriors.png`). The coupling flow represents
   the scale/level and floor/saturation correlations that mean-field VI
   ignores, and it never needs the convergence care SVI needs on 14 points
   (`init_to_median`, 10k steps, and still 7–9% of series not converged).
3. **The panel posterior is a better prior for new series than the model's
   own priors, for sales.** Training the amortizer on the population prior
   improves scaled sales CRPS by 0.010 (CI excludes zero), narrows the
   intervals (width 8.3 vs 10.9 units at coverage 0.91 vs 0.94), and makes
   the floor posterior informative on contexts with stockouts (contraction
   0.57 vs 0.14). On the counterfactual demand the two priors tie (−0.002
   [−0.013, 0.009]): the demand level is identified by the data under either
   prior.
4. **Endogenous stockouts in the simulator do not matter here.** The
   `population_endogenous` amortizer (availability drawn from the simulated
   demand path, as in the generator) is indistinguishable from the exogenous
   one (0.213 vs 0.211 scaled CRPS). The information the stockout *pattern*
   carries about demand is small next to the sales themselves, at least for
   this generator's endogeneity strength.
5. **Be honest about what 14 days identify.** Contraction is ≈0 for the
   trend-dynamics parameters, the saturation rate and the seasonal profile;
   the recovery plots show the `log_scale`/`level_last` ridge (only the
   product is learned). The outputs are calibrated *within the simulator*,
   which simulation-based calibration can check; calibration on data can only
   be read off the coverage of the cold-test forecasts (0.90–0.94 at nominal
   0.90).
6. **The population prior is a prior over what mean-field SVI believed.** The
   panel fit shrinks the weekly profile (amplitude 0.02 vs 0.09 on the scaled
   axis in the generator) and the regression effects (discount 0.27 vs
   ≈0.75), and its `phi_trend` sits at 0.37 against a generator median of
   0.8: known mean-field pathologies with hierarchical scales, inherited by
   the population prior. It still helps the amortizer because the level,
   scale and floor populations it carries are right; a full-rank guide or a
   longer schedule for the panel would make it better.
7. **Structure-free baselines lose by construction** on a censored target:
   seasonal naive copies stockout days into the forecast; adjusting by
   availability and imputing severe days helps (0.302 vs 0.394) but still
   under-covers (0.73). That is a statement about the mechanism, not about any
   particular competitor.

## 6. What foundation models would and would not give you

A covariate-aware zero-shot forecaster (Chronos-2, for instance) can be fed
`availability` as a known future covariate and may well be competitive on
the censored-sales CRPS; that comparison was not run
(`scripts/06_fm_baseline.py` is a stub) and nothing here claims it would be
won. What such a model does not return, because it has no mechanism to return
it from: a posterior over the floor and saturation rate, an uncensored demand
level, a counterfactual expected-demand forecast derived from pinning
availability to one, or a prior learned from the retailer's own fitted panel.
The amortizer here is 0.3M parameters, trains in 6 minutes on a laptop CPU,
and answers those questions for a new series in milliseconds. Foundation
models can of course be fine-tuned or extended; the point is that the custom
model's questions are the ones the business asks (what to order), and a
small amortized model answers them directly.

## 7. Room for improvement

- **Run it on the real data** (`scripts/00_make_data.py --source huggingface`
  with the 1 000-series panel of the example). The synthetic generator shares
  the simulator's structure (floor in the bulk of `Beta(2, 18)`, the same
  factor shape up to the hour-level mechanism); the real test of the prior
  and of misspecification is the real stockout labels and the real launch.
- **A better panel fit** to build the population prior from: a full-rank or
  structured guide (the mean-field shrinkage of the weekly profile and of the
  promotion effects is visible), or a longer schedule; and the hierarchical
  predictive for the store-pooled coefficients when the new series' store is
  known.
- **A foundation-model baseline** on the censored-sales task (stub in
  `scripts/06_fm_baseline.py`), and a per-series summary-space
  misspecification score (`bayesflow.diagnostics.metrics
  .summary_space_comparison`) so prior-data conflict on a new product is
  detected rather than silently absorbed.
- **Variable context lengths** (one amortizer per `k`, or a mask channel;
  `TimeSeriesNetwork` has no mask support), a "new store" split that holds
  out whole stores, and a stress generator (level shifts, negative-binomial
  counts, promotion carry-over) evaluated without retraining.
- **Model refinements shared with the example's next steps:** a strictly
  positive observation model in the panel (the simulator already rectifies),
  a learned endogeneity strength, a Student-t or scale-mixture noise.
- **Engineering:** three seeds for the final configuration, cold timings per
  method in fresh processes, a `fast` CI job (`make all PRESET=fast` runs in
  about 5 minutes), GPU presets (everything is JAX, so `jax[cuda12]` is the
  only change).

## 8. Challenges met along the way

- **No access to the dataset.** Solved with a generator that reproduces the
  EDA statistics of the example (share of all-day stockouts 3.7% vs 3.8%,
  positive sales on those days 13% vs 15%, floor 0.036 vs 0.037, 97% of sales
  in 6:00–22:00 vs 95%), with hourly, endogenous, noisy labels so that the
  availability feature and the floor arise from a mechanism rather than being
  planted.
- **The simulator's initial state.** The first design started every window
  at "birth" (`slope = 0`, `level ~ N(1, 0.5)`) while the evaluation windows
  are mid-series slices; the plan review caught it and the fix was a burn-in
  period that both the simulator and the NumPyro reference program apply, so
  they remain the same joint distribution (tested).
- **Two silent axis conventions.** The panel indexes its weekly profile by
  panel day, the simulator by weekday: pooled seasonal draws were rotated by
  three days until the code review caught it (now rolled by `dow0`, with a
  test that the panel model and the simulator agree). The first covariate
  window pool transposed the time and series axes; a unit test failed before
  the full run reached that stage.
- **Mean-field SVI on short windows is fragile.** With NumPyro's default
  `init_to_uniform`, both the panel fit (ELBO 17.3k after 30k steps vs 16.4k
  after 15k from the medians) and the per-series fits (stranded on the
  `log_scale`/`level` ridge) under-converged; `init_to_median` plus the
  one-cycle schedule fixed both. The amortizer never had this problem.
- **The launch step and the level.** The panel carries the launch in a
  coefficient the single-series model does not have; pooling the panel
  posterior naively gave a population prior whose level was the *pre*-launch
  level. Folding the launch coefficient into the level before fitting the
  mixture fixed the prior-data conflict.
- **Scoring the counterfactual.** The first evaluation scored noisy
  counterfactual *sales* against the noiseless true demand; the code review
  caught it, and the demand score is now the posterior of the expected demand
  path (0.17 scaled CRPS rather than 0.23).
- **Timing hygiene.** `jax.jit` inside a function recompiles on every call,
  and rebuilding the SVI object per call re-traces it; the first "warm"
  measurements were not warm. The jitted simulators and the SVI fitter are
  now built once; both cold and warm timings are reported.
- **Type checking JAX + NumPyro.** `ty` sees `numpyro.sample` as a broad
  union; a one-line `sample()` helper that returns `jax.Array` keeps the
  models readable and the checker clean. `jaxtyping` annotations check
  per-example shapes under `vmap` and batched ones outside it, which is why
  the containers are annotated with `"..."` leading dimensions (a ruff
  "unsafe fix" once stripped those quotes into bare `...`, which only works
  by accident).
