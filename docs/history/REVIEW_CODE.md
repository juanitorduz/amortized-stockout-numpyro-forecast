# Code review: amortized-stockout

Scope: `src/amortized_stockout/`, `scripts/`, `tests/`, checked against the `outputs/full` artifacts
(pipeline finished during the review). `uv run pytest -q`: 37 passed. Severity ranked within each
section. Everything below was verified by reading the code and, where noted, by a short snippet.

---

## A. Confirmed bugs

### A1. Seasonal profile pooled into the population prior is phase-shifted by `dow0` days (high)

- `src/amortized_stockout/model/panel_model.py:125` indexes `seasonal` by *panel day index*
  (`periodic_repeat(seasonal.T, duration)` starts at `t = 0`), while the simulator and the
  reference model index it by *weekday* (`series.py:326`, `series_reference.py:155`:
  `params.seasonal[day_of_week(dow0, duration)]`, Monday = 0).
- `priors.py:273` (`pooled_panel_draws`) copies the panel's `seasonal` draws verbatim into the
  `PopulationPrior`. The panel starts on a Thursday (`dow0 = 3`), so entry `j` of the panel
  profile is weekday `(j + 3) % 7`; the simulator reads it as weekday `j`. Every window simulated
  under the population prior (and the `svi_population` reference) therefore carries a weekly profile
  rotated by three days relative to the population it was learned from.
- Checked on `outputs/full/panel_posterior.npz`: mean per-series correlation between the posterior
  seasonal profile and the true-demand weekly profile is 0.35 when both are indexed by panel day,
  -0.07 after rotating the profile by `dow0`. The effect on scores is small only because the panel
  shrank seasonality to amplitude ~0.017 (see C7), which is its own problem.
- Fix: in `pooled_panel_draws` take `panel.dow0` and `np.roll(seasonal, dow0, axis=-1)` (so that
  `weekday w` reads `panel[(w - dow0) % 7]`), or make the panel model weekday-indexed:
  `seasonal_rep = seasonal.T[day_of_week(dow0, duration)]`. Add a test that the panel model with a
  known `seasonal` and `dow0` produces the same `mu` as `simulate_series` with the same parameters.
- Also `panel_model.py:125`: `seasonal.T` reverses *all* axes; it is only correct because
  `Predictive` vmaps over the sample axis. Use `jnp.swapaxes(seasonal, -1, -2)`.

### A2. Population prior's initial state is the panel's day-0 level, with the launch step dropped (high)

- `priors.py:277` pools `init_level` (level at panel day 0, pre-launch), and `config.py:100-102`
  drops `post_ramp` from the single-series features (`covariate_index` keeps 3 of 4), so the
  +0.25 launch effect (`b[:, 3]` posterior mean 0.25 on the scaled axis, i.e. ~25% of an average
  day) that the panel attributes to `post_ramp` from day 30 onward does not exist in the simulator.
- Cold-start contexts are days 62-76 (post-launch). The simulator starts at `init_level` (mean 0.81
  across series), runs 42 unobserved steps with `drift_scale ~ exp(-4.7)` (sd over 42 days ≈ 0.06)
  and lands ~0.25 below the population it is meant to represent. The amortizer absorbs this through
  `log_scale` (its contraction jumps from 0.49 under the base prior to 0.88 under the population
  prior), so the forecast of `log_demand_last` survives, but the posteriors over `log_scale` and
  `level_last` separately, which the write-up presents as interpretable, are biased by
  construction.
- `scripts/01_fit_panel.py:90-100` computes and saves `level_last`/`slope_last` and
  `scripts/02_build_prior.py:33-34` pops and discards them.
- Fix (either): keep `post_ramp` as a known covariate of the single-series model (it is a calendar
  feature, known for cold series too); or pool the panel level at day
  `t_train - burn_in - context_length` (= 34) from `init_level + cumsum(drift)[:34] +
  cumsum(slope)[:34]` as `state0.level`, and the slope at day 34 as `state0.slope` (the prior's
  `slope = 0` at `state0` is then also wrong: the panel's `slope_last` is non-zero).

### A3. `hash(kind)` seeds the simulation; it is salted per process (medium)

- `scripts/03_train_amortizer.py:67`: `jax.random.PRNGKey(cfg.seed + hash(kind) % 1000)`.
  Python's `str.__hash__` is randomized per interpreter (verified: 578, 306, 267 in three runs).
  The simulated training and SBC test sets of every amortizer differ run to run; "everything is
  seeded" is false for steps 3-4, and the `population` vs `population_endogenous` comparison is
  confounded by a different simulation draw.
- Fix: `zlib.crc32(kind.encode())` or a fixed dict `{"base": 0, "population": 1, ...}`.

### A4. `Float[Array, ...]` (bare Ellipsis) in the `SeriesParams`/`SeriesState` annotations (low, latent)

- `series.py:49-66`: `Float[Array, ...]` with a literal `...` instead of the string `"..."`.
  Under `from __future__ import annotations` the class builds, but evaluating the annotation
  fails: `typing.get_type_hints(SeriesParams)` raises
  `AttributeError: 'ellipsis' object has no attribute 'strip'` (verified). Nothing currently
  resolves these hints (beartype only `isinstance`-checks NamedTuples), so it works by accident;
  any deep check, dataclass transform, doc tooling or a future jaxtyping will break. `SeriesPath`
  uses the correct string form.
- Fix: `Float[Array, "..."]`.

### A5. `simulate_series_batch` re-traces and recompiles on every call (low, perf/timing)

- `series.py:377-384`: a fresh `lambda` inside `jax.jit(jax.vmap(...))` each call means a new
  function identity and a full retrace + XLA compile per call. Called twice per training script and
  twice per prior-predictive. `inference.py:85` similarly re-wraps `jax.jit(_simulate_over_series)`
  per call (cheaper, trace cache keyed on the inner function, but still not free). The
  "simulated 32768 windows in 9.7 s" number includes a compile.
- Fix: build the jitted function once at module level keyed on `(burn_in, endogenous)` with
  `functools.lru_cache`/`partial` + `static_argnames`.

### A6. Counterfactual "demand" forecasts are noisy sales, scored against the noiseless expected demand (medium, evaluation)

- `coldstart.py:160-169` (`_forecasts_from_posterior`) and `coldstart.py:311-316` take
  `path.y_raw` (rectified Gaussian *sales* under availability 1) and discard `path.demand_raw`
  (the expected full-availability demand that `forecast_posterior` already returns). The synthetic
  `true_demand` (`synthetic.py:138`) is the *expectation* `mu * scale`, with no observation noise.
- CRPS against a deterministic target penalizes the observation-noise spread of every method
  equally in expectation, but it is not the quantity the text claims ("counterfactual demand vs
  hidden true demand"); the proper forecast of `true_demand` is the posterior of `demand_raw`.
  `ForecastResult.demand` docstring even says "sales samples". Reported `demand_crps_scaled`
  (0.22-0.26) is therefore an upper bound on the demand CRPS, and the amortizer/SVI ranking on it
  can flip once the noise is removed (sharper methods gain more).
- Fix: use the second return value of `forecast_posterior` for the demand score (and, for the
  prior predictive, `path.demand_raw`); keep the noisy version as "counterfactual sales" if wanted.

---

## B. Probable issues to verify

- **B1. Rectified-Gaussian reference likelihood** (`series_reference.py:166-174`): density
  `Normal(mu, sigma_t).log_prob(y / scale) - log_scale` for `y > 0` (Jacobian correct) and mass
  `logcdf(-mu / sigma_t)` at `y == 0` match the simulator (`series.py:336`). Prior-predictive
  moments of `theta` from the NumPyro program and from `simulate_series_batch` agree
  (`level_last` sd 2.36 vs 2.46, `slope_last` sd 0.099 vs 0.100 with 20k draws; same burn-in
  handling). Not a bug; but note the simulator produces exact zeros on 22.6% of days at
  availability 0.7 under the base prior (wide `sigma`, `init_level ~ N(1, 0.5)` allowing negative
  levels), whereas the synthetic data has zeros essentially only on full stockouts. The reference
  fit on real contexts therefore spends a lot of its likelihood on the point mass; check the share
  of exact zeros in cold-test contexts vs the simulated set.
- **B2. `seconds_cold` for the second and third amortizer is not cold** (`04_evaluate.py:69-81`):
  the forecast jit (`inference.py:85`) is already compiled by `amortized_base`; hence base 11.6 s vs
  population 1.9 s. Likewise `svi_forecast`'s `seconds_warm` (`coldstart.py:255-266`) rebuilds the
  model/guide/SVI and re-traces the vmapped `svi.run`: it is a second cold run (46 s vs 63 s), not
  a warm one. The "warm" numbers are not like for like; report each method's cold timing in a
  fresh process or separate compile from execution explicitly.
- **B3. `ReferenceConfig.burn_in` and `SimulationConfig.burn_in` are independent knobs** with a
  docstring saying "must match" (`series_reference.py:60-62`, `config.py`). Nothing asserts it.
  Add `assert cfg.reference.burn_in == cfg.simulation.burn_in` in `04_evaluate.py` or derive one
  from the other.
- **B4. Cosine schedule length ignores the ragged last batch** (`estimator.py:128`):
  `steps = (n - n_val) // batch_size * epochs` but `OfflineDataset(drop_last=False)` yields
  `ceil(...)` batches (31130/256 -> 122 not 121), so the schedule bottoms out one epoch early and
  there are two extra batch-shape compiles (train 154, validation 102). Use `drop_last=True` and
  `n_sim`, `n_val` multiples of `batch_size`.
- **B5. Endogenous-mode summary-space shift**: `EndogenousAvailability` sets availability to
  exactly 1.0 on non-stockout days (`series.py:279`) and `Beta(2,2)` partials, while the real
  engineered availability is never exactly 1 (`data_summary.share_days_full_availability = 0.0`,
  night-hour label noise) and partials are concentrated in the evening. The
  `population_endogenous` amortizer is trained on an availability channel whose marginal
  differs from what it sees at inference (77% of windows with a stockout vs 43% in the pool). Its
  near-identical scores to `population` (val loss 20.7288 vs 20.7298) suggest the availability
  channel is barely used; a summary-space misspecification check per kind would settle it.
- **B6. `_forecasts_from_posterior` uses different innovation keys for sales and counterfactual**
  (`coldstart.py:164-168`): the counterfactual and the factual forecast for the same posterior draw
  have independent future innovations. For scoring this is fine; for the fan figure and any
  per-draw "uplift" it is not a paired counterfactual. Use one key for both.
- **B7. `svi.run` under `jax.vmap` with `init_to_median`** (`series_reference.py:216-230`): the
  guide prototype is built once from traced data; convergence is only logged
  (`losses[:, -100:].mean()`), never checked per series. With 10k steps, 1 ELBO particle and 84
  innovation latents, some series will not converge; report the share whose last-1000-step slope
  is still negative.
- **B8. `estimator.sample(seed=int)` with the same `cfg.seed` for every call** gives identical base
  noise for cold-test, cold-validation and the warm-vs-cold run; harmless but pointless as a
  "seed" argument, and the two `run()` calls in `amortized_forecast` are byte-identical by
  construction.
- **B9. `PopulationPrior` mixes within-series posterior spread and between-series spread** of
  mean-field posteriors (REVIEW_PLAN F4 still applies). The resulting marginals
  (`prior_comparison.json`) are far from the generator: `phi_trend` median 0.38 (generator
  Beta(8,2) ≈ 0.8), `drift_scale` median exp(-4.7) (generator exp(-3.5)), seasonal coordinates
  sd 0.05 (generator 0.12). The population prior is a prior over what mean-field SVI believed,
  not over the population.

---

## C. Leakage and evaluation validity

- **C1. Scaled CRPS is dominated by near-zero-volume series.** `ColdStartData.context_scale`
  (`coldstart.py:81-83`) floors the 14-day context mean at 0.1 units. In the cold-test set 6
  series have zero context sales and 13 have mean < 0.5. For them a forecast of 0.3 units scores
  scaled CRPS ≈ 3, which is why `prior_predictive_base` shows `crps_scaled` 1.7 against raw CRPS
  3.5 at a median scale of 6.6, and why the paired bootstrap on `crps_scaled` can be swung by a
  handful of series. Use the 76-day training mean (available for all series, same calendar) or
  floor at 1 unit, report a `scale >= 1` stratum, and show the raw-unit bootstrap too.
- **C2. Cold series far outside the base prior's scale support.** Base `log_scale ~ N(log 5, 0.5)`
  puts 2.2 units at the 5% quantile; 13 cold-test series sit 4-6 sd below. Their amortized
  posterior is pinned to the prior boundary; report them separately rather than averaging.
- **C3. Hourly sales weights use the cold series** (`scripts/00_make_data.py:40-41` filters by date
  only, before the series split). Negligible information, but the write-up says the profile is
  "training only"; compute it on the train split after `split_series`.
- **C4. Top-N selection uses cold series' own training-window volume** (`panel.py:233-237`
  before `split_series`): cold series are top-600-by-sales series, i.e. selected on the context
  they are later evaluated with. No test leakage, but "cold start" means "high-volume
  mid-life series" here; say so (REVIEW_PLAN h).
- **C5. Timings.** See B2; additionally `seconds_*` are batch totals for 240 series, the PLAN
  promises per-series, and the amortized number includes BayesFlow's keras `sample` compile on the
  first kind only.
- **C6. Warm vs cold result is implausible and points at an under-fit panel.** The base amortizer
  from 14 days (scaled CRPS 0.240) beats the panel model with 76 days and pooling (0.256) on the
  panel's own training series. Together with C7 this says the panel fit, not the amortizer, is the
  weak link, and the population prior inherits it (B9).
- **C7. Panel posterior seasonality collapsed** to amplitude ~0.017 (generator 0.12, noise sd
  ~0.25 over 11 weeks should identify it to ±0.08). Either 30k mean-field steps did not converge
  or the shared `seasonal_scale ~ HalfNormal(0.2)` under `AutoNormal` shrank everything; check the
  ELBO trace and the `seasonal_scale` posterior before building the population prior from it.
- **C8. Stratification by `stockout_in_context`** uses threshold 0.5 on the sales-weighted
  availability; with evening-concentrated stockouts most real stockout days have availability
  0.6-0.9 and land in the "no stockout" stratum. Report the threshold's sensitivity or use
  `min availability < 0.9`.
- **C9. Paired bootstrap** (`coldstart.py:467-474`) is correctly paired (shared `idx`), but the
  reference `amortized_base` is one of the compared methods and the percentile CI is not
  bias-corrected; fine for a few percent differences, say so. If `estimator_base.keras` is missing
  the `next(...)` on line 463 raises `StopIteration`.
- **C10. Prior predictive construction** (`coldstart.py:306-322`) is consistent with the
  amortizer's training joint (burn-in + context unobserved, then the horizon) and uses the realized
  horizon covariates; OK. It reports timings of 0.0 although it does simulate; harmless.
- **C11. Baselines.** `availability_adjusted_seasonal_naive_samples` divides by
  `max(avail, 0.05)` (20x amplification on zero-availability days) with no floor estimate; it is a
  straw man on stockout-heavy contexts. Residual bootstrap draws one residual per horizon step
  from 7 residuals; uncertainty does not grow with horizon, so its 72-76% coverage is expected.

---

## D. Missing tests

1. **Seasonal phase**: panel model vs `simulate_series` with identical parameters and a non-Monday
   `dow0` must give the same `mu` (would have caught A1).
2. **`pooled_panel_draws` layout**: a panel posterior with distinguishable per-series values
   (`b[:, c, s] = 100 c + s`) must pool to `params.b[i] == [100 c + s]` for the right `s`; the
   `moveaxis` + `covariate_index` + series-major reshape is untested.
3. **`series_reference`**: no test at all. At least (a) the rectified density integrates to one
   (`exp(logcdf(-mu/sigma)) + ∫ Normal` on a grid), (b) `Predictive(model)` prior-predictive
   moments of `theta` match `simulate_series_batch` for the same prior and burn-in, (c)
   `fit_single_series_svi` on one low-noise simulated series recovers `log_demand_last` within a
   few posterior sd.
4. **Featurization consistency**: `summary_features` on a cold-start context must equal the
   features of a simulated window built from the same `covariates`/`dow0`; and `make_coldstart_data`
   must give `dow0_context == (dow0_test - k) % 7`.
5. **`build_window_pool` alignment for `series > 0, start > 0`** (only `pool[0]` is checked).
6. **`terminal_states`** vs a direct recomputation from innovations.
7. **Estimator round trip** on the FAST config: build, fit one epoch, save, `load_estimator`,
   `sample_posterior` shape `(batch, num_samples, n_targets)` and equality of samples before/after
   loading with a fixed seed.
8. **`paired_bootstrap` sanity**: two identical `ForecastResult`s must give `mean_diff == 0` and a
   CI containing 0; a shifted copy must exclude 0.
9. **Reproducibility**: two runs of `simulate_set` with the same key give identical arrays
   (and a test that the script seed does not depend on `hash`).
10. **`prior_predictive_forecast`** shapes and that `burn_in` is honoured.
11. Tautological or weak: `test_population_prior_fit_sample_save_load` asserts
    `states.level.std() ≈ 0.5` (the base prior it was fitted to); `test_coldstart_data_and_scoring`
    only exercises plumbing with random forecasts; `test_simulate_series_burn_in_...` only checks
    that the level differs.

---

## E. Nits

- `BasePrior.log_scale_scale = 0.5` (`priors.py:89`) vs PLAN.md "0.4"; `SeriesPrior.sample(key, n)`
  vs PLAN `sample(key, n, n_cov)`.
- `panel_model.py:125` `seasonal.T` (see A1 note); `05_figures.py:82`
  `np.argsort(-x * -1)` is `np.argsort(x)`.
- `Makefile` `all` does not run `scripts/07_summary.py` although the pipeline command does.
- `coldstart.py:322` prior predictive timings reported as 0.0.
- keras warning "Explicitly requested dtype float64 ... truncated" appears after training
  (`logs/full_run.log`): something hands float64 to `estimator.sample`/diagnostics; cast at the
  boundary or enable x64 deliberately.
- `scripts/02_build_prior.py:51` samples 20k draws from both priors purely for a histogram; fine,
  but the JSON "prior_comparison" would be more useful with the generator's true values beside it.
- `EstimatorConfig.validation_split` takes the last 5% without shuffling; OK for iid simulations,
  document it.
- `README.md` is 64 bytes.

---

## Resolution (after the review)

| item | status |
|---|---|
| A1 seasonal phase | **fixed**: `pooled_panel_draws(..., dow0)` rolls the profile to weekday order; `panel_model` uses `swapaxes`; `test_panel_seasonal_is_panel_day_indexed_and_pooling_rotates_it` and `test_pooled_panel_draws_rotates_seasonal_by_dow0` |
| A2 level / launch step | **fixed** before the review landed: the launch coefficient is folded into the pooled level (`level_offset_index`); documented in `RESULTS.md`. The state at day 34 is not reconstructed (only scalar sites are saved); the small drift makes the difference negligible on this data. |
| A3 `hash(kind)` seed | **fixed**: fixed per-kind offsets (`KIND_SEED_OFFSET`); `test_simulate_set_is_reproducible` |
| A4 bare `...` annotations | **fixed** (a ruff unsafe fix had stripped the quotes) |
| A5 per-call `jax.jit` | **fixed**: cached jitted simulators (`_batched_simulator`, module-level `_simulate_over_series`) |
| A6 demand scored as noisy sales | **fixed**: `ForecastResult.demand` is the posterior of the expected full-availability demand; the prior predictive uses `demand_raw` |
| B2 timings | **partly fixed**: the SVI fitter is built once and jitted (`make_svi_fitter`), so its warm call is warm; amortized cold timings are per process and only the first kind pays the forecast compile — the write-up reports warm timings |
| B3 burn-in knobs | **fixed**: `04_evaluate.py` raises if they differ |
| B4 ragged batches | **fixed**: `drop_last=True`, validation size rounded to the batch size |
| B5 endogenous availability marginal | **improved**: in-stock days `1 - Beta(1, 40)`, partials `Beta(5, 2.5)` |
| B6 paired counterfactual | **fixed**: one key for both forecasts |
| B7 SVI convergence | **reported**: `share_not_converged` in the scores table |
| B9 population prior = mean-field beliefs | **documented** in `RESULTS.md`; not changed |
| C1 scaled CRPS normalizer | **fixed**: training-window mean floored at 1 unit; `low_volume` / `regular_volume` strata |
| C3 hourly weights | documented (global profile from the training window) |
| C6/C7 under-fit panel | **fixed**: `init_to_median`, 40k steps |
| C8 stockout threshold | kept at 0.5 and renamed "severe" in the write-up, with its share reported |
| C9 `StopIteration` | **fixed** (explicit error) |
| C11 straw-man baseline | **fixed**: severe stockout days imputed, no 20x amplification |
| D tests | **added**: `tests/test_consistency.py` (13 tests) |
| E nits | fixed (`argsort`, Makefile `summary`, README) |
