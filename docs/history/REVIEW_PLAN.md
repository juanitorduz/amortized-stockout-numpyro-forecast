# Adversarial review of PLAN.md

Reviewer stance: senior Bayesian statistician / ML engineer, skeptical of amortized-inference showcases.
Scope: critique only. Environment facts checked against the installed packages
(`bayesflow 2.1.0`, `keras 3.15.1`, `jax 0.11.2`, `numpyro 0.22`, `numpyro_forecast 0.4.0`,
`jaxtyping 0.3.11`, `beartype 0.23.1`; no torch/tensorflow installed; `~/.keras/keras.json`
says `"backend": "tensorflow"`).

---

## 1. Most serious flaws

### F1. The simulator's windows start at "birth" (`state0 = (init_level, 0)`), the evaluation windows are slices from the middle of a running series

- Why it matters: every training window begins with slope exactly 0 and level drawn from `init_level ~ N(1, 0.5)`. The cold-start context (days 63-76 of a 90-day series) begins with a level that has drifted for 60+ days and a slope drawn from the damped-trend stationary distribution. The amortizer is trained on `p(theta | y)` under a joint it will never see at test time; it is out-of-distribution on day one.
- How it misleads: the SBC/recovery diagnostics (Section 7.1) are computed on windows from the same mis-aligned simulator and will look perfect. The degradation shows up only as unexplained CRPS loss on the cold series, which the reader will attribute to "misspecified synthetic data" rather than to a fixable simulator bug.
- Fix (cheap): simulate `burn_in + k` steps and keep the last `k` (burn-in 30-60 days costs ~3x simulation time, still seconds for 10^5 windows); or draw `slope0 ~ N(0, drift_scale / sqrt(1 - phi^2))` and `level0` from a wider prior. Record `level_T`/`slope_T` at the end of the kept window. Also state whether the real cold-start target is "k days after launch" (then launch dynamics belong in the simulator) or "k-day slice of a running series" (what is actually evaluated).

### F2. "Per-series SVI is the exact non-amortized route" is false, and it is the only reference posterior in the plan

- Why it matters: `AutoNormal` is mean-field. On 14 observations with ~23 static parameters plus 28 innovation latents it will be prior-dominated and will under-cover along the `log_scale`/`level_T` ridge and the `floor`/`b_avail` ridge. If the amortizer beats it on coverage, that is SVI failing, not NPE succeeding; if the amortizer loses, nobody can tell whether the loss is the amortization gap or an SVI artifact.
- How it misleads: "amortized matches the exact posterior" will be stated with no exact posterior anywhere in the repo.
- Fix: run NUTS on the single-series model for 10-20 cold series x 2 priors (14 obs, ~50 latents; ~30-60 s per series on CPU, ~20 min total). Report the amortization gap as per-parameter mean/sd discrepancy plus `bayesflow.diagnostics.metrics.classifier_two_sample_test` between amortized and NUTS draws. Keep SVI as the cheap competitor (vectorize it across series with `vmap`, one compile), and relabel it "mean-field VI" everywhere.

### F3. Covariates (including availability) are bootstrapped independently of the simulated demand path, while the synthetic generator and the real data have endogenous stockouts

- Why it matters: the amortizer learns `p(theta | y, a)` under `a ⟂ demand`. In the data, low availability coincides with high demand. The posterior on `floor`, `b_avail` and uncensored demand is therefore biased on the data it is meant for (selection bias of the classical kind; the counterfactual demand will be underestimated on good days).
- How it misleads: Section 7.4 ("counterfactual demand scored against hidden `true_demand`, which no observed-sales forecaster can target") is the headline claim and it is exactly the quantity this misspecification corrupts. The plan knows endogeneity exists (it built it into the generator) but never measures its effect.
- Fix: add an `EndogenousAvailabilitySampler` to the simulator (after simulating demand, sample stockout episodes with probability increasing in `demand / mean demand`); this is a few lines and makes availability part of the simulator rather than a bootstrapped input. Evaluate both amortizers (exogenous vs endogenous training) on the synthetic cold series, and report the `true_demand` CRPS stratified by "window contains a stockout day".

### F4. The population prior is built by pooling per-series mean-field posteriors, then used to evaluate on the very series that produced it (Section 7.3)

- Why it matters: pooled per-series draws mix (i) between-series variation of posterior means, (ii) within-series uncertainty, and (iii) the prior re-emitted for unidentified parameters. The "cross-parameter correlations the panel learned" are mostly correlations across posterior *means*, since mean-field has none within series. The correct object is the hierarchical posterior predictive for a new unit (`theta_new ~ p(theta | hyper) p(hyper | data)`), which the panel fit already provides for the store-pooled coefficients.
- How it misleads: Section 7.3 compares the panel forecast against the population-prior amortizer on *training* series. The population prior was fitted to those series' posteriors; the comparison is double-dipped and the pop-prior amortizer will look spuriously good. Section 7.2 is clean only if every knob (variance inflation, epochs, `k`, architecture) was fixed before looking at cold-series results; the plan has no validation split of series.
- Fix: (1) build the population prior from the hierarchical hyperposterior where one exists (store-level loc/scale for `b`) and from pooled draws only for genuinely per-series parameters; (2) replace the single Gaussian with a Gaussian mixture (one component per training series, mean and diagonal covariance from AutoNormal; this is free and already heavier-tailed); (3) split series three ways: panel-train / cold-validation (choose inflation, epochs) / cold-test (report once); (4) drop the pop-prior amortizer from 7.3 or restrict 7.3 to the base-prior amortizer.

### F5. The headline "foundation models cannot" claim has no foundation-model baseline and no real data

- Why it matters: the sandbox can't download Chronos/TimesFM/Moirai weights or the HF dataset. Every number in `RESULTS.md` is synthetic, in-family, and compared against baselines the author built.
- How it misleads: readers will read "small custom amortized models can do what foundation models cannot" as an accuracy claim. The defensible claim is about *outputs* (posterior over `floor`, `b_avail`, counterfactual demand; a prior learned from the panel), not accuracy.
- Fix: reword Section 0 and `RESULTS.md` now: "answers questions a univariate/covariate forecaster does not pose" and "no foundation-model or real-data comparison was run". Leave a `scripts/06_fm_baseline.py` stub (Chronos-Bolt-small runs on 2 CPU cores for 300 series x 14 steps in minutes) so the comparison can be added where downloads work. See Section 3 for what else a skeptic will demand.

### F6. The evaluation conditions on realized future availability, which is a hindsight quantity

- Why it matters: "known future covariates" is fine for discount/activity/holiday; it is not fine for availability, which is the outcome of the stockout process. Everything in 7.2 that uses future availability is a *nowcast of demand given realized availability*, not a forecast anybody could have made.
- How it misleads: wall-clock and CRPS are reported as if this were a deployable forecast "in milliseconds".
- Fix: name it explicitly in the plan and in `RESULTS.md` ("conditional on realized availability"). Add one honest deployment variant: availability pinned to 1 for the censored metric too (i.e. the amortizer forecasts demand, scored against sales on days without stockouts) or availability drawn from the training pool.

### F7. `log_scale` and `level_T` enter the inference vector separately although only their product is identified

- Why it matters: `y = scale * level * factor`; the data identify `log_scale + log(level_T)` and nothing else. The flow will learn a prior-shaped ridge. Recovery and contraction plots for `log_scale` and `level_T` individually will look like "the network learned something" when they only reflect the prior.
- How it misleads: Section 10 says "the `log1p(sales)` channel plus the prior resolve it". No: the channel identifies the product; the prior "resolves" the split by assumption. A reader of `recovery_plot(level_T)` will read the posterior shrinkage as information.
- Fix: infer `log_demand_T = log_scale + log(level_T)` (and `slope_T` relative to level) as a single target; drop `log_scale` from the inference vector or report it as "prior-driven" with the contraction value next to it. Also note `init_level ~ N(1, 0.5)` allows negative levels (2.3%) that then multiply the availability factor; constrain or move to log-level.

### F8. Sample sizes and metric aggregation will not support the comparisons

- Why it matters: top-N series with `cold_share=0.2` and a CPU-sized panel gives 20-40 cold series; coverage over 14 horizons x 40 series is 560 heavily autocorrelated points; CRPS "in sale units" averaged across series is dominated by the few high-volume ones.
- How it misleads: method differences of a few percent will be reported without intervals and read as real.
- Fix: cold series do not pass through the panel fit, so generate many (300+) synthetic cold series; report scaled CRPS (divide by training-window mean; `numpyro_forecast.metrics.make_mase` exists) and paired per-series differences with bootstrap CIs over series; report series-level coverage with CIs. Train the final amortizer config with 3 seeds and report the spread.

---

## 2. Statistical / methodological traps

### (a) Training on a posterior-derived "population prior"

- Double-dipping: any series used to build the prior must not appear in evaluation (7.3 violates this; 7.2 is at risk via hyperparameter tuning).
- The pooled-Gaussian is thinner-tailed than a predictive for a new unit: new series outside the convex hull of training posteriors (new high-volume product, a store with different promo response) get a posterior forced into the prior's support, and the amortizer has never seen such windows. "Optional variance inflation" is an unprincipled knob; use the hierarchical predictive or a mixture, and report a summary-space OOD score per cold series (`bayesflow.diagnostics.metrics.model_misspecification.summary_space_comparison` / `bootstrap_comparison` exist in 2.1) so prior-data conflict is detected rather than silently absorbed.
- Selection on the outcome: top-N series by training sales -> the population prior for `log_scale` describes high-volume products. Real cold starts are not top-N. Say so.
- Comparing base vs population amortizers via SBC/recovery is apples vs oranges: a narrower prior is an easier task. Compare them only on cold-series predictive metrics, and add the *prior predictive* CRPS for each prior so that "prior quality" and "amortization quality" can be separated.
- For genuinely weakly identified parameters, pooled per-series posteriors are the base prior re-emitted through AutoNormal; the "population" prior for `phi_trend`, `tau_trend`, `drift_scale` is noise.

### (b) Scale identification with `log1p(sales)` inputs

- Only `scale * level` is identified (F7). `log1p` is also not scale-equivariant: windows at 0.3 units and at 30 units are different regimes for the network; with the synthetic median at 5 units and the real data also around that, fine, but a cold product at 50 units is outside training support. Consider also feeding `log1p(sales) - mean(log1p(sales))` plus the mean as a separate scalar; the network then sees the shape and the scale separately.
- Rounding: synthetic sales are rounded to 0.1, real sales are near-integer, the simulator's rectified Gaussian is continuous. At low volumes this is visible in `log1p` and detectable by a summary-space MMD test; do not be surprised when it flags.
- The 7-channel dow one-hot plus `dow0` is redundant and increases the input dimension by 7 for no information; one channel with `sin/cos` of the weekday is enough. Harmless but wasteful on CPU.

### (c) Inferring `(level_T, slope_T)` jointly with static parameters

- It is a legitimate target (the filtering distribution at `T`), but: the state is a functional of the whole innovation path, so `level_T` will be strongly identified from the last 2-3 observations while static parameters are not. Recovery/contraction plots averaged over parameters will be flattered by the state dimensions. Report state and static parameters in separate panels.
- F1 (initial-state mismatch) is the main risk; it specifically corrupts the `slope_T` posterior, which then drives the 14-day forecast.
- If the last context day is a stockout day, `level_T` is informed only through the floored factor; the posterior should be wide. Check this case explicitly in a test (the simulator with `availability=0` on day `k`).
- Forecasting from the inferred state with fresh innovations is correct for the single-series model, but nuisance parameters drawn jointly from the amortized posterior will be prior-shaped (see "near-prior" below); their posterior correlation with `level_T` is lost if you ever decide to marginalize them out of the inference vector.

### (d) Rectified-Gaussian simulator vs Gaussian panel likelihood

- `E[max(mu + sigma*eps, 0)] > mu` at low `mu`; the simulator's demand is biased up relative to the panel's Normal at low volumes and near stockouts (where `mu` is small by construction). "Warm vs cold" (7.3) then compares two different observation models, not two inference routes.
- The per-series SVI "on the same single-series model" needs a density. A rectified Gaussian has a point mass at 0: `log p(0) = log Phi(-mu/sigma)`, `log p(y>0) = Normal(mu, sigma).log_prob(y)`. If the SVI baseline uses a plain Normal it is a different model from the simulator; the plan must say which. Implement the censored density (a few lines with `numpyro.factor` or a custom `Distribution`) and use it for both SVI and NUTS.
- The synthetic generator uses Gamma noise rounded to 0.1. Three noise models in one repo: say which comparison is in-family and which is not. "In-family check with deliberate misspecification" is currently doing a lot of unexamined work.

### (e) Per-series SVI as the "exact" baseline

- Not exact (F2). Additional traps: (i) per-series wall-clock includes JIT compile unless vectorized, making the "milliseconds vs seconds" ratio arbitrary; report compile-excluded, batched and single-series timings for both; (ii) mean-field with `LocScaleReparam` can still get stuck at `floor -> 0` or `b_avail -> large` on windows without stockout days; check convergence (ELBO trace) before scoring; (iii) if you use the same optax schedule as the panel with far fewer steps, SVI will be under-converged and lose unfairly.

### (f) Seasonal-naive with 14 days of context

- It is a censored-sales forecaster with no availability adjustment; on a stockout day in the context it copies a near-zero into the forecast. It will lose on every stockout-affected series by construction. Add a *fair* structural-free baseline: availability-adjusted seasonal naive (`sales / max(avail, floor_hat)` in the context, times future availability), and a pooled ridge/GLM on the covariates fitted on the training series. Otherwise the baseline comparison proves only that ignoring the censoring mechanism is bad, which nobody disputes.
- CRPS needs samples: with 14 days there are 7 same-weekday residual pairs; say how the predictive distribution is formed (residual bootstrap, Gaussian with pooled residual sd) or report MAE only for this baseline.

### (g) Bootstrapped real covariate windows in the simulator

- Endogeneity (F3) is the main problem.
- Calendar leakage: all windows come from the same 90-day calendar with the same holiday block and the same launch step; the pool is small (N_train series x ~60 offsets). The amortizer can learn calendar-position-specific patterns. If windows are drawn from days > 76 of training series, the amortizer has seen the exact test-period covariate pattern including availability that correlates with panel-wide shocks shared by the cold series. Restrict the pool to the panel training window (days <= 76) and report pool size.
- The simulated `availability` must be the same *engineered feature* (sales-weighted with global hourly profile) as the one fed at inference; if the pool stores hour-level flags and the simulator re-derives availability using simulated sales weights, document it; if it stores the engineered feature of the *real* series, the feature already contains the real series' sales information (minor but real).

### (h) Leakage between training series and cold-start series

- Shared stores: cold series live in training stores, so the population prior carries store effects. That is "new product in existing store", not "new store". Name the scenario; optionally hold out one store entirely as a harder split.
- Global hourly profile and top-N ranking are computed on all series including cold ones. Compute both on training series only.
- Hyperparameter selection on cold series = test-set tuning. Add a cold-validation split (F4).
- Synthetic generator and simulator were designed together; the floor (0.04) sits in the bulk of `Beta(2, 18)`. The plan admits this. Add a stress generator (level shifts, negative-binomial counts, promo carryover) that costs nothing to generate and needs no retraining to evaluate.
- 7.3 with the population-prior amortizer is leakage by construction (F4).

---

## 3. What is missing for "small custom amortized models can do what foundation models cannot"

What a skeptic will demand:

1. A reference posterior (NUTS) on the same model and prior for a subset of series, with the amortization gap quantified. Without it, SBC on simulations shows only self-consistency inside the simulator's world.
2. Posterior predictive checks on the *actual* cold-start context windows (does the amortized posterior reproduce the 14 observed days?) and a summary-space misspecification score per series. SBC says nothing about the data.
3. At least one foundation-model run on the censored-sales task (Chronos-Bolt-small or TimesFM, availability as a covariate where supported), or an explicit statement that none was run. Expect the foundation model to be competitive or better on censored-sales CRPS; the honest comparison is on what is *returned*, not on accuracy.
4. The cost side of the argument quantified: wall-clock of a full panel refit with the new series appended (the actual status quo) vs amortized inference, on the same hardware, compile excluded and included.
5. Stratified results: series with vs without stockout days in the context. For series without stockouts the posterior over `floor`/`b_avail` *is the prior*; the "interpretable posterior over floor" claim is hollow for them. Report the fraction.
6. Uncertainty over the results: multiple seeds, paired CIs over series, number of series/simulations/parameters/epochs in a table.
7. Degradation under misspecification: endogenous availability on/off, Gamma vs rectified Gaussian noise, scale outside the prior's bulk.

What must explicitly NOT be claimed:

- Any real-data result (the sandbox never saw the HF data; `RESULTS.md` must say "synthetic" in its first line).
- "Beats foundation models" or "foundation models cannot be given a domain prior" (they can be fine-tuned; Chronos-2 takes covariates). The defensible claim: they do not encode the censoring mechanism and return no posterior over structural parameters or counterfactual demand.
- "Calibrated" on data; only "calibrated under the simulator".
- "Exact" for mean-field SVI.
- "Milliseconds" without stating warm-up/compile, batch size and the forecast-simulation step.
- "Cold start" for a mid-series slice without saying so.
- That the calibration check "verifies the amortizer returns near-prior posteriors honestly" for weakly identified parameters: SBC cannot verify that; a posterior equal to the prior is trivially calibrated. Contraction is the right diagnostic, and the write-up should say "no information gained" where contraction is ~0.

---

## 4. Engineering risks

### BayesFlow 2.1, JAX backend, CPU

- Backend selection: BayesFlow sets `KERAS_BACKEND=jax` only if it is imported before `keras`. This sandbox's `~/.keras/keras.json` says `tensorflow`, which is not installed; any `import keras` before `import bayesflow` (tests, scripts, IDE) raises. Set `os.environ.setdefault("KERAS_BACKEND", "jax")` at the top of `amortized_stockout/__init__.py` and in every script; set it in the `Makefile` and `conftest.py` too.
- Recompilation: `keras.Model.fit` under JAX jit-compiles the train step per batch shape. `OfflineDataset(drop_last=False)` yields a ragged last batch; a different validation batch size yields another compile. On 2 CPU cores with a 4-GRU bidirectional `TimeSeriesNetwork` plus a depth-6 coupling flow, each compile is tens of seconds. Use `drop_last=True`, `n_sim % batch_size == 0`, `validation_batch_size == batch_size`, fixed `k`.
- Variable `k`: `TimeSeriesNetwork` has no mask support (no `summary_mask` handling in `networks/summary/recurrent/`). Either fix `k` (one amortizer per `k`) or pad with an explicit "observed" channel; zero-padding `log1p(sales)` is indistinguishable from zero sales.
- Threads/multiprocessing: XLA already uses both cores; Keras `PyDataset` with `workers > 1` or `use_multiprocessing=True` forks after JAX init and hangs. Keep workers at the default, no multiprocessing.
- dtypes: Keras `floatx` is float32. If anything calls `numpyro.enable_x64()` (common in numpyro_forecast notebooks) in the same process, dataset arrays become float64 and the estimator will error or silently downcast. Cast the dataset dict to `np.float32` explicitly; keep the amortizer scripts in their own process (the plan's script split already does this; do not merge them into one notebook).
- Standardization: `BasicEstimator(standardize="inference_variables")` is the default; "both standardized" requires `standardize="all"` or the explicit list. The running moments are updated only in the training stage and are saved as non-trainable weights; loading a `.keras` file without the same `KERAS_BACKEND` and with `bayesflow` not imported (custom-object registry) fails.
- `estimator.sample()` returns numpy with key `inference_variables` and a flat last axis in training order; persist the parameter name list and transform spec as a JSON sidecar next to the `.keras` file or the mapping back to `SeriesParams` will silently break when `n_cov` changes.
- Timing claims: first `sample()` and first vmapped forecast include a jit compile. Report warm timings.
- Parameter count: defaults give ~250k (summary: 4 GRUs of 128 units) + ~270k (6 dual couplings, widths (128, 128)) ~ 0.5M. "A few hundred thousand" is roughly right; on CPU consider `recurrent_dim=64`, `bidirectional=False`, `depth=4`; k=14 does not need an LSTNet.
- Budget sketch (2 cores): panel SVI with N~150 series, 5-8k steps: 10-20 min; simulate 2x10^5 windows with burn-in: ~1-2 min; two amortizers x 30 epochs x ~400 steps: 40-80 min; vectorized SVI for cold series: ~5 min; NUTS reference on 15 series: ~15 min; evaluation and figures: ~10 min. Roughly 2-2.5 h; three seeds for the final config only if the above comes in under 2 h.

### jaxtyping + beartype on vmapped / jitted functions

- Under `jax.vmap` the decorated function sees per-example tracers, so `Float[Array, "k"]` annotations hold; but the *returned* `SeriesParams`/`SeriesState` from a vmapped call has fields of shape `(n,)`. If the containers or any downstream function annotate fields as `Float[Array, ""]`, beartype rejects them. Annotate with `Float[Array, "*batch"]` / `"..."` or keep two container types (batched/unbatched).
- `np.ndarray` is not a `jax.Array`: BayesFlow `sample()` output, the synthetic frame, and anything from polars/xarray will fail `Float[Array, ...]`. Use `jaxtyping.ArrayLike` (`Float[ArrayLike, ...]`, as `numpyro_forecast` does) at the boundaries.
- Python ints under jit: `duration`, `k`, `n_cov` annotated as `int` fail if they become traced; make them `static_argnames` or pass them as shapes.
- `jaxtyped` dimension memo is per decorated call; dimension names are not checked across separately decorated functions. Do not rely on `k` meaning the same thing in two functions; add an explicit shape assertion in the dataset builder.
- `ty` and jaxtyping string annotations mostly coexist, but expect a few false positives on `Float[Array, "..."]` subscripts; scope rule ignores rather than loosening annotations.
- Overhead is negligible for traced functions (checked once at trace); it is per-call for the Python-level loops (per-series forecast, evaluation). Fine, but keep `jax.config.update("jax_disable_jit")` out of tests or the per-step checks will dominate.
- `numpyro_forecast` installs its own `install_import_hook("numpyro_forecast", "beartype.beartype")`; it is scoped to that package and does not interact with your decorators. Do not install an import hook for `amortized_stockout` *and* decorate; pick one.

---

## 5. Prioritized changes

### Must

1. Fix the simulator's initial state (burn-in or stationary `slope0`, wider `level0`) and state what "cold start" means (F1).
2. Add NUTS on the single-series model for 10-20 cold series x 2 priors; rename SVI to "mean-field VI" everywhere; vectorize SVI across series (F2, e).
3. Make the observation model consistent: a censored-at-zero Gaussian density used by simulator, SVI and NUTS; say explicitly that the panel uses a plain Normal (d).
4. Infer `log_scale + log(level_T)` as one quantity; report `log_scale`/`level_T` individually only with their contraction values (F7, b).
5. Remove the population-prior amortizer from 7.3; add a cold-validation split; freeze all knobs before touching cold-test (F4, h).
6. Rewrite the claim in Section 0 and the first line of `RESULTS.md`: synthetic only, no foundation-model run, claim is about outputs not accuracy; conditional on realized availability (F5, F6).
7. Set `KERAS_BACKEND=jax` in package init, scripts, Makefile, conftest; `drop_last=True`, fixed batch shapes, float32 casts (Section 4).
8. Report paired per-series bootstrap CIs, scaled CRPS, series-level coverage; generate 300+ synthetic cold series (F8).

### Should

9. Endogenous availability option in the simulator; evaluate exogenous vs endogenous training on `true_demand` CRPS, stratified by stockout presence (F3, g).
10. Population prior as hierarchical predictive where available, Gaussian mixture otherwise; summary-space OOD score per cold series; prior-predictive CRPS for each prior (a).
11. Availability-adjusted seasonal naive and a pooled covariate GLM as fair baselines; define the naive predictive distribution (f).
12. Posterior predictive checks on real context windows; separate recovery/contraction panels for state vs static parameters (c, Section 3).
13. Restrict the covariate pool to training series, days <= 76; compute the hourly profile and top-N on training series only (g, h).
14. Measure and report panel refit wall-clock vs amortized inference, warm and cold (Section 3).
15. Shrink the architecture for CPU (`recurrent_dim=64`, `bidirectional=False`, `depth=4`) and persist the parameter-name sidecar.

### Nice

16. Three seeds for the final config.
17. Hold out one full store as a "new store" split.
18. A stress generator (level shifts, negative-binomial counts, promo carryover) evaluated without retraining.
19. Drop the 7-channel dow one-hot for sin/cos; feed window mean of `log1p(sales)` as a separate scalar.
20. `scripts/06_fm_baseline.py` stub for Chronos-Bolt/TimesFM to run where downloads work.
21. Test the "last context day is a stockout" case explicitly (posterior on `level_T` must widen).
