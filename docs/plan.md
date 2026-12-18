# Plan of the study (revision 3, 2026-11-10)

**Where this file comes from.** This is the plan of the study as it stood on 2026-11-10 at 19:21 UTC: after its two adversarial reviews (section 14), four minutes before the first commit of the branch (`f25c2e9`) and before any result existed. It was written in the coding-agent session that produced pull request 1 and was not under version control, because the first version of the pull request kept plans out of the repository. The text below the line is unchanged. It was recovered from the session log: the full text of revision 2 (written at 19:18 UTC) and the edit that made revision 3 (19:21 UTC). The log is not part of the repository, so git cannot confirm the date. The file was added on 2026-11-11, after the review of the pull request asked for it.

**What it fixes.** Section 8 has the metric, the primary endpoint and the bootstrap. Section 10 has the verdict rule and the claims C1 to C5. Section 5 has the two treatments of the dynamics and when one is chosen. Section 3 has the two origins and the two information sets.

**What happened differently.** The notebook lists the deviations (*The Study History*).

**Amendment of 2026-12-18: the inputs of LightGBM and a third run.** A review of pull request 9 traced the negative lift of LightGBM at full availability to its features: each daily model read the availability of all $14$ forecast days and of no context day (section 7). The change has two parts. First, LightGBM now reads the availability of the context days, which is a correctness fix under the rule of `AGENTS.md`, as a forecast is served the context window and the benchmark read only its sales.

Second, the model of a forecast day no longer reads the availability of the other $13$ forecast days. This part is a design choice and not a correctness fix: it was made among four feature sets after their lifts had been seen at the four origins, and under the rule it would be a variant with a row of its own. By decision of the author it replaces the `LightGBM` row instead, and every stage runs a third time at the four origins. `results/second_run/` keeps the scores, the comparisons and the counterfactual forecasts of the run before the change, and the notebook compares the two runs (*The Study History*).

---

# Plan: amortized cold-start forecasting on FreshRetailNet-50K

Status: revision 3, after two adversarial reviews (statistical method, engineering). Section 14 lists every finding and what changed.

## 1. Goal and non-goals

**Goal.** A proof of concept for production use at scale: when a new store-product series appears with 0 to 28 days of sales, give it a probabilistic 14-day forecast immediately, without refitting the panel model. The proof of concept must say, with numbers on real data, whether this is competitive with (a) refitting with SVI, (b) Nixtla models and (c) Chronos-2.

**Scope of the claim.** A new series that is known to be a top seller of a product family the retailer already sells. The panel is the top 1,000 series by sales, and its 30 products appear in both the warm and the cold set.

**Non-goals.** No synthetic data generator. No NUTS (not available at production scale). No Kalman filter (measured: 2.5 s per series with dynestyx, poor batching; the panel SVI is one program for the whole panel). No report layer in the package: the notebook plots, the package computes. No store hierarchy in this iteration.

**Anti-goals.** A result that looks good because of an unfair comparison, a leak, or tuning on the test window. Hand-written reimplementations of what a library provides.

## 2. Evidence the plan rests on (spikes on this machine, real data)

| Fact | Value |
|---|---|
| Data | `Dingdong-Inc/FreshRetailNet-50K`, `data/train.parquet`, 106 MB, 4.5M rows, 50K series x 90 days (2024-03-28 to 2024-06-25) |
| Top 1,000 series by sales in the first 76 days | 525 stores, 30 products (5 products hold 79% of the series), training mean 4.0 to 18.1 units/day (median 5.0), 1.3% zero-sales days |
| Dependencies | bayesflow 2.1.0, keras 3.15 (JAX backend), jax 0.12, numpyro 0.22, numpyro_forecast main, statsforecast 2.0, mlforecast 1.0, lightgbm 4.7, chronos-forecasting 2.3, pandera 0.36, polars 2.1 install together on Python 3.14 |
| Panel SVI, model of section 4, 700 to 800 series x 76 days, 60K steps, `init_to_median` | 160 to 180 s; final loss 131,907; test CRPS 1.21 (the notebook reports 1.20 on 1,000 series) |
| Same model, `init_to_uniform`, 30K steps | final loss 198,230: a worse optimum |
| Fitted dynamics (median over series of posterior means) | drift scale 0.007 (prior median 0.05), slope damping 0.31 (prior mean 0.8), slope scale 0.014 (prior median 0.018) |
| End to end with a small budget (28,672 simulations, 30 epochs, 65 s of training) | amortized CRPS 1.25 / 1.14 / 1.17 / 1.17 at k = 3 / 7 / 14 / 28 against 1.26 / 1.14 / 1.18 / 1.18 for the SVI refit; 0.5 s against 11 to 14 s for 200 series |
| statsforecast at short contexts | k = 3: only `Naive` and `HistoricAverage` run; k = 7: `SeasonalNaive` has zero-width intervals; k >= 14: every model runs |
| Chronos-2 | loads on MPS, 0.1 s per 50 series, 21 trained quantile levels that include 0.05 to 0.95 by 0.05 |

**Disclosure.** The spikes scored the test window (days 76 to 89) of a different random split (seed 0 of a NumPy permutation over the cached panel). The numbers above were seen before the design was fixed. The final run uses a new split seed, and the notebook repeats this disclosure.

## 3. Study design

- **Series.** The top 1,000 series by total sales before the forecast origin.
- **Split of the series.** A seeded permutation: 800 **warm** (the population prior is learned from them) and 200 **cold** (they play the new listings).
- **Two forecast origins.**
  - **Development origin, day 62**: fit on days 0 to 61, score days 62 to 75. Every design choice is made here: the treatment of the dynamics coordinates (section 5), network size and epochs, benchmark settings.
  - **Final origin, day 76**: fit on days 0 to 75, score days 76 to 89. Run once with the configuration frozen at the development origin and a split seed that no spike used. If anything changes after this run, the notebook says what and why.
- **Cold-start setting.** A cold series is visible only in its last `k` days before the origin, `k` in {0, 3, 7, 14, 28}. Every method forecasts the same 14 days. The context windows differ in calendar content (the 3-day window before day 76 holds two holiday-flagged days); the notebook says so and reports both origins.
- **Two information sets for the days ahead.**
  - **Planned** (primary): promotion, discount, holiday and launch inputs are known. Availability is not: every covariate-aware method receives the mean availability of the context window (at `k = 0`, the warm-panel mean of the last 7 days).
  - **Realized** (secondary): the recorded availability of the forecast days is given, as in the notebook. It is partly an outcome, because demand causes sell-outs, so it favors every method that reads it.
- **Full-history reference.** The SVI refit and the benchmarks also run with the whole history before the origin, to show what the short history costs.

## 4. The model (one model function for every use)

The observation and state equations are those of the fresh retail stockout example, per series on the scaled axis:

- level: random walk plus a damped AR(1) slope, sampled with `numpyro_forecast.innovations` and `numpyro_forecast.markov_series`;
- mean: `f * (level + weekly profile + 4 regression effects)`, with the floored saturating availability factor `f`;
- noise: `f * (sigma + loading * softplus(level)) + 0.02`;
- likelihood and forecast sites: `numpyro_forecast.predict`.

Four changes make the model usable for a new series:

1. **One Gaussian vector per series.** The per-series parameters are one site `u ~ MultivariateNormal(loc, scale_tril)` in unconstrained space, mapped to named parameters with NumPyro's own transforms (`biject_to(positive)`, `biject_to(unit_interval)`, `ZeroSumTransform`). The prior is an argument of the model factory. This replaces the store hierarchy and the independent priors.
2. **State before the window.** `u` holds the level and the slope of the day before the first day of the window (the notebook fixes the initial slope at zero). Given `u`, the future does not depend on the past path: the first slope is drawn from the transition applied to the initial slope, and noise, weekly profile and launch enter through same-day inputs only. A model call on the forecast window alone therefore continues a series.
3. **Sale units.** The likelihood is on sale units with a per-series scale. A warm series passes its mean sales before the origin as a known scale. A cold series has `log_scale` as the first coordinate of `u`.
4. **Weekday indicators as inputs.** The weekly profile multiplies seven weekday indicator inputs, so a window can start on any day.

Layout of `u` (20 coordinates for a cold series): `log_scale`, level, slope, log drift scale, logit slope damping, log slope scale, log availability curvature, logit floor, log sigma, log noise loading, 6 free weekly coordinates, 4 regression coefficients.

**Base prior.** The priors of the notebook written as independent Normals in unconstrained space. For the unknown scale: a Normal fitted to the log scales of the warm series.

**Inference.** `SVI` with `AutoNormal(init_loc_fn=init_to_median)`, `Trace_ELBO`, the optax recipe of the notebook (one-cycle Adam chained with reduce-on-plateau), `progress_bar=False`. The initialization and the number of steps are justified by the final loss, not by forecast scores. Posterior draws with `numpyro_forecast.draw_posterior`; forecasts of a fit with `numpyro_forecast.forecast`.

## 5. Population prior

Fit the warm panel once under the base prior. For a context length `k`, pool over warm series and posterior draws the vector

`[log scale, level on the day before the window, slope on that day, static coordinates of u]`

and take its mean and covariance (`numpy`). That Gaussian is `prior_k`, a moment-matched aggregate posterior. `prior_0` is the prior of the state at the forecast origin.

- The state block is read from the fitted paths of the warm series on that calendar day, so it does not rely on the fitted random-walk scales.
- The static block is the M-step of parametric empirical Bayes started at the base prior. The state block is not: it pools smoothed posteriors.
- The Gaussian for `log_scale` approximates a population truncated by the top-1,000 cut (17% of its mass falls below the cut). The `k = 0` forecast is therefore also computed from the pooled draws directly, without the Gaussian.

**Known defect and its treatment.** Mean-field SVI over a sampled path shrinks the random-walk scales (section 2), and the simulator, the forecast propagation and the SVI refit all inherit them. Two things address it:

1. **Recovery run.** Simulate a warm panel from `prior_k` with known parameters, refit it with the same recipe under the base prior, and report fitted against true dynamics scales. This measures the shrinkage on this model.
2. **Two treatments of the three dynamics coordinates of `prior_k`**: (a) as fitted; (b) reset to the base prior, independent of the rest. Both are scored at the development origin on CRPS and on coverage by horizon; one is chosen there, once, and the other is reported as a sensitivity result of that origin.

## 6. Amortized posterior (BayesFlow)

- **Simulation.** For each `k` in 1..28: draw `u ~ prior_k` and a sales window by running `numpyro.infer.Predictive` on the model of section 4 over the `k` days before the origin, with the real inputs of randomly chosen warm series on those days. 4,096 simulations per `k` for training (114,688 in total), 256 per `k` for validation.
- **Targets.** `theta = [log_scale, level and slope on the last day before the origin, static coordinates]`: the layout of `prior_0`.
- **Network input.** One row per day, left-padded to 28 rows: `asinh(sales)`, availability, discount, promotion, holiday, launch, seven weekday indicators. A padding mask marks the observed rows.
- **Networks.** `bf.networks.RecurrentNetwork` (GRU), which receives the padding mask through BayesFlow's `summary_mask`, so padded rows are skipped by the recurrent layers, and `bf.networks.CouplingFlow`, in a `bf.BasicWorkflow` with `standardize="inference_variables"`. Offline training, batch 256.
- **Forecast.** Draw `theta` for a cold series, then run `Predictive` on the forecast window with `u = theta`. No refit.
- **`k = 0`.** No network: `Predictive` on the forecast window with `u ~ prior_0`.
- **Replicates.** Five training seeds of the main network. The reported score is the mean over seeds, with the spread.

## 7. Comparators

| Method | Information | Purpose |
|---|---|---|
| `amortized` | k days, inputs ahead, population prior | the method under test |
| `svi` (3 seeds) | same model, same `prior_k`, SVI refit on the k-day window | what production would run without amortization |
| `svi_base` | same model, base prior (it already uses the population scale), SVI refit | value of the learned population prior, measured with one inference method. An amortizer under the base prior is not trained: its simulations hold 22% negative sales, so that arm would mix the value of the prior with a simulation gap |
| `prior`, `population` | no sales of the series | no-data references, shown at every k: the `prior_0` predictive, and the quantiles of warm sales on the same weekday over the last four weeks |
| `Naive`, `HistoricAverage` (k >= 3); `AutoETS`, `AutoTheta` (k >= 7, seasonal from k >= 14); `SeasonalNaive` (k >= 14) | k days | local Nixtla models; the set per k is fixed here because the others fail or return zero-width intervals at short k |
| `LightGBM` (mlforecast) | k days, inputs ahead, the warm panel | a pooled model. One fit per k with lags and rolling features no longer than k (a lag-free fit at k = 0). Direct forecasting (one model per horizon step and quantile), with the inputs ahead as lead columns built in polars. Quantiles sorted. Default hyperparameters, fixed here |
| `Chronos-2`, `Chronos-2 + covariates`, `Chronos-2 + covariates + cross-learning` | k days; inputs ahead; warm series in the same batch | zero-shot foundation model, without and with the pooled information it can use |

Every covariate-aware method is scored under both information sets of section 3.

## 8. Metrics and uncertainty

- **Primary metric.** CRPS approximated on 19 quantile levels (0.05 to 0.95): twice the mean pinball loss, computed with `utilsforecast.losses`, in sale units. Every method is reduced to the same levels and clipped at zero. It is the one estimator that treats sample-based and quantile-based methods alike. It is not the exact CRPS: for a calibrated Normal it is about 5% above it, and it does not score the tails beyond the 5% and 95% levels.
- **Primary endpoint.** The mean of that metric over the cold series, the 14 days and `k` in {3, 7, 14, 28}, under planned availability.
- **Cross-check and gates.** For sample-based methods, `numpyro_forecast`'s sample CRPS. The fit gates of section 12 use it.
- **Calibration.** Coverage of the central 90% interval and PIT, by horizon tercile (days 1 to 5, 6 to 10, 11 to 14) and by availability stratum.
- **Uncertainty.** Paired bootstrap over series (`scipy.stats.bootstrap`). Sensitivity: the same bootstrap over products, on per-product sums and counts, because series of one product are not independent.
- **Cost.** Wall time per stage with compilation separated, single-series latency, and the number of new series at which simulation plus training pays off against refitting.

## 9. Checks on the amortized inference

1. **Calibration on held-out simulations**, per `k`, with BayesFlow's diagnostics. Besides the parameters, two identified quantities are checked through `test_quantities`: the demand level in sale units at the origin, `exp(log_scale) * (level + launch effect)`, and nothing that depends on the ridge between scale and level alone.
2. **Predictive calibration with known truth.** 2,000 simulated series per `k` with their forecast window: PIT of the true future under `amortized` and under `svi`, and coverage of the true demand level. This separates amortization error from misspecification and measures the mean-field refit against the truth. Lower CRPS here does mean closer to the exact predictive.
3. **Recovery run** of section 5.
4. **Real cold series.** Paired difference between `amortized` and `svi`, and PIT by horizon for both.
5. **Simulation against reality.** BayesFlow's summary-space comparison between simulated and real contexts, and prior predictive checks (share of negative simulated sales, level and spread of sales).
6. **Seed sensitivity.** Spread over the five training seeds.

What these checks cannot detect: an error that the simulator and the SVI refit share and that the real-data PIT does not expose. The notebook states this.

## 10. Claims fixed before the run

Verdicts use one rule. For a comparator X, with d = score(`amortized`) - score(X) on the primary endpoint and its 95% paired bootstrap interval: **better** if the upper bound is below zero; **not worse** if the upper bound is below a margin of 2% of X's score; **worse** if the lower bound is above zero; **undecided** otherwise.

- **C1.** `amortized` is not worse than `svi`. Wording in the notebook: "not worse than the production refit". Posterior accuracy is claimed only from check 2.
- **C2.** `svi` is better than `svi_base` at `k <= 7`: the population prior helps where data are scarce.
- **C3.** `amortized` is better than every local Nixtla model at each `k` where that model returns a proper predictive distribution.
- **C4.** Against `LightGBM` and the three Chronos-2 arms no outcome is expected. The same verdict rule applies, within the same information set. This comparison is the main result.
- **C5.** The 90% interval of `amortized` covers between 85% and 95% in each horizon tercile at every `k >= 3`.

The notebook reports every claim and every arm, whatever the outcome.

## 11. Package, tooling and tests

```
src/__init__.py      jaxtyping import hook (beartype on every function), KERAS_BACKEND=jax
src/typecheck.py     beartype configuration (as numpyro_forecast)
src/data.py          download, pandera schemas, polars features, panel, split, dense arrays
src/model.py         prior container, base prior, the model function (module level, bound with functools.partial)
src/inference.py     SVI fit, posterior draws, population prior, forecasts of a fit
src/amortizer.py     simulation, network inputs, BayesFlow workflow, amortized forecast
src/benchmarks.py    statsforecast, mlforecast + LightGBM, Chronos-2 -> quantile frames
src/evaluation.py    quantiles from draws, scores, coverage, PIT, paired bootstrap
scripts/run.py       the pipeline stages for one origin; writes results/ and outputs/
notebooks/           one notebook (jupytext source during development, executed .ipynb committed)
results/             small result tables the notebook loads (committed)
outputs/             fits, networks, full forecasts (not committed)
tests/test_<module>.py  one test file per src module
```

- **Tooling.** ruff, ty, beartype through the jaxtyping import hook, prek: configuration copied from `numpyro_forecast`. NumPy-style docstrings. jaxtyping shape annotations.
- **Removed from the repository.** Everything of the first dump: `docs/history/`, `PLAN_FINAL.md`, `RESULTS.md`, `outputs/` (72 MB), `scripts/`, `tests/`, `notebooks/`, `src/amortized_stockout/`, the `Makefile` and `uv.lock` (both rewritten), and the dependencies dynestyx, equinox, xarray and scikit-learn.
- **Notebook.** One notebook with the methodology and the results. It follows the notebook conventions of `numpyro_forecast`'s `AGENTS.md`: `arviz-darkgrid` style, a takeaway after every figure, no `print`, legends outside the axes, percentages and HDI labels in LaTeX. All plotting code lives in the notebook.
- **Writing.** No AI-isms in code, docstrings, tests, notebook or README; a dedicated audit runs before the pull request.
- **Dependencies.** Core: numpyro_forecast from main, numpyro, bayesflow, keras, polars, pandera, huggingface-hub, utilsforecast, scipy, joblib. Extra `benchmarks`: statsforecast, mlforecast, lightgbm, chronos-forecasting (CPU torch wheels on Linux, so CI does not download CUDA packages). Extra `dev`. LightGBM on macOS needs `brew install libomp`; the README says so.
- **Runtime type checks.** Every `src` module is imported inside the `install_import_hook` block of `src/__init__.py`; a module imported after the block would not be checked. The benchmark libraries are imported inside the functions that use them, so importing `src` loads none of them. No nested functions in the package: a hooked nested function cannot be pickled for joblib, and `numpyro_forecast`'s rule for nested functions (`@no_type_check`) is then not needed.
- **Schemas.** `pandera.polars.DataFrameSchema` objects (ty rejects the `class Config` of the class-based API).
- **Tests.** Small generated panels, no download. They check behavior:
  - data: schemas reject bad frames; feature values on rows that can be checked by hand; the split is seeded and disjoint; array layout;
  - leaks: changing a cold series' sales outside its context window, or any sales in the forecast window, changes no input of any method;
  - model: a call on a continued window reproduces the full-window path; the 19- and 20-coordinate layouts of `u`; a known scale and a sampled scale give the same likelihood;
  - inference: the state block of `prior_k` is read from the right day, including the full-history case that must read the initial state and not wrap to the last day;
  - amortizer: simulated and real windows share one input layout; values in padded rows do not change the network output; the `(series, draws)` axes of the draws reach the forecast in the right order;
  - benchmarks: interval bounds map to the right quantile levels; quantiles are sorted and clipped; changing an input on forecast day 10 changes the LightGBM forecast of day 10; forecasts differ between k = 7 and k = 28; the Chronos-2 adapter against a stub pipeline (the real model is marked `network` and deselected in CI);
  - evaluation: the 19-level score against `numpyro_forecast`'s sample CRPS on Normal draws; the percentile bootstrap of identical forecasts returns a zero interval; a shifted forecast is detected;
  - typecheck: one function of every module rejects an argument of the wrong type;
  - a smoke run of the pipeline on a tiny panel.
- **CI.** As `numpyro_forecast`: prek job, one test job on Python 3.14, import-isolation job (the core import must not load the benchmark libraries).
- **Cores.** One JAX program uses about 4 cores (measured). JAX jobs (refits per `k`, prior and seed; network trainings) run in 3 joblib processes; workers receive and return NumPy arrays and derive their seeds from the job index. statsforecast and LightGBM use `n_jobs=-1` in a stage of their own. LightGBM and torch crash each other in one process on macOS (two OpenMP runtimes), so each benchmark family runs as its own `scripts/run.py` stage, in its own OS process. Timings are measured in a stage that runs alone.
- **Results files.** Fixed before M5: `scores.parquet` (one row per origin, information set, method, seed, k and series: score, coverage counts by horizon tercile), `forecast_examples.parquet` (quantiles of a dozen series), `calibration.parquet`, `recovery.parquet`, `timings.json`, `config.json` (the frozen configuration and its commit). Each file stays under 500 KB.

## 12. Milestones and gates

Each milestone ends with ruff, ty and pytest passing, then a commit and a push.

| Milestone | Exit criterion |
|---|---|
| M0 scaffolding | `uv sync --extra all`, ruff, ty and prek pass on the empty package; Makefile, CI file and AGENTS.md (the conventions that govern M1 to M7) in place |
| M1 data | tests pass; the real panel builds and validates (1,000 series x 90 days) |
| M2 model and inference | tests pass; at the development origin the warm fit converges (final loss stable over the last 5% of steps) and its sample CRPS on days 62 to 75 beats seasonal naive |
| M3 amortizer | tests pass; validation loss within 2% of training loss; on 2,000 held-out simulations per evaluated k, calibration error below 0.05 for every target and test quantity |
| M4 benchmarks | tests pass; every benchmark returns a valid quantile frame at the development origin |
| M5 evaluation and pipeline | one command per stage runs the development origin; the dynamics treatment is chosen and the configuration frozen in a commit |
| Review gate | an independent adversarial review of the amortized inference code and of the development-origin results; findings fixed or listed before the final run |
| M6 final run | the final origin is scored once at the frozen commit; `results/` committed |
| M7 notebook, README, AGENTS.md | notebook executes from `results/`; every number in the prose is read from its outputs |

## 13. Known limitations (stated in the notebook)

1. Top-1,000 selection: the cold series are high-volume series in the middle of their life, observed through a short window. They are not product launches. The cut itself is information that only the methods using the warm panel receive.
2. The 30 products of the panel appear in both warm and cold sets. A new product is a harder problem and is not tested.
3. Under planned availability the plan is a naive one (the context mean). Under realized availability the input is partly an outcome.
4. The amortizer is trained for one forecast origin. Production needs training over a range of origins.
5. Simulated availability is the real availability of warm series, drawn independently of the simulated demand. Real stockouts depend on demand.
6. Simulated sales are Gaussian and can be negative; real sales are not.
7. The SVI comparator is mean-field. It is the practical alternative, not the exact posterior.
8. The population prior is a single Gaussian fitted to pooled mean-field posteriors, and its dynamics block inherits their shrinkage unless treatment (b) is chosen.
9. Per-parameter recovery is not interpretable where parameters are confounded: level and launch effect are collinear in every cold window, and scale and level form a ridge.
10. One dataset, one split, two origins of which one was used for development.

## 14. Adversarial review of revision 1 and resolutions

Statistical review (`PlanReviewStats`):

| Id | Finding | Resolution |
|---|---|---|
| B1 | The dynamics part of `prior_k` is a mean-field artifact shared by simulator, propagation and `svi` | Recovery run and two pre-stated treatments chosen at the development origin (section 5) |
| B2 | The test window was already used in spikes; the M2 gate used test CRPS | Development origin day 62; final origin run once with a new split seed; gates on loss and on the development window; disclosure (sections 2, 3, 12) |
| B3 | C1 was a non-rejection, and its comparator is distorted | Non-inferiority margin on one endpoint, 3 SVI seeds, wording restricted (sections 7, 10) |
| M1 | Pooled coverage hides opposite errors over the horizon | C5 and calibration by horizon tercile and availability stratum (sections 8, 10) |
| M2 | Realized availability is partly an outcome | Planned availability is the primary information set; verdicts within one information set (sections 3, 7, 10) |
| M3 | Local models fail or degenerate at short k | Model set per k fixed in advance (section 7) |
| M4 | Recursive quantile LightGBM feeds on its own quantiles; direct mode ignores inputs ahead | Direct models with lead columns, features capped at k (section 7) |
| M5 | Gaussian scale prior over a truncated population; the cut is leaked information | Scope statement, no-data references at every k, `k = 0` also from pooled draws (sections 1, 5, 7, 13) |
| M6 | No primary endpoint; clustered series; C4 without a rule | One endpoint, one verdict rule, product-level bootstrap as sensitivity (sections 8, 10). Not adopted: a diagonal-prior arm for C2; the limitation of C2 is stated in section 7 |
| M7 | The checks shared a blind spot | Identified test quantities, PIT on 2,000 simulated futures, real-data PIT by horizon, and a statement of what stays undetected (section 9) |
| m1 to m7 | Confounded parameters, calendar-confounded k, metric name, seeds and cost, Chronos-2 without the warm panel, wording of the prior, padding through the convolution | Limitation 9; both origins reported; metric renamed and its bias stated; 5 seeds and break-even cost; cross-learning arm; "moment-matched aggregate posterior"; `RecurrentNetwork` with BayesFlow's padding mask; hourly weights from the training window |

Engineering review (`PlanReviewEng`):

| Id | Finding | Resolution |
|---|---|---|
| F1 | LightGBM and torch crash each other in one process on macOS | One OS process per benchmark family, lazy imports, libomp named in the README (section 11) |
| F2 | LightGBM lacked the information section 7 gave it; k = 0 raised | One fit per k, direct mode with lead columns, lag-free fit at k = 0, sorted quantiles (section 7) |
| F3 | The test window was already scored | Same as B2 |
| F4 | C3 was vacuous at short k | Same as M3; one call per model, zero-width bands count as missing |
| F5 | beartype is off for modules imported after the hook block | All modules imported inside the block; a test per module (section 11) |
| F6 | A hooked nested model function cannot be pickled for joblib | Module-level model bound with `functools.partial`; no nested functions; NumPy across processes (section 11) |
| F7 | No core budget; timings confounded by parallel jobs | 3 JAX workers, inner `n_jobs=1`, timing stage alone, seeds from the job index (section 11) |
| F8 | The cost claim had no break-even | Break-even count and single-series latency (section 8) |
| F9 | No independent review before the one-shot final run; gates not measurable | AGENTS.md in M0; numeric M3 thresholds; review gate before M6 (section 12) |
| F10 | BCa bootstrap returns NaN on identical forecasts; a trivial test; untested layouts and leaks | Percentile bootstrap; the test list of section 11 |
| F11 | `amortized_base` mixes prior value with a simulation gap | Arm removed; C2 restated on `svi` against `svi_base` (sections 7, 10) |
| F12 | `src` as import name; pandera classes under ty | No `__init__.py` outside `src`, the wheel is never published; schema objects (section 11) |
| F13 | CUDA wheels in the lock; lock size against the 500 KB hook; notebook size | CPU torch index on Linux; `requires-python = ">=3.14,<3.15"`; `uv.lock` and `notebooks/` excluded from the size hook |
| F14 | Network defaults; Chronos-2 input format; Chronos-2 sees only k days | Arguments set explicitly; pandas frames with rounded level names and explicit frequency; cross-learning arm and a statement of the asymmetry |
| F15 | Incomplete removal list; results schema undefined; check 2 uses simulations | List completed; schema fixed in section 11; check 2 kept: its simulations come from the fitted model and check the inference only, they stand in for no data |
