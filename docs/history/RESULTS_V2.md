# Results v2: the cold-start system

Everything below comes from `make v2` (the `v2` preset: 600 synthetic
series over 145 stores, 76 training days, 14 test days; 308 panel-training
series, 210 known-store cold series with at least one panel sibling, 82
series in 15 stores the panel never saw). Raw tables are in
`outputs/v2/summary_v2.md`, figures in `outputs/v2/figures/`. Every knob was
frozen in `config.py` (`V2`) before the first cold-test run; the review's
cuts (one guide, 49 152 windows, 25 epochs, depth 5) are in that preset.

The panel model is a `numpyro_forecast` custom model whose level/slope path
is integrated out by **dynestyx's Kalman filter** (`dsx.Filter` around
`dsx.plate` and `dsx.sample`); section 3 is about what that buys over
sampling the path, which is how the `numpyro_forecast` example does it.

## 1. Headline

**Against v1 on the same cold series, v2 does not forecast better** (section
9). Rebuilt on the v2 data and scored on the same 292 cold series, v1's
approach (the example panel model, a Gaussian-mixture prior, a fixed 14-day
amortizer) beats the v2 system by 0.008-0.015 of scaled CRPS (4-6%) and is
better calibrated (coverage 0.89-0.90 vs 0.84-0.87), on known and new stores,
at k = 14 and at k = 28 even though v1 reads only the last 14 days (the
paired interval excludes zero in three of those four comparisons). The whole
gap sits on stockout days: on in-stock days the two are tied, on severe
stockout days v2 over-predicts sales because its pooled availability curve
came out almost flat. v2 is the better *system* (any context length, day 0,
a dynamics prior that stays calibrated, the Kalman fit) and the better
experiment, but one modelling decision in it, a single shared availability
curve, cost more than everything else gained.

A new (store, product) series gets, from its store id and `k` days of sales,
a calibrated posterior over its parameters and state and a sales and
counterfactual-demand forecast in under two seconds for 210 series. The
amortized forecast beats a per-series mean-field variational fit under the
same prior at every context length on both cold splits (paired bootstrap
intervals exclude zero; 0.010-0.022 of scaled CRPS), is better calibrated
(90% coverage 0.85-0.89 vs 0.93-0.97), and is 10-15x faster once compiled.
Day 0 is served by the hierarchical predictive itself, which beats a
store-siblings baseline on known stores (not on new ones).

**Integrating the path out with dynestyx's Kalman filter is what makes the
hierarchical prior worth amortizing.** Fitting the same model with mean-field
SVI over the day-by-day innovations switches the random walk off (drift
scale 0.0009, slope scale 0.0004, against generator values of 0.026 and
0.010); the filtered fit keeps it (0.040, 0.008), recovers the per-series
levels (90% coverage 0.72 vs 0.32), bounds the evidence 524 nats tighter in
fewer steps, and forecasts the panel's test window 7% better (CRPS 1.476 vs
1.583). Downstream, an amortizer trained on the sampled-path fit's prior
believes levels do not move: its posterior for the demand level at the
forecast origin covers the truth 53% of the time at k = 28 (Kalman prior:
70%), and its forecasts get worse the longer the context (scaled CRPS +0.009
at k = 28 on known stores, +0.024 on counterfactual demand). The price is
compute: on a 2-core CPU dynestyx's filter costs 55 ms per SVI step against
5 ms for the sampled path (section 3.4).

The store context does not measurably improve sales forecasts at this
panel's density (2.4 series per store), and its small gain on the demand
forecast is the size of the variation between two separately trained
networks. The pooled availability curve is nearly flat (`b_avail` ≈ 36),
which biases the demand level low, caps the counterfactual uplift and, as
the head-to-head shows, over-predicts sales on stockout days. Endogenous
stockouts (demand is 1.27x the series mean on partial-stockout days and
1.57x on severe ones) make the curve hard to identify from daily sales, but
v1's model, whose per-series curves stay near the example's prior, does
much better on the same data, so the flat curve is a consequence of sharing
it across the panel, not a property of the data alone.

## 2. What changed after the adversarial review (`REVIEW_PLAN_V2.md`)

| review item | what the code does now |
| --- | --- |
| 1.1 hierarchies only on identified sites; `mu` hyperprior sd = example prior sd | `HIER_SERIES_SITES = (init_level, sigma)`; `GLOBAL_SITES = (drift_scale, phi_trend, tau_trend, b_avail, floor)` shared with the example's prior; `noise_loading` switched off (1.3) |
| 1.2 learned centredness | `LocScaleReparam(centered=Uniform)` on the two per-series hierarchies and on `b`, as the example |
| 1.6 / 7 drop the guide comparison | dropped; the low-rank run of the first model was worse anyway (ELBO 11 416 vs 11 224) |
| 2.1 state at the forecast origin | burn-in `t_train - k_max` (= 48) for every simulated window, `t_train - k` for the VI reference, `t_train` for day 0 (`Config.v2_burn_in`) |
| 2.2 `log_scale` population | Normal fitted to the log training means of the panel |
| 2.3 / 8 single-Normal predictive | `HierarchicalPrior.as_normal` (moment-matched; exact for global sites) replaces the hyper-draw mixture |
| 3.1 / 4 masking | `TimeSeriesNetwork(bidirectional=False)`; `inference_conditions` standardized |
| 3.4 / 12 `k_min = 1`, SBC per k | `k ~ U{1..28}`; held-out sets at k = 7, 14, 28 (`SimulationConfigV2.fixed_context`) |
| 4.1 / 5 known store = ≥ 1 sibling; paired store test | `split_series_keep_siblings`; `amortized_store_as_new` (store model, global context) on every known-store series |
| 4.3 / 5 attainable gain first | between-store share of coefficient variance in the generator: 70-75%; expected gain "small, holiday/activity only" (section 6) |
| 4.4 / 10 day-0 baseline, units | `store_sibling_forecast`; scores in sale units and scaled |
| 4.5b / 13 k strata | reported as calendar-confounded, not a success criterion |
| 4.5c / 12 VI at every k | yes (`svi_forecast_v2` with `burn_in = t_train - k`) |
| 4.5d / 9 recovery truths | demand at the origin from the hidden `true_demand`; `floor`/`b_avail`/noise reported without truth; series under 1 unit/day excluded from recovery (their scale ratio is unbounded) |
| 4.6 / 6 frozen knobs, no store model on panel series | `V2` preset frozen; the warm-vs-cold table of v1 is not repeated |
| (not in the review) | the level/slope path is integrated out by dynestyx's Kalman filter (section 3) |

Not taken: 3.3/15 (jittered store conditions) and 16 (hourly profile on the
panel series only).

## 3. Why a Kalman filter: integrating the path out with dynestyx

### 3.1 The problem with sampling the path

Given the static parameters, the panel model's level/slope path is
linear-Gaussian: `x_t = (level_t, slope_t)`, `x_t = A x_{t-1} + w_t` with
`A = [[1, phi], [0, phi]]`, and sales are `f_t (level_t + c_t) + eps_t` with a
known availability factor `f_t` and offset `c_t`. The example samples the
path through its innovations (`innovations` for the level, `markov_series`
for the slope): 2 x 76 x 308 = 46 816 extra latent variables. The data pin
down only running sums of those innovations, so their posterior is strongly
correlated along time. A mean-field guide cannot represent that correlation;
it pays the KL of narrowing every innovation independently and finds it
cheaper to shrink the innovation scales towards zero, i.e. to switch the
random walk off (Turner and Sahani, 2011, describe the same failure of
variational EM for time series). Non-centring does not help: both v2 fits
with a sampled path, centred or not, ended with a drift scale of 0.001.

The Kalman filter computes `log p(sales | static parameters)` exactly, so the
innovations leave the variational problem. dynestyx provides it: the model
builds a `dsx.DynamicalModel` (`LinearGaussianStateEvolution` +
`LinearGaussianObservation` with day-varying `H_t = f_t [1, 0]`, bias
`f_t c_t` and `R_t = s_t^2`) inside `dsx.plate("series")`, and the
`dsx.Filter(KFConfig(...))` handler adds the marginal log-likelihood as a
NumPyro factor and returns the filtered states, whose last mean and
covariance are saved for forecasting (`model/kalman.py`,
`make_hierarchical_panel_model(path="kalman")`).

### 3.2 Same model, two inference routes

`scripts/11_fit_panel_v2.py` fits `make_hierarchical_panel_model` twice with
the same priors, guide (`AutoNormal`, `init_to_median`) and optimizer
(one-cycle Adam + reduce-on-plateau); only the treatment of the path differs
(`outputs/v2/path_comparison.json`, `figures/path_comparison.png`).

| | dynestyx Kalman filter | sampled path (`innovations`) |
| --- | --- | --- |
| latent dimensions / guide parameters | 5 065 / 9 514 | 51 881 / 103 146 |
| SVI steps, wall time (incl. compile) | 10 000, 548 s | 25 000, 136 s |
| final negative ELBO (both bound `-log p(sales)`) | **12 402** (still falling) | 12 927 |
| `drift_scale` (generator mean 0.026) | 0.040 | 0.0009 |
| `tau_trend` (generator mean 0.010) | 0.0076 | 0.0004 |
| `phi_trend` (generator mean 0.79) | 0.55 | 0.54 |
| per-series `init_level`: rank corr. / median z / 90% coverage | **0.79** / -0.02 / **0.72** | 0.58 / 0.07 / 0.32 |
| `b_post_ramp` (launch step): rank corr. / 90% coverage | **0.56** / **0.73** | 0.30 / 0.27 |
| `b_discount_magnitude`: rank corr. / 90% coverage | 0.31 / 0.73 | 0.21 / 0.58 |
| `b_holiday_flag`, `b_activity_flag`: rank corr. | 0.88, 0.78 | 0.87, 0.77 |
| weekly profile: `seasonal_scale` (generator ≈ 0.083) | 0.060 | 0.054 |
| panel test window: CRPS (units) / 90% coverage | **1.476** / 0.86 | 1.583 / 0.82 |

The ELBO comparison is legitimate because both models define the same joint
distribution of parameters and sales, so both negative ELBOs bound the same
`-log p(sales)`; the filtered fit's bound is 524 nats tighter after fewer
steps, and its loss was still falling when the 10k-step schedule ended (the
earlier 25k-step run with a hand-written filter reached 12 282), so the table
understates the gap. Every per-series quantity that interacts with the level
(the level itself, the launch step, the discount coefficient whose
regressor is nearly constant within a series) recovers better once the path
is integrated out; effects identified by sharp events (holidays, activity
runs) recover equally under both. The shared slope dynamics are weakly
identified either way (`phi_trend` 0.55 vs 0.79): with the slope damped
faster than in the generator, the random walk takes over (drift scale 1.6x
the generator's).

### 3.3 What it buys at cold start

`scripts/13_train_amortizer_v2.py --kind store_latent` trains the store
amortizer (same architecture, same simulation keys) on the hierarchical
prior built from the sampled-path fit, and the evaluation runs it next to
the one built from the filtered fit, paired on the same forecast keys
(`figures/kalman_gain.png`):

| | k = 7 | k = 14 | k = 28 |
| --- | --- | --- | --- |
| known stores: scaled CRPS, sampled-path prior - Kalman prior | +0.002 [-0.000, 0.005] | +0.003 [0.000, 0.006] | **+0.009 [0.005, 0.014]** |
| known stores: same on counterfactual demand | -0.002 [-0.006, 0.003] | +0.004 [-0.002, 0.009] | **+0.024 [0.016, 0.032]** |
| new stores: sales / demand | -0.001 / -0.003 | +0.002 / +0.006 | **+0.005** / **+0.018** |
| 90% coverage of sales (Kalman / sampled-path prior), known stores | 0.89 / 0.87 | 0.87 / 0.86 | 0.87 / 0.84 |
| 90% coverage of the demand level at the origin, known stores | 0.83 / 0.77 | 0.74 / 0.61 | 0.70 / **0.53** |
| same, new stores | 0.84 / 0.69 | 0.64 / 0.53 | 0.62 / **0.40** |

The sampled-path prior says a product's level hardly moves (drift 0.0009),
so its amortizer is confident about the level and the confidence is
misplaced: the longer the context, the more level movement the window shows
that the prior rules out, and the worse the posterior. The SBC diagnostics
cannot see this (that amortizer is perfectly calibrated against its own
simulator; it even reports more contraction on `log_scale`, 0.93 vs 0.84);
only real cold series with a known truth expose it. At k = 7 the windows are
too short for level movement to matter, and at day 0 the sampled-path prior
is narrower and closer to nominal coverage (0.93 vs 0.998; scaled CRPS within
0.011, intervals include zero): there the filtered fit's over-estimated drift
accumulates over the 76-day burn-in and over-disperses the predictive.

### 3.4 Cost, and how dynestyx was integrated

dynestyx is general: any linear-Gaussian (or nonlinear, with EKF/UKF/EnKF/
particle filters) state space model, several backends, missing data,
smoothing, simulation. Generality has a CPU price for this 2-state model.
Per value-and-gradient of the panel's log-likelihood (308 series x 76 days):

| filter | ms per value+grad | 25k SVI steps |
| --- | --- | --- |
| dynestyx, `cuthbert` backend (square-root, QR per step), sequential / parallel-in-time | 544 / 741 | ~4 h |
| dynestyx, `cd_dynamax` backend (covariance form) — used | 36 | ~23 min (55 ms per full SVI step) |
| a hand-written scalar 2-state filter (v2's first version, now removed) | 1.7 | ~2.5 min |

All three give the same log-likelihood, gradient and filtered state
(`tests/test_kalman.py` pins both dynestyx backends to a brute-force dense
Gaussian marginal). The square-root filter is the one to use on an
accelerator, where its parallel-in-time scan pays off. For this pipeline
the panel fit runs 10k steps (9 minutes).

Integration notes for anyone combining `numpyro_forecast` with dynestyx:

- The `dsx.Filter` handler sits inside the model function, so SVI,
  `Predictive` and the `numpyro_forecast` drivers need no special handling
  (no handler around each driver call).
- dynestyx's nesting order puts `Filter` outside `dsx.plate`; the
  `DynamicalModel` must be built inside the plate (dynestyx reads per-series
  event shapes from it), and `dsx.plate` does not take `dim`.
- Day-varying `H`, `R` and bias: the documented route is callables of `t`,
  supported by the `cuthbert` backend only. Plate-batched callables must be
  pytrees (an equinox `Module` holding a `(series, time, ...)` array,
  `TimeIndexed`) so dynestyx can vmap them per series. dynamax's own
  convention, a leading time axis on the arrays, also passes through the
  `cd_dynamax` backend, although dynestyx documents that backend as
  constant-parameter only; the tests guard this.
- dynestyx's `Simulator` rollout (`predict_times`) needs callable
  parameters, so forecasts roll out from the filtered terminal state with a
  20-line forward simulation (`simulate_forward`).

## 4. The kept panel fit

Recovery after the filtered fit (292 series with ≥ 1 unit/day;
`outputs/v2/panel_recovery.parquet`):

| parameter | rank corr. | posterior mean / truth mean | median z | MAD of z | 90% coverage |
| --- | --- | --- | --- | --- | --- |
| `init_level` | 0.79 | 0.67 / 0.76 | -0.02 | 1.44 | 0.72 |
| `b_holiday_flag` | 0.88 | 0.17 / 0.21 | -0.17 | 1.56 | 0.68 |
| `b_activity_flag` | 0.78 | 0.09 / 0.15 | -0.17 | 1.30 | 0.78 |
| `b_discount_magnitude` | 0.31 | 0.54 / 0.76 | -0.52 | 1.33 | 0.73 |
| `b_post_ramp` | 0.56 | 0.31 / 0.42 | -0.43 | 1.49 | 0.73 |
| seasonal amplitude | 0.33 | 0.054 / 0.083 | -1.03 | 1.73 | 0.57 |
| weekly profile (mean corr.) | 0.50 | | | | |

Still shrunk: the weekly profile (eleven observations per weekday against
noise of 0.3 is a signal-to-noise ratio near one), the discount coefficient
(per-series magnitude is almost constant, so the regressor is an on/off
switch) and the slope dynamics. The slopes of posterior mean on truth are
small because a few series with large scale ratios dominate the truth's
spread; the rank correlation is the robust reading. The availability curve:
`log b_avail` 3.59 ± 0.10 (factor ≈ 1 unless availability is almost zero),
`floor` 0.14: far too flat, and the main reason v1 forecasts better
(section 9).

## 5. The amortizers

Three estimators of identical architecture (`CouplingFlow` depth 5 on 19
targets, `TimeSeriesNetwork` with a unidirectional GRU over left-padded,
masked windows of up to 28 days), each trained on 49 152 simulations
(burn-in 48, 20% new-store windows) in about 7.5 CPU minutes: with the store
context (posterior mean and sd of the store's coefficient locations) as
direct conditions, without it, and with it on the sampled-path prior. All
are calibrated on their own held-out simulations (calibration error ≤ 0.04
on every target and every k).

Contraction (1 − posterior/prior variance) on held-out simulations, store
model (known / new store where it differs):

| target | k = 7 | k = 14 | k = 28 |
| --- | --- | --- | --- |
| `log_scale` | 0.83 | 0.84 | 0.86 |
| `level_last` | 0.34 | 0.44 | 0.38 |
| `log_sigma` | 0.64 | 0.73 | 0.80 |
| `b_holiday_flag` | 0.34 / 0.00 | 0.59 / 0.11 | 0.68 / 0.46 |
| `b_activity_flag` | 0.21 / 0.03 | 0.38 / 0.05 | 0.44 / 0.22 |
| `b_discount_magnitude` | 0.00 | 0.18 / 0.00 | 0.03 |
| weekly profile, `b_avail`, `floor`, dynamics | ≈ 0 | ≈ 0 | ≈ 0 |

The scale is learned from the first week; holiday and activity effects need
their events to occur in the window; the weekly profile is not learnable from
≤ 4 observations per weekday under this noise; the global sites arrive as
the panel posterior. In simulation the store context is worth a lot for the
holiday and activity coefficients — there the store's location is exactly
what the prior says it is.

## 6. Cold start

Scaled CRPS on sales (divided by the series' training mean, floored at one
unit), 14-day horizon, realized availability; `outputs/v2/summary_v2.md` has
coverage, width, demand CRPS, strata and timings.

| split | k | amortized, store | amortized, no store | amortized, sampled-path prior | per-series VI | avail.-adjusted seasonal naive | day 0: hier. predictive | day 0: store siblings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| known store | 0 | | | | | | **0.608** | 0.706 |
| known store | 7 | **0.236** | 0.237 | 0.238 | 0.257 | 0.291 | | |
| known store | 14 | **0.229** | 0.230 | 0.232 | 0.241 | 0.321 | | |
| known store | 28 | **0.230** | 0.232 | 0.239 | 0.240 | 0.282 | | |
| new store | 0 | | | | | | 0.568 | **0.535** |
| new store | 7 | 0.255 | 0.256 | **0.254** | 0.276 | 0.309 | | |
| new store | 14 | 0.245 | 0.245 | 0.247 | 0.264 | 0.351 | | |
| new store | 28 | **0.237** | 0.238 | 0.243 | 0.255 | 0.313 | | |

Paired bootstrap against the store-aware amortizer (difference in scaled
CRPS, 95% interval; positive = worse than the amortizer):

- per-series mean-field VI: +0.022 [0.017, 0.027] (k = 7), +0.013 [0.008,
  0.017] (14), +0.010 [0.006, 0.014] (28) on known stores; +0.020, +0.020,
  +0.018 on new stores, all intervals excluding zero; on counterfactual
  demand +0.019 to +0.040.
- availability-adjusted seasonal naive: +0.05 to +0.11 everywhere.
- sampled-path prior: section 3.3.
- the clean store-context test (store model with the global context on the
  same known-store series): +0.0007 [-0.0001, 0.0015] (k = 7), +0.0005
  [-0.0003, 0.0015] (14), +0.0001 [-0.0009, 0.0012] (28) on sales; on
  counterfactual demand +0.002 to +0.003 at every k, intervals excluding zero. By panel siblings
  the sales gain is within ±0.001 in every group.
- the no-store network on the same series: sales within ±0.002, but
  counterfactual demand *better* by 0.004-0.014 at k ≥ 14 (intervals exclude
  zero). Two separately trained networks differ by about as much as the
  store context is worth inside one network, so the store context's value
  cannot be claimed at this panel's density.

Calibration: 90% coverage 0.85-0.90 for the two Kalman-prior amortizers at
every k (0.83-0.87 for the sampled-path prior), 0.93-0.97 for the VI reference (its intervals are 1.4-1.5x wider), 0.64-0.83 for the
naive baselines. Day 0 is over-dispersed (0.998), section 3.3.

Timing (210 known-store series, k = 14, 500 draws each, 2 CPU cores):
amortized 1.6 s cold / 1.7 s warm, per-series VI 29 s cold / 20 s warm
(10 000 steps, vectorized), seasonal naive 0.02 s. The first amortized call
of the session pays ~8 s of compilation.

Strata (known stores): with a severe stockout in the context the amortizer
scores 0.252 / 0.235 / 0.238 (k = 7 / 14 / 28) against 0.300 / 0.255 / 0.249
for the VI reference; its demand CRPS there is 0.23 / 0.19 / 0.20.

Day 0: the hierarchical predictive with the store beats the store-siblings
baseline on known stores by 0.098 [0.044, 0.163] of scaled CRPS; on new
stores the siblings baseline (then the pooled panel by weekday) is better by
0.033 [0.016, 0.051]. The first week of sales cuts the scaled CRPS from 0.61
to 0.24; the next three weeks change it by 0.01.

## 7. The amortized posterior against the truth of the cold series

Only synthetic data allow this. Store model, 207 known-store series with ≥ 1
unit/day (`outputs/v2/amortizer_recovery_v2.parquet`), k = 7 / 14 / 28:

| quantity | rank corr. | median z | MAD of z | 90% coverage |
| --- | --- | --- | --- | --- |
| log demand at the origin | 0.96 / 0.97 / 0.97 | -0.82 / -0.98 / -0.93 | 0.84 / 1.01 / 1.24 | 0.83 / 0.74 / 0.70 |
| holiday effect (units) | 0.63 / 0.70 / 0.76 | -0.15 / -0.17 / -0.05 | 1.03 / 1.08 / 1.21 | 0.84 / 0.80 / 0.78 |
| activity effect (units) | 0.31 / 0.38 / 0.57 | -0.11 / -0.13 / -0.20 | 0.93 / 1.10 / 1.06 | 0.86 / 0.83 / 0.84 |
| discount effect (units) | 0.34 / 0.35 / 0.39 | -0.35 / -0.35 / -0.35 | 0.93 / 0.97 / 0.88 | 0.84 / 0.84 / 0.86 |
| seasonal amplitude (units) | 0.36 / 0.36 / 0.40 | -0.76 / -0.84 / -0.65 | 1.54 / 1.52 / 1.44 | 0.69 / 0.71 / 0.72 |
| `phi_trend` | ≈ 0.06 | -4.5 | 1.8 | 0.14 |

The level is ranked almost perfectly and biased low by about one posterior
sd: the quantity compared is the hidden *demand*, and the model's level is
calibrated to *sales* through a flat availability curve, so the demand lost
to stockouts is missing from it. Holiday effects are learned from the window
(rank correlation 0.63 → 0.76 with k) with honest spread; the discount
effect and the weekly profile mostly repeat the prior; `phi_trend` is a
global site the window cannot inform, so its bias is the panel's. The VI
reference on the same series is over-dispersed on the level (MAD of z
0.38-0.72, coverage 0.90-0.98) and badly biased on the weekly profile
(median z -2.4 to -3.2, coverage 0.30-0.40) and the discount effect (median
z -1.0 to -1.5): mean-field over the burn-in innovations — the section-3
failure again, in the per-series reference.

Pre-registered store gain (review 4.3): in the generator 70-75% of the
coefficient variance is between stores, so a perfectly known store location
would halve the coefficient uncertainty of a new product. With 2.4 series
per store the panel's store locations are barely more informative than the
population (`b_tau` 0.04-0.11, `b_scale_store` at its prior for singleton
stores). A panel with ten products per store, or stores that differ more
than products within a store, is where the store context would pay.

## 8. Takeaways, challenges, improvements

**Takeaways.**

- v2 does not forecast cold series better than v1 (section 9). On the same
  series v1's approach is 4-6% better in scaled CRPS and better calibrated;
  the gap is entirely on stockout days, where v2's flat shared availability
  curve over-predicts sales. A system-level comparison on the same data
  should have come before the v2 results were written, not after.
- The cold-start system works as designed: one amortizer serves any context
  from 1 to 28 days (day 0 from the predictive), returns calibrated
  posteriors and forecasts, and beats both a per-series variational fit and
  the structure-free baselines at every k on known and new stores, at a
  fraction of the cost.
- Integrate out what you can before running mean-field SVI. dynestyx's
  Kalman filter turns the panel fit from 51 881 latent variables into 5 065,
  keeps the random walk that mean-field SVI over innovations switches off,
  and gives a hierarchical prior whose amortizer stays calibrated as the
  context grows. The cost is ~10x per step on CPU against the sampled path.
- The amortizer inherits its prior's mistakes silently: SBC against the
  simulator was perfect for the sampled-path prior. Checking a prior's
  dynamics against held-out series (or the generator truth, when there is
  one) is not optional.
- Hierarchies belong on what the data identify, but "weakly identified per
  series" is not a licence to share a parameter across the panel: sharing the
  availability curve let a confounded pooled estimate (flat) override the
  example's prior, and that one choice cost more than the Kalman filter and
  the hierarchy gained.
- The store context is a second-order effect at this panel's density; the
  first week of sales (0.61 → 0.24) and the counterfactual-demand question
  are where the value is.
- Endogenous stockouts make the availability curve hard to learn from
  daily sales. A model that pools it freely learns it flat; one that keeps
  the example's per-series prior forecasts stockout days far better. The
  prior matters more than the data here, which is a reason to bring in the
  hourly structure.

**Challenges.**

- Mean-field SVI on the hierarchical model needed three rounds (collapse to
  complete pooling; dead random walk; collinear noise terms) before the
  recovery diagnostics looked like a fit. Each was cheap to diagnose because
  the synthetic truth gave a verdict in minutes; on real data the same
  failures would have looked like a converged ELBO.
- dynestyx on CPU: the backend that documents time-varying parameters is 15x
  slower than the one that accepts them through dynamax's array convention,
  and the panel fit was stopped at 10k steps with its loss still falling.
- Network-to-network variation of the amortizer (~0.005-0.01 of demand
  CRPS) is as large as some effects of interest; seeds should be averaged
  before claiming them.
- Series that die in the training window widen the `log_scale` population
  behind the over-dispersed day-0 forecast, as does the over-estimated
  drift accumulated over the 76-day burn-in.

**Improvements, in order of expected value.**

1. Give the v2 model the example's per-series availability curve back (or a
   hierarchy on it with the example's prior as the hyperprior), keep the
   Kalman fit and everything else, and rerun the head-to-head: on in-stock
   days v2 already ties v1, so this is where the gap should close. Beyond
   that, fit the curve from the hourly structure or model the stockout
   propensity jointly, which addresses the endogeneity itself.
2. Use the filter's exact marginal likelihood further: the weakly identified
   global dynamics (`phi_trend`, `tau_trend`) and the hierarchical scales
   could be estimated by type-II maximum likelihood or with a full-rank
   guide on the ~30 global sites (`AutoGuideList`), now that no innovations
   compete for the guide.
3. Run the fit on an accelerator with dynestyx's `cuthbert` parallel-in-time
   filter, or contribute a covariance-form time-varying path to dynestyx's
   `cd_dynamax` backend; either removes the 10k-step compromise.
4. Average amortizers over training seeds before attributing small effects;
   trim the `log_scale` population to live series.
5. Real data (`--source huggingface`) and a foundation-model baseline
   (`scripts/06_fm_baseline.py` is the stub): the claim "small custom
   amortized models beat foundation models at cold start" is still untested.

## 9. Head-to-head with v1 on the same cold series

v1 (`RESULTS.md`) and v2 were first evaluated on different synthetic panels,
so their headline numbers (v1 0.211 at k = 14 against v2 0.229) say nothing
about which approach is better. `scripts/17_v1_vs_v2.py` rebuilds v1 exactly
as the `full` preset ran it — the example panel model with the path sampled
by `innovations` (40k SVI steps, 241 s), the 4-component Gaussian-mixture
prior on its pooled per-series posteriors, the fixed-14-day amortizer (32 768
windows, burn-in 28) — but on the v2 panel-training series, and scores every
approach on the same v2 cold series with shared forecast keys
(`outputs/v2/v1_vs_v2_*.parquet`).

| split | k | v1 (GMM prior, 14-day amortizer) | v2 (Kalman prior, store) | v2 (sampled-path prior) | v1 - v2, paired [95% CI] |
| --- | --- | --- | --- | --- | --- |
| known store | 0 | 0.599 (cov. 0.89) | 0.608 (cov. 1.00) | | -0.009 [-0.029, 0.013] |
| known store | 14 | **0.220** (cov. 0.90) | 0.229 (cov. 0.87) | 0.232 | **-0.008 [-0.013, -0.005]** |
| known store | 28 (v1 uses 14) | **0.220** (cov. 0.90) | 0.229 (cov. 0.87) | 0.239 | **-0.010 [-0.015, -0.005]** |
| new store | 0 | **0.525** (cov. 0.91) | 0.572 (cov. 1.00) | | **-0.047 [-0.069, -0.021]** |
| new store | 14 | **0.229** (cov. 0.89) | 0.244 (cov. 0.85) | 0.246 | **-0.015 [-0.021, -0.009]** |
| new store | 28 (v1 uses 14) | 0.229 (cov. 0.89) | 0.238 (cov. 0.84) | 0.243 | -0.009 [-0.018, 0.002] |

(Scaled CRPS on sales; coverage of the 90% interval.) On counterfactual
demand v1 is also better or tied (-0.004 to -0.019). v2's extra 14 days of
context at k = 28 do not help it (0.229 at both k on known stores).

Where the gap comes from, by the realized availability of the test day (k = 14):

| test days | share | scaled CRPS v1 / v2 | median bias v1 / v2 | 90% coverage v1 / v2 |
| --- | --- | --- | --- | --- |
| known store, in stock (≥ 0.9) | 0.79 | 0.227 / 0.227 | -0.01 / -0.03 | 0.90 / 0.91 |
| known store, partial (0.5-0.9) | 0.16 | 0.232 / 0.253 | +0.01 / +0.09 | 0.92 / 0.90 |
| known store, severe (< 0.5) | 0.05 | **0.083 / 0.189** | +0.01 / **+0.21** | 0.85 / **0.28** |
| new store, in stock | 0.76 | 0.237 / 0.239 | -0.03 / -0.06 | 0.88 / 0.89 |
| new store, partial | 0.17 | 0.234 / 0.266 | +0.03 / +0.10 | 0.92 / 0.89 |
| new store, severe | 0.07 | **0.137 / 0.242** | -0.04 / **+0.23** | 0.85 / **0.32** |

On in-stock days the two approaches are tied. On stockout days v2 predicts
nearly normal sales (median bias +0.21 of the series mean on severe days,
coverage 0.28): its availability curve is a single panel-wide parameter that
the fit drove almost flat (`b_avail` ≈ 36, so the factor is ≈ 1 down to ~10%
availability), with stockout dips absorbed instead by a larger noise
population (`sigma` median 0.45 vs v1's 0.18) and a faster random walk
(drift 0.040 vs v1's 0.009; generator 0.026). v1's model keeps a per-series
curve whose posterior stays near the example's prior (`b_avail` median 2.2,
floor 0.04); pooled into the mixture prior, it forecasts stockout days as
the generator produces them. The prior is doing the work, not the data, but
it is the right prior.

What v2 still does better, on the same series: the discount effect, the
weekly amplitude and the demand level are recovered at least as well (90%
coverage 0.84 vs 0.70, 0.71 vs 0.47, 0.74 vs 0.68 on known stores at k = 14);
any context from 1 to 28 days instead of exactly 14; a day-0 forecast for
known stores that ties v1's (for new stores it is worse and over-dispersed);
and, against its own sampled-path version, a prior whose dynamics keep the
amortizer calibrated as the context grows. Improvement 1 in section 8 is the
direct test of whether v2 with v1's availability curve beats both.

