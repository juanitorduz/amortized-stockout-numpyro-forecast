# Adversarial review of PLAN_V2.md

Stance: senior Bayesian statistician / ML engineer. Checked against the v1 code, `outputs/full`
(panel: 300 series over 132 stores; series-per-store histogram 1:43, 2:43, 3:27, 4:9, 5:6, 6:4),
and the installed `bayesflow 2.1.0` source. Constraints taken as given: SVI only, 2 cores,
synthetic data, ~1 h for the whole v2 pipeline. Ranked by severity within each section.

---

## 1. Panel model v2 (fully hierarchical, non-centred)

**1.1 "Nests the example" is false; the predictive gets wider for everything 76 days cannot identify.**
`theta_s = mu + tau z`, `mu ~ N(loc, 1)`, `tau ~ HalfNormal(prior scale)` has marginal sd
`sqrt(1 + tau^2)` > the example's prior sd for every site. For `logit phi_trend`, `log tau_trend`,
`log drift_scale`, `log b_avail` the per-series likelihood is flat (v1 contraction <= 0.16, v1 panel
`phi_trend` 0.37 vs truth 0.8), so `z_s ~ N(0,1)` a posteriori, the ELBO is flat in `tau`, and the
hierarchical predictive for a new series is the *hyperprior* `N(loc, 1 + tau^2)`: wider than v1, and
the amortizer must then learn a harder task for nothing. Fix: hierarchies only on sites 76 days
identify per series (`init_level`, `sigma`-ish, `floor` on stockout series, `seasonal`, `b`); keep
fixed priors for the dynamics parameters and `b_avail`; set the `mu` hyperprior sd to the example's
prior sd (not 1).

**1.2 Hard non-centring under mean-field is not "the standard fix"; it is the fix for one regime.**
Non-centring helps where per-series data are weak (the v1 seasonal collapse to 0.017 is that
regime: shared `seasonal_scale`, centred `ZeroSumNormal`). For strongly identified sites
(`init_level`, `b_holiday` with 76 days) the non-centred posterior has `z_s ~ (theta_hat - mu)/tau`,
i.e. strong `z`-`tau`-`mu` correlations that a diagonal guide cannot hold, and mean-field then
*over*-disperses or biases `tau`. The model already has learned centredness
(`centered_b`, `centered_drift` as `Uniform` sites feeding `LocScaleReparam`); use the same pattern
for every new hierarchy instead of hard-coding `z`. Then let `panel_recovery` decide.

**1.3 `sigma` and `noise_loading` are not separately identified; two hierarchies on them is noise.**
`sigma_t = factor (sigma + noise_loading softplus(level)) + 0.02` with `level ~ 1` makes
`sigma + 1.31 noise_loading` the identified quantity. Panel v1 posteriors: within-series sd 0.027 /
0.023, between-series sd of means 0.078 / 0.141, the split prior-driven. Put the hierarchy on one
combined noise level, keep the other at its fixed prior (or drop `noise_loading`).

**1.4 The store-level global hierarchy with ~2.3 series per store is a three-level non-centred stack
with a ridge.** 43 of 132 stores are singletons: `b_s - b_mu = b_tau z_store + b_scale_store z_s`
has an exact split ridge; `b_scale_store` for singletons stays at its prior; mean-field picks an
arbitrary split and `b_tau` is identified only through the 89 multi-series stores. Consequences:
(a) "store context" for a singleton store is one sibling series' coefficients, not store knowledge;
(b) for `discount` (magnitude ~0.12 on half the days, noise sd ~0.25) a store loc has OLS sd ~0.5
from one series, larger than the generator's between-store sd 0.3: unidentifiable, so the store
context carries information only for `holiday`/`activity`. State this in the plan and stratify the
store-context gain by number of panel siblings.

**1.5 Recovery "against generator truth" has no truth for several parameters.** The generator has no
`b_avail`, `floor`, `sigma`, `noise_loading`; its floor is a mechanism (15% of stockout days leak
U(0.1,0.5), identical across series, so `tau_floor` truth is ~0) and its noise is Gamma(16)
multiplicative. Define the implied truth (fit the factor curve to the hour-level mechanism's
`E[sales|avail]/demand`; noise sd at the series mean level) or mark those panels "no truth". Also
the generator clips `mu >= 0.05` and the panel `scale` is the training-mean normalizer, not the
generator's `scale`: the "scale" recovery is plumbing, not inference.

**1.6 The guide comparison is the wrong object and costs ~10 min.** `AutoLowRankMultivariateNormal
(rank 16)` over ~55k latents (45k innovations) spends its rank on nothing; the correlations that
matter are each global scale against its `z`s. If kept, make it `AutoGuideList` (MVN on the ~30
global sites, `AutoNormal` on the rest) vs `AutoNormal`. Cheapest: drop it, keep `AutoNormal` with
learned centring, report recovery.

## 2. Hierarchical predictive prior with store context

**2.1 Right object, wrong initial state (v1 code review A2, still open).** The hierarchy gives
`init_level` at panel day 0; the cold context starts at day `76 - k`. With generator drift
`exp(-3.5) ~ 0.03/day` the level sd accumulated over 76 days is ~0.26 on a level of ~1, not
negligible, and the launch step (+0.6 on the latent axis) sits inside that period. "Burn-in stays at
28" is therefore a mis-specified predictive, worst at k = 0 where nothing corrects it. Fix: burn-in
`= t_train - k` from `init_level + b_launch(store or global)`, or put a population on the panel's
terminal states (`terminal_states` already exists) and simulate backwards-free from day `76 - k`.
Either is seconds of compute.

**2.2 `log_scale` has no hierarchy and is not mentioned.** The panel normalizes by training mean;
the single-series model needs a population for `log_scale`: fit it to the 300 log training means
(and note the top-N selection). At k = 0 this term dominates the forecast spread.

**2.3 The `MixtureSameFamily`-over-hyper-draws density is near-pointless and slightly wrong.**
Components differ in `mu` by the hyperposterior sd (~`tau/sqrt(300)`), so the mixture is a single
diagonal Normal with variance `tau^2 + Var(mu)` to within ~1%. Use that (one site, exact, cheap).
What it gets wrong as planned: (a) hyper draws and store draws must share the posterior sample index
(or the correlation is dropped; immaterial under mean-field, but say so); (b) `seasonal` is
isotropic `ZeroSumNormal(seasonal_scale)` in the free basis, so the "rotate to weekday order" step is
a no-op for the prior (it matters only for recovery plots); (c) the terminal state is not in the
prior; the reference handles it via burn-in innovations, which must match 2.1.

**2.4 Leaks and non-leaks.** Panel fit never sees cold series: correct. Sibling-series leakage via
singleton stores (1.4) is legitimate but is what "store context" means for a third of stores.
Hourly profile and top-N still use all series (v1 C3/C4). See 4.2 for the only clean test.

## 3. Variable-k amortizer

**3.1 Bidirectional GRU plus left-padding destroys the backward branch.** `TimeSeriesNetwork` is
`Conv1D(same)` -> `SkipRecurrentNet` (forward GRU + backward GRU on the flipped sequence + skip
conv); it ignores `mask` (`call(self, x, training, **kwargs)` drops kwargs; `SkipRecurrentNet.call`
never passes one). The backward GRU's final state is reached after reading `28 - k` padding steps
last; for k = 7 that is 21 zeros after the data. The network can learn to hold state through them
using the mask channel, but it costs capacity and is exactly what masking exists for. Options:
(a) `bidirectional=False` (left-padding then only sets the forward initial state); (b) use
`bf.networks.RecurrentNetwork`, which forwards `mask` to Keras GRU, with `summary_mask` through
`build_adapter(summary_mask=...)`; the estimator also passes that mask into the summary
`Standardization` moments. (b) is the right tool; (a) is the one-line fallback.

**3.2 Standardization with padding.** Summary moments reduce over (batch, time) per channel; with
k ~ U[7,28] ~38% of positions are padding, so `log1p(sales)` mean and `availability` mean are
biased and the padded value is no longer 0 after standardization (it becomes `-mean/sd`). Not fatal
(an affine shift the network undoes) but the "zeros + mask" story in Section 6 is wrong as written;
`summary_mask` fixes it. Also: `inference_conditions` must be added to `standardize=[...]`
(v1 lists only the two other keys) or scaled by hand.

**3.3 The store conditions are 133 discrete points.** 132 known-store vectors plus one new-store
vector carrying 20% of the training set as a point mass. Fine for the evaluation as designed, but
the network learns a lookup table, not "how to use store statistics"; do not describe the ablation
as generalization. Jitter known-store conditions (bootstrap the store draws per window) if a
continuous conditioning surface is wanted.

**3.4 k coverage.** k in 1..6 is served by nothing (trained k >= 7, k = 0 by the predictive). Either
`k_min = 1` (free) or say so. SBC "per k" needs separate simulated test sets at k = 7, 14, 28.

**3.5 Budget.** Sequence 28 (2x v1), 65 536 windows (2x), 30 epochs (0.75x), depth 6: ~3x v1's
6.5 min = 18-20 min per amortizer, not 15. See Section 5.

## 4. Evaluation protocol

**4.1 Known-store definition leaks "new store" into it.** Random 40% of series as known-store with
stores drawn uniformly over 150 means some cold series have zero panel siblings (a store with 4
series has P ~ 12% that all three others are cold). Define known-store = store with >= 1 panel
series (report the sibling count) and route the rest to new-store, or split by store first.

**4.2 The clean store-context test is paired on the same series.** For each known-store cold series
evaluate (i) with its store conditions and (ii) with the global conditions (the new-store
treatment). That isolates "store context helps". The actual new-store split then tests only
"calibrated on unseen stores". As written, known-vs-new compares different series and the "degrades
gracefully" claim has no paired reference.

**4.3 Pre-compute the attainable gain before building anything.** Generator: between-store sd 0.3,
within-store ~0.16, 14-day OLS sd on `b_holiday` ~0.14. Store context roughly halves the posterior
variance of `b_holiday`/`b_activity`, nothing for `discount` (1.4): expected scaled-CRPS gain
~1-3%, at the edge of what 240 series detected in v1 (+-0.005). A 5-minute oracle simulation (true
store `b` vs marginal) tells you whether the headline experiment can succeed; if not, widen the
generator's between-store sd and say so, or pre-register a null.

**4.4 k = 0.** Needs 2.1 and 2.2 fixed, else it is biased by construction. Its fair competitor is
not "seasonal naive" (impossible at k = 0) but a store-level baseline: mean sales and weekly profile
of the store's panel siblings, scaled to the store median. Score k = 0 in units as well as scaled
(the scaled normalizer is the series' own training mean, which nobody knows at k = 0).

**4.5 Unfair comparisons to avoid.** (a) Store-aware amortizer on panel-training series (Section 4
of v1): the store conditions were estimated from those series; use only the no-store amortizer
there, or drop the warm-vs-cold table. (b) "Improves monotonically with k" is a property of the
data, not a success criterion: all cold series share one calendar, so k = 7 is days 69-76 with one
weekend and no holiday block; k strata are calendar-confounded. Report, don't require.
(c) Per-series SVI only at k = 14: label it so; with the single-Normal prior (2.3) it costs ~30 s per
k, so run it at every k. (d) Recovery of the amortizer against truth needs the generator's latent
`level`/`slope` at each forecast origin (not in the planned `series_truth` columns) and has no
truth for `floor`/`b_avail`/noise (1.5).

**4.6 The cold-validation split is gone.** v2 adds knobs (k range, 20% share, depth 6, guide,
hyperprior sds). Keep ~20% of known-store cold series as validation, or freeze every knob in
`config.py` before the first cold-test run, as v1 did.

## 5. Compute

Plan's own sum is 62 min; realistic: panel 5, two guides 8-10, amortizers 2x18-20, eval 10,
figures 2 = 65-75 min on 2 cores, over budget before any rerun. Cuts, cheapest first: drop the
guide comparison (-10); single-Normal predictive instead of the 500-component mixture (SVI reference
2-3x faster); 49 152 windows, 25 epochs, depth 5, `bidirectional=False` (-6 to -8 per amortizer);
burn-in `76 - k` costs seconds. Result ~40-45 min with headroom for one re-run.

---

## Must / should / nice

**Must**
1. Hierarchies only on identifiable sites; `mu` hyperprior sd = example prior sd (1.1); one noise
   hierarchy, not two (1.3).
2. Learned centredness via `LocScaleReparam(centered=site)` for every new hierarchy, as the model
   already does for `b` and `drift` (1.2).
3. Predictive state at the forecast origin: burn-in `t_train - k` from `init_level + b_launch`, or a
   terminal-state population; `log_scale` population from the log training means (2.1, 2.2).
4. Mask the recurrent summary properly: `RecurrentNetwork` + `summary_mask`, or at minimum
   `bidirectional=False`; add `inference_conditions` to `standardize` (3.1, 3.2).
5. Paired store-context test on the same known-store series (store vs global conditions), with the
   known-store set defined by >= 1 panel sibling; oracle gain computed first (4.1-4.3).
6. Remove the store-aware amortizer from any evaluation on panel-training series; keep a
   cold-validation split or freeze knobs explicitly (4.5a, 4.6).
7. Drop the guide comparison; cut simulation/epochs/depth to fit 45 min (Section 5).

**Should**
8. Replace the hyper-draw mixture by a single diagonal Normal predictive (2.3).
9. `series_truth` with per-day latent `level`/`slope`; define implied truths for `floor`, `b_avail`,
   noise or label those panels "no truth" (1.5, 4.5d).
10. k = 0 against a store-sibling baseline, scored in units too (4.4).
11. Stratify store-context gain by sibling count; report `b_tau`/`b_scale_store` identification
    from multi-series stores only (1.4).
12. `k_min = 1`; separate SBC sets at k = 7, 14, 28; SVI reference at every k (3.4, 4.5c).
13. Report k strata as calendar-confounded; drop "monotone in k" from the success criteria (4.5b).

**Nice**
14. `AutoGuideList` (MVN on globals, Normal on the rest) if a guide comparison is ever revived (1.6).
15. Jittered store conditions for a continuous conditioning surface (3.3).
16. Hourly profile and top-N on panel-training series only (2.4).
17. Widen the generator's between-store sd (documented) if the oracle gain in 4.3 is below the
    detectable threshold.
