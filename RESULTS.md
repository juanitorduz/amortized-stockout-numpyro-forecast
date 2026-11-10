# Results: the consolidated cold-start system

The final run of the system specified in [`PLAN_FINAL.md`](PLAN_FINAL.md),
scored against the criteria fixed there before the run. All numbers come from
`outputs/final/` (`summary.md` holds every table, `evaluation.json` the
criteria, `figures/` the plots). The data are the synthetic stand-in of
FreshRetailNet-50K with a hidden true demand; v1 and v2 are the two earlier
iterations ([`docs/history/`](docs/history/)), whose forecasts were frozen
before this run and are scored here on exactly the same cold series.

## 1. Summary

**What the system does.** It gives a product it has never seen a calibrated
probabilistic forecast from 7 days of sales. The forecast is conditional on
the availability you expect, and it comes with a counterfactual "if it had
been in stock" demand forecast. The cost is about 2 seconds for 210 series,
with no refit. On 292 cold series (210 in stores the panel knows, 82 in 15
stores it never saw):

- With 7 to 28 days of history it is 35-50% better than seasonal naive
  (scaled CRPS 0.22-0.24 against 0.35-0.44) and 20-35% better than the
  availability-adjusted naive. Its 90% intervals cover 86-90% of sales.
- It beats v2 at every context length from 7 to 28 days on both splits
  (paired, 95% intervals below zero; at day 0 the two tie). The gain is largest on sold-out days, which was v2's failure:
  0.119 against 0.188 on known stores, and 0.165 against 0.241 on new
  stores.
- It ties v1 on sales (difference +0.000, 95% interval ±0.004). It beats v1
  on the counterfactual demand forecast (−0.007 [−0.012, −0.002] on known
  stores, −0.006 [−0.012, −0.000] on new ones). On in-stock days it is
  slightly better than v1 (significant on new stores only).
- It matches exact per-series variational inference under the same prior
  (the "reference VI") to within ±0.005, at 1/25 to 1/50 of the compute.
- Integrating the latent path out with dynestyx's Kalman filter is what makes
  the panel fit usable as a prior (section 2).

**What it does not do.** Of the four pre-registered criteria, one passes
(section 7). The final system ties v1 rather than beating it. It is worse
than v1 on severe-stockout days. Its day-0 forecast (no history) is too wide
and worse than v1's. The stockout-day gap has one cause, diagnosed in
section 4: each series' availability curve kept the example's fixed prior,
so the curve the panel learned never reaches a new series. The day-0 width
comes from the hierarchical predictive's broad, independent spreads
(section 5). The mixture-prior ablation, built from the panel's per-series
posteriors, ties the final system overall. It is better on stockout days and
at day 0, and meets the coverage criterion everywhere. Section 8 gives the
fixes and how to validate them without tuning on these series.

## 2. Why a Kalman filter: the panel fit with the path integrated out

The panel model (the `numpyro_forecast` fresh-retail stockout model with a
population on `init_level` and `sigma`, shared dynamics, per-series
availability curves) was fitted twice on the 308 panel series with the same
mean-field SVI and optimizer. In the first fit dynestyx's Kalman filter
integrates the level/slope path out. In the second the path is sampled day
by day with `numpyro_forecast.innovations` and `markov_series`, as in the
example (`figures/path_comparison.png`):

| | path filtered (dynestyx, `cd_dynamax`) | path sampled |
| --- | --- | --- |
| SVI steps / time | 10 000 / 555 s (55 ms per step) | 25 000 / 174 s (6.9 ms per step) |
| latent dimensions the guide approximates | 5 679 | 52 495 |
| final negative ELBO (both bound −log p(sales)) | **10 143** | 10 949 |
| level drift scale, posterior / generator mean | 1.9 | **0.035** |
| slope innovation scale, posterior / generator mean | 0.62 | **0.037** |
| per-series initial level: rank correlation with truth / 90% coverage | **0.82 / 0.80** | 0.60 / 0.29 |
| spread of the terminal level across series | 0.28 | 0.13 |
| panel test window: scaled CRPS / 90% coverage | **0.218 / 0.86** | 0.246 / 0.82 |

The ELBO is 806 nats tighter, in 2.5 times fewer steps (the filtered loss is
still falling at 10 000 steps).

A mean-field guide over 46 816 day-by-day innovations cannot represent their
strong negative correlations; only their running sums are identified. It
pays the KL cost of every innovation and prefers to switch the random walk
off, so the drift comes out at 1/30 of the generator's. The filter computes
the path's exact marginal likelihood instead, which leaves the guide only the
static parameters. It costs 8 times more per step on a 2-core CPU, about
3 times more per fit. Downstream this decides whether the prior is worth
amortizing. v2's paired ablation (`docs/history/RESULTS_V2.md` §3.3) showed
that an amortizer trained on the sampled-path prior believes levels do not
move. Its coverage of the demand level at the forecast origin then fell to
53% at k = 28 (Kalman prior: 70%), and its forecasts got worse the longer
the context.

The filter is dynestyx's; nothing is hand-written. The same
`local_linear_dynamics` + `kalman_filter` pair filters a cold series' context
in the reference VI, started mid-panel with `propagated_covariance`. The
tests pin both dynestyx backends, the mid-panel start and the simulator
behind the amortizer to a dense Gaussian of the whole path.

## 3. Cold start at k = 14 (the headline)

Scaled CRPS (CRPS divided by the series' training mean; lower is better),
the counterfactual-demand CRPS against the hidden true demand, 90% coverage
of sales, and wall clock for all series of the split:

| method | known: sales | known: demand | known: cov. | known: s | new: sales | new: demand | new: cov. | new: s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **final** (2-replicate ensemble) | 0.221 | 0.175 | 0.885 | 1.9 | 0.230 | 0.185 | 0.861 | 1.1 |
| replicate 0 / 1 alone | 0.221 / 0.221 | 0.175 / 0.176 | 0.88 / 0.88 | 1.6 / 1.4 | 0.230 / 0.231 | 0.187 / 0.185 | 0.87 / 0.86 | 0.8 / 0.7 |
| mixture-prior amortizer (ablation) | 0.220 | 0.175 | 0.893 | 1.4 | 0.230 | 0.188 | 0.886 | 0.7 |
| reference VI (same prior, exact filter) | 0.219 | 0.173 | 0.894 | 47 | 0.230 | 0.190 | 0.875 | 27 |
| v1 (frozen) | 0.220 | 0.182 | 0.898 | | 0.229 | 0.191 | 0.887 | |
| v2 (frozen) | 0.229 | 0.186 | 0.872 | | 0.244 | 0.210 | 0.850 | |
| seasonal naive, availability-adjusted | 0.321 | | 0.713 | | 0.350 | | 0.662 | |
| seasonal naive | 0.400 | | 0.697 | | 0.443 | | 0.672 | |

Paired bootstraps over series of final − other (negative = final better):

| other | known: sales | new: sales | known: demand | new: demand |
| --- | --- | --- | --- | --- |
| v1 | +0.000 [−0.003, 0.004] | +0.000 [−0.004, 0.004] | **−0.007 [−0.012, −0.002]** | **−0.006 [−0.012, −0.000]** |
| v2 | **−0.008 [−0.011, −0.005]** | **−0.014 [−0.018, −0.010]** | **−0.011 [−0.016, −0.006]** | **−0.025 [−0.034, −0.017]** |
| reference VI | +0.002 [−0.001, 0.005] | +0.000 [−0.003, 0.003] | +0.002 [−0.001, 0.006] | −0.005 [−0.011, 0.000] |
| mixture-prior amortizer | +0.001 [−0.002, 0.003] | +0.000 [−0.003, 0.004] | −0.000 [−0.004, 0.004] | −0.003 [−0.008, 0.002] |
| availability-adjusted naive | **−0.100 [−0.117, −0.083]** | **−0.120 [−0.150, −0.095]** | | |

**Every context length** (`figures/scores_by_context.png`):

| | k = 7 | k = 14 | k = 28 | day 0 |
| --- | --- | --- | --- | --- |
| known: final / reference VI / v1 / v2 | 0.228 / 0.229 / - / 0.236 | 0.221 / 0.219 / 0.220 / 0.229 | 0.221 / **0.216** / 0.221 / 0.230 | 0.617 / - / **0.592** / 0.610 |
| new: final / reference VI / v1 / v2 | 0.241 / 0.240 / - / 0.256 | 0.230 / 0.230 / 0.229 / 0.244 | 0.223 / 0.220 / 0.230 / 0.238 | 0.551 / - / **0.522** / 0.564 |
| final's 90% coverage, known / new | 0.90 / 0.88 | 0.89 / 0.86 | 0.88 / 0.86 | 0.97 / 0.98 |

- Seven days of sales take the forecast from the day-0 level (0.55-0.62) to
  within 0.02 of where 28 days get it. Most of the cold-start problem is
  solved in the first week.
- The amortization gap is negligible at k ≤ 14. At k = 28 the reference VI
  pulls ahead by 0.005 on known stores (95% interval [0.002, 0.008]); on new
  stores the difference is +0.004 [−0.001, 0.009]. The amortizer costs
  1-2 s for all series at every k. The reference VI takes 27-87 s, and that
  is already the most favourable setting for VI: one vectorized SVI run over
  all series.
- The two replicates differ by at most 0.001 and the pooled ensemble is
  within 0.001 of either. Ensembling is cheap insurance against a bad
  training run, not a measurable gain here.
- Known-store and new-store series get the same prior (no store context).
  Every method, v1 and the reference VI included, shows the same gap between
  the splits (0.221 vs 0.230 for the final system), so the gap reflects the
  series rather than missing store information.

## 4. Stockout days, and what is still wrong with them

By the test day's realized availability at k = 14
(`figures/scores_by_availability.png`); scaled CRPS, median bias and 90%
coverage:

| known stores | in stock (79% of days) | partial (16%) | severe stockout (5%) |
| --- | --- | --- | --- |
| final | **0.224** / −0.01 / 0.91 | 0.239 / +0.05 / 0.90 | 0.119 / +0.09 / **0.51** |
| v1 | 0.227 / −0.01 / 0.90 | **0.232** / +0.01 / 0.91 | **0.083** / +0.01 / 0.87 |
| v2 | 0.227 / −0.03 / 0.91 | 0.253 / +0.09 / 0.90 | 0.188 / +0.21 / 0.26 |
| mixture-prior amortizer | 0.225 / −0.01 / 0.90 | 0.236 / +0.03 / 0.90 | 0.093 / +0.03 / 0.82 |
| reference VI | 0.222 / −0.02 / 0.91 | 0.235 / +0.03 / 0.90 | 0.114 / +0.07 / 0.60 |

| new stores | in stock (76%) | partial (17%) | severe stockout (7%) |
| --- | --- | --- | --- |
| final | **0.232** / −0.04 / 0.89 | 0.247 / +0.07 / 0.89 | 0.165 / +0.06 / **0.45** |
| v1 | 0.237 / −0.03 / 0.89 | **0.235** / +0.03 / 0.89 | **0.138** / −0.04 / 0.84 |
| v2 | 0.239 / −0.06 / 0.89 | 0.266 / +0.10 / 0.89 | 0.241 / +0.22 / 0.32 |
| mixture-prior amortizer | 0.235 / −0.03 / 0.89 | 0.243 / +0.03 / 0.90 | 0.145 / −0.03 / 0.83 |

v2's failure is fixed. On severe-stockout days the final system's error is
37% (known) and 32% (new) below v2's. The paired intervals are
[−0.087, −0.052] and [−0.105, −0.048]. On in-stock days it is not worse than
v2 (known [−0.006, 0.000]) or significantly better (new [−0.010, −0.003]).
That is criterion 2, which passes.

But v1 and the mixture-prior ablation are better still on stockout days. The
final system is +0.036 [0.026, 0.045] behind v1 on known stores and +0.027
[0.012, 0.041] on new ones; against the ablation it is +0.026 and +0.020,
both significant. It over-forecasts sales on sold-out days (median bias
+0.06 to +0.09), and its 90% interval covers only half of them. The evidence
points to the availability-curve prior:

- The plan gave each series its own curve with the example's prior
  (`logit floor ~ N(−2.3, 0.8)`, a floor of 0.09 at the median) and no
  population. The panel fit moved these curves: its per-series posterior
  floors have median 0.043, half the prior's.
- A site with a fixed prior has no learned population. So the hierarchical
  predictive hands every new series the original prior, not what the panel
  learned: at zero availability it expects twice the sales the panel's
  typical curve gives. Only a context with its own sold-out days can
  correct that. The reference VI, under the same prior,
  makes the same error (coverage 0.60).
- The mixture prior is fitted to the panel's posterior draws, so it carries
  the learned floors. v1 did the same.

v2's lesson was "do not pool the availability curve into one panel-wide
value". The final plan over-corrected to "do not learn its population at
all". The right middle is a population on the curve, like `sigma` and
`init_level` (section 8).

## 5. Day 0: no sales history

With no history the forecast is the prior's predictive, run from panel day 0
to the horizon:

| | known: CRPS / coverage / width | new: CRPS / coverage / width |
| --- | --- | --- |
| final (hierarchical predictive) | 0.617 / 0.97 / 21.1 | 0.551 / 0.98 / 21.0 |
| mixture prior | 0.594 / 0.94 / 18.5 | 0.529 / 0.95 / 18.2 |
| v1 | **0.592** / 0.89 / 16.2 | **0.522** / 0.92 / 15.8 |
| v2 | 0.610 / 1.00 / 30.3 | 0.564 / 1.00 / 29.7 |
| store siblings (resample the store's panel series by weekday) | 0.706 / 0.71 / 13.1 | 0.537 / 0.95 / 16.9 |

The hierarchical predictive is too wide. Its intervals cover 97-98%, and it
is 0.025-0.029 behind v1 (significant on both splits). The prior check
(`prior_check.json`) locates the extra width in its marginals:

- the initial level, 5-95% range 0.48-1.58 against the mixture's 0.60-1.42
  (it adds the launch step's full between- and within-store spread);
- the log noise scale, interquartile range −1.50 to −0.69 against −1.39 to
  −1.10 (the learned population spread of `sigma` is 0.61 on the log
  scale).

The predictive draws these independently, at their population spreads. The
mixture is fitted to per-series posterior draws, which are shrunk and
correlated, so it is narrower. On these series the narrower one is better
calibrated. Whether the population spreads are over-estimated by the
mean-field fit, or the shrunk mixture just happens to suit this panel, these
results cannot tell apart. On new stores the final day-0 forecast does not beat the model-free store
siblings (+0.013 [−0.014, 0.043]); on known stores it does (−0.089
[−0.148, −0.034]).

## 6. Calibration and recovery

- **Held-out simulations** (`sbc.json`, `figures/sbc_*_k14.png`): every
  amortizer, at every k, has a largest per-parameter calibration error of
  0.017-0.031. Posterior contraction on the identified log demand at the
  origin is 0.98-0.99.
- **Real cold series against the generator's truth** (k = 14,
  `amortizer_recovery.parquet`):
  - The inferred expected demand on the last context day ranks the series
    almost perfectly (rank correlation 0.978 known, 0.976 new). Its 90%
    intervals cover 0.86 / 0.90, the same as the reference VI (0.83 / 0.85).
    It sits slightly low (median z −0.5) for every method, VI included, so
    this is the prior and model, not amortization.
  - Promotion effects are recovered moderately (rank correlation 0.64-0.65
    for holidays, 0.35-0.63 for discount and activity), with z-scores near
    calibrated (sd 0.9-1.2).
  - The slope damping `phi_trend` is not recovered (rank correlation ~0.1).
    The panel shares it across series, so no prior here has a population for
    it to learn from.
- **Sales coverage** stays in the 0.85-0.95 band at every k ≥ 7 on both
  splits (0.86-0.90). It is too wide only at day 0 (section 5).

## 7. Pre-registered criteria

| criterion (`PLAN_FINAL.md`) | known stores | new stores | verdict |
| --- | --- | --- | --- |
| 1. k = 14 scaled CRPS below v1 | 0.2208 vs 0.2204 | 0.2299 vs 0.2295 | **fail** (a tie: +0.000 [−0.004, 0.004]) |
| 2. stockout days better than v2, in-stock not worse | −0.069 [−0.087, −0.052]; in stock [−0.006, 0.000] | −0.076 [−0.105, −0.048]; in stock [−0.010, −0.003] | **pass** |
| 3. 90% coverage in 0.85-0.95 at every k | 0.88-0.90 at k ≥ 7; 0.97 at day 0 | 0.86-0.88; 0.98 at day 0 | **fail** (day 0 only) |
| 4. better than the reference VI and baselines at every k | ties VI at k ≤ 14, +0.005 at k = 28 | ties VI; day 0 behind store siblings (+0.013, n.s.) | **fail** (narrowly) |

Every baseline other than the reference VI (seasonal naive, availability-
adjusted naive, store siblings on known stores) is beaten by a wide margin
at every k.

## 8. What to do next

1. **Learn a population for the availability curve.** Move `b_avail` and
   `floor` from `SERIES_SITES` to `POPULATION_SITES`: a learned location and
   spread with per-series values, exactly like `sigma`. Each series keeps
   its own curve, which v2 lacked, and the predictive passes the panel's
   learned floors to new series, which the final system lacked. This is a
   one-line change in `model/panel_model.py`; `HierarchicalPrior` picks it
   up through `POPULATION_SITES`. It should close the stockout-day gap.
   For day 0, compare the predictive's population spreads (`tau_sigma`, the
   launch step folded into the level) with a correlated alternative (for
   example, the mixture at day 0 and the amortizer once sales arrive).
   The applications notebook (`notebooks/kalman_filter_applications.ipynb`)
   adds a second reason: the example's curvature prior is centred on a
   strongly concave curve, which suits availability measured in hours, not
   the sales-weighted availability used here. A prior centred near linear
   (`SALES_WEIGHTED_AVAILABILITY`) tightens the panel's bound by about 220
   nats and moves the fitted curve most of the way to the truth. The
   population's location should start from that centre.
2. **Validate on fresh data, not on these series.** These 292 cold series
   have now been used to choose between designs. Whether the change in 1
   helps should be scored on a new synthetic seed (`Config.synthetic.seed`)
   or on FreshRetailNet-50K, with the same criteria fixed in advance.
3. Until then, the mixture-prior amortizer is the better choice on this
   evidence: it ties the final system overall, is better on stockout days
   and at day 0, and passes the coverage criterion everywhere. It was a
   pre-registered arm, but choosing it now is still a choice made after
   seeing these results.

## 9. Reproduce

```bash
uv sync
make all          # outputs/final: ~50 min on 2 CPU cores
make check        # ruff + ty + fast tests
uv run pytest -m slow   # the whole pipeline on the smoke preset
```

Seeds are fixed in `config.py`. The frozen v1/v2 references are in
`outputs/references/`; the evaluation checks that they score the same series
before using them.
