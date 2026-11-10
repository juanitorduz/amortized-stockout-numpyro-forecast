# Plan v2: a cold-start system, not a comparison

> **Status.** Executed; results in [`RESULTS_V2.md`](RESULTS_V2.md). The
> adversarial review ([`REVIEW_PLAN_V2.md`](REVIEW_PLAN_V2.md)) changed
> section 1 substantially: hierarchies only on the sites the data identify,
> learned centredness, no guide comparison, burn-in `t_train - k`, a
> single-Normal predictive, a unidirectional masked summary network, a
> sibling-guaranteed known-store split and a paired store-context test
> (table in `RESULTS_V2.md`, section 2). One change the review did not ask
> for became the most important one: the latent level/slope path is
> integrated out by dynestyx's Kalman filter (`model/kalman.py`) because
> mean-field SVI over the innovations switches the random walk off whatever
> the parametrization (`RESULTS_V2.md`, section 3). The text below is the plan
> as written before execution.

v1 (`PLAN.md`, `RESULTS.md`) showed the mechanism works. v2 turns it into the
system a retailer would run, and fixes the two things v1 left weak: the panel
fit was a mean-field approximation that shrank seasonality and promotion
effects, and the prior for a new series was a mixture fitted to that fit's
beliefs, with no use of the one thing we always know about a new series —
which store it is in.

## 0. What the system does

```
weekly                              daily, per new series, milliseconds
───────────────────────────────     ───────────────────────────────────────────────
panel of all live series            new (store, product) with k ≥ 0 days of sales
  │ hierarchical panel fit (SVI)      │ + its store id + planned covariates
  ▼                                   ▼
hyperposterior: population and      amortizer(window, store context)
store-level parameters                │
  │ hierarchical predictive            ▼
  ▼                                 posterior over the series' parameters and
simulator → train amortizer         latent state  →  sales forecast given
(minutes, CPU)                      availability, demand forecast (availability 1)
```

Success criteria (all on the synthetic data, where the truth is known):

- **Fit:** the panel posterior recovers the generator's per-series
  seasonality amplitude, promotion effects and scale without systematic
  shrinkage (posterior means vs truth: slope ≈ 1, z-scores centred), and
  the global hyperposteriors match the generator's population values.
- **Cold start:** for a held-out series with k ∈ {0, 7, 14, 28} days, the
  amortized forecast is calibrated (coverage ≈ 0.9), beats the structure-free
  baselines at every k, improves monotonically with k, and the k = 0 forecast
  (hierarchical predictive with the store context) is a usable day-0
  forecast. Store context helps measurably on known stores and degrades
  gracefully on new stores.
- Everything stays variational (SVI), reproducible, tested, and runs on a
  2-core CPU in about an hour.

## 1. Panel model v2: fully hierarchical, non-centred

The example's model has hyperpriors only on the store-pooled coefficients;
every other per-series parameter (`floor`, `b_avail`, `sigma`,
`noise_loading`, `drift_scale`, `phi_trend`, `tau_trend`, `init_level`) sits
on a fixed prior, so the panel learns nothing about their *population* and
a new series inherits the fixed prior. v2 gives each of them a population
distribution on its unconstrained scale,

```
theta_s = mu_theta + tau_theta * z_s,   z_s ~ N(0, 1)       (non-centred)
mu_theta ~ N(prior location, 1),        tau_theta ~ HalfNormal(prior scale)
```

with the example's prior medians and spreads as the hyperprior centres, so
the model nests the example. The weekly profile becomes non-centred too
(`seasonal_s = seasonal_scale * ZeroSumNormal(1)`), and the store-pooled
coefficients get a global level (`b_loc_store ~ N(b_mu, b_tau)`), so a new
store has a predictive as well. Non-centring is what mean-field SVI needs to
stop collapsing the group scales (the funnel). Observation model unchanged.

Diagnostics that make "the fit works well" checkable: the synthetic generator
now writes its per-series truth (`series_truth.parquet`: scale, seasonal
profile, coefficients, dynamics parameters, stockout propensity), and
`panel_recovery.json` / `panel_recovery.png` compare posterior means with the
truth per parameter (regression slope, correlation, z-score spread) and the
hyperposteriors with the generator's population values. Guide comparison on
the same data, same optimizer (one-cycle, `init_to_median`): `AutoNormal`
vs `AutoLowRankMultivariateNormal(rank 16)`, ELBO and recovery; the better
one is the default.

## 2. Prior v2: the hierarchical predictive, with store context

`HierarchicalPrior` replaces the Gaussian mixture. It holds posterior draws of
the global hyperparameters (`mu_theta`, `tau_theta`, `seasonal_scale`,
`b_mu`, `b_tau`) and of the store-level coefficients
(`b_loc_store`, `b_scale_store`) for every training store. Sampling a new
series: pick a hyper draw, draw `z ~ N(0, 1)` and map through
`mu + tau z`; draw `seasonal`; draw `b` from the store's posterior when the
store is known, from the global level when it is new. This is exactly
`p(theta_new | data)` under the fitted hierarchy — no mixture fitting, no
pooling of per-series posteriors, no within/between confusion.

For the NumPyro reference fits the same prior is written as a density: a
uniform mixture over the saved hyper draws of diagonal Normals on the
unconstrained vector (`MixtureSameFamily`), with the store's own
coefficient draws when the store is known.

The launch step is handled as in v1 (folded into the level); the weekly
profile is rotated to weekday order.

## 3. Amortizer v2: any history length, store-aware

- **Variable context.** Windows of length k drawn uniformly from
  `[k_min, k_max] = [7, 28]`, left-padded to `k_max` with an explicit
  `observed` mask channel (left-padding keeps the forecast origin at a fixed
  position for the recurrent summary network). One amortizer serves every
  k; evaluation at k = 7, 14, 28. The simulator's burn-in stays at 28.
- **Store context as direct conditions.** The simulator draws each window's
  `b` from a training store's posterior and hands the network that store's
  posterior mean and sd of `b_loc_store` (2 × n_cov numbers) as
  `inference_conditions`. At inference the cold series' store values are
  passed; for a new store the global `b_mu` / `b_tau` posterior means are
  passed, and 20% of training windows are simulated that way so the network
  learns both regimes. Ablation: the same architecture without the store
  conditions.
- **Capacity and data.** 65 536 simulated windows, 30 epochs, coupling flow
  depth 6; the summary network sees `[log1p(sales), observed, availability,
  features..., sin/cos weekday]`.
- **k = 0.** No network: the hierarchical predictive itself, with the store
  context, simulated forward. Reported as the day-0 forecast.

## 4. Evaluation v2

Series splits: panel-training 300 series; cold-test series of two kinds —
**known store** (random 40% of series; their stores stay in the panel through
other series) and **new store** (every series of 15 held-out stores). Context
= the last k training days, horizon = the 14 test days, realized future
covariates (availability included; scores are conditional on it), as in v1.
Scores as in v1 (CRPS in units and scaled by the training mean floored at 1,
coverage, width; paired bootstrap; strata by severe stockout in context and
by k). Methods: amortized with store context, amortized without (ablation),
per-series mean-field SVI at k = 14 under the same hierarchical prior
(reference, approximate), the day-0 predictive, the two naive baselines, and
the warm panel model on its own series. Plus: parameter recovery of the
amortizer against the generator truth for the cold series (the real posterior
check that v1 could not do), and the SBC diagnostics per k.

## 5. Engineering

New or changed modules in `src/amortized_stockout/`:

- `data/synthetic.py`: emit `series_truth` (per-series parameters) next to
  the long frame; `data/panel.py`: `split_by_store`.
- `model/panel_model.py`: `make_panel_model(..., hierarchical=True)` (v2) with
  the example's model kept as `hierarchical=False`; `model/panel_fit.py`:
  guide choice, hyperposterior extraction.
- `model/hier_prior.py`: `HierarchicalPrior` (sampling + NumPyro density +
  store context), `model/priors.py` keeps `BasePrior`.
- `model/series_reference.py`: the hierarchical prior as a site.
- `amortized/dataset.py`: variable k, left-padding, mask channel, store
  conditions; `amortized/estimator.py`: direct conditions in the adapter.
- `evaluation/coldstart.py`: k loop, day-0 predictive, store-context plumbing,
  new-store split; `evaluation/recovery.py`: truth comparisons.
- Scripts `10`–`17` (v2 pipeline), presets `v2` / `v2-fast`, tests for every
  new piece (padding alignment, store-context plumbing, hierarchical
  predictive sampling vs density, recovery metrics, splits).

## 6. Risks and how they are handled

- Low-rank guide too slow on CPU → compared at 15k steps; `AutoNormal` with
  the non-centred model is the fallback.
- Hyperposteriors still shrunk by mean-field → the recovery diagnostic says
  so explicitly, and the non-centred parametrization is the standard fix; if
  seasonality still collapses the write-up reports it rather than hides it.
- Left-padding and the mask: the summary network gets padded positions as
  zeros plus a mask channel; a unit test checks the forecast origin alignment
  and that a k-day real window equals the k-day simulated featurization.
- Store context leakage: store-level posteriors come from the panel fit, which
  never sees the cold series; new-store series use only global values.
- Compute: panel fit ≈ 5 min, two guides ≈ 10 min, prior seconds, two
  amortizers ≈ 2 × 15 min, evaluation ≈ 15 min, figures ≈ 2 min.
