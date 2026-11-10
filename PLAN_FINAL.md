# Plan: the final, consolidated cold-start system

Written before the final run. Every design choice below is fixed here, from
what v1 and v2 showed on training data, simulations and the earlier
evaluations; nothing is tuned on the cold-test series of the final run.

## What the evidence says (from `docs/history/`)

| finding | source | consequence |
| --- | --- | --- |
| Mean-field SVI over day-by-day innovations switches the random walk off; integrating the path out with a Kalman filter keeps it, recovers levels, and keeps the amortizer calibrated as the context grows | v2, same data, same series | Kalman filter (dynestyx), no sampled path |
| v1 beats v2 on the same cold series; the gap is entirely on stockout days; v2's panel-wide availability curve came out flat | v1-vs-v2 head-to-head | per-series availability curve with the example's prior |
| Store context adds nothing measurable at 2.4 series per store; separately trained networks differ by as much | v2 paired test | no store context; average replicates |
| Per-series mean-field VI with sampled burn-in innovations is itself handicapped by the same collapse | v2 recovery | the reference VI filters its context exactly too |
| v1's 28-day burn-in started the prior's state at the wrong day | v2 review 2.1 | simulate the state up to the forecast origin |
| A level-proportional noise term is collinear with the per-series noise scale on the scaled axis | v2 review 1.3 | one noise term (`sigma`) |

## The final system

1. **Data**: the v2 synthetic panel and splits, unchanged (600 series, 145
   stores; 308 panel-training series; 210 known-store and 82 new-store cold
   series), so the frozen v1/v2 references score the same series.
2. **Panel model** (`model/panel_model.py`): damped local-linear trend,
   zero-sum weekly profile, store-pooled regression, floored saturating
   availability factor, Gaussian noise `f_t sigma + 0.02`.
   - populations (learned centring): `init_level`, `sigma`;
     `seasonal ~ ZeroSumNormal(seasonal_scale)`; `b ~ N(b_loc_store,
     b_scale_store)`, `b_loc_store ~ N(b_mu, b_tau)`;
   - shared by the panel: `drift_scale`, `phi_trend`, `tau_trend`;
   - per series with the example's prior: `b_avail` (`log ~ N(1, 0.5)`),
     `floor` (`logit ~ N(-2.3, 0.8)`) — the availability effect is
     confounded with endogenous stockouts in daily sales, so the prior, not
     a pooled estimate, carries it;
   - the level/slope path is integrated out by dynestyx's Kalman filter
     (`cd_dynamax` backend); mean-field SVI (`AutoNormal`, one-cycle Adam +
     reduce-on-plateau), 10 000 steps.
   - Comparison fit (diagnostic only): the same model with the path sampled
     (`innovations` / `markov_series`), 25 000 steps.
3. **New-series prior** (`model/hier_prior.py`): the hierarchical model's
   posterior predictive for a new series in a new store; `log_scale` from a
   robust Normal (median, MAD) of the panel's log training means. Ablation:
   a 4-component Gaussian mixture on the Kalman fit's pooled per-series
   posterior draws (v1's prior construction).
4. **Amortizer** (`amortized/`): contexts of any length 1-28 days,
   left-padded with an observed-mask channel, unidirectional GRU summary,
   coupling flow (depth 5); 49 152 windows simulated with the state run up
   to the forecast origin (burn-in 48), 25 epochs. **The final system is an
   ensemble of two independently trained replicates** (different simulation
   keys and initialisations, posterior draws pooled).
5. **Reference VI** (`model/reference_vi.py`): per-series mean-field SVI
   under the same prior, the context filtered exactly by dynestyx and the
   burn-in propagated analytically, 4 000 steps.
6. **Day 0**: the prior predictive run up to the forecast origin.

## Evaluation (pre-registered)

Same cold series, k in {7, 14, 28} and day 0: the final ensemble, its two
replicates, the mixture-prior ablation, the reference VI, the seasonal-naive
baselines (store siblings at day 0), and the frozen v1 and v2 forecasts.
Scaled CRPS (sales), counterfactual-demand CRPS, 90% coverage and width;
strata (stockout in context, volume); breakdown by test-day availability;
paired bootstraps against the final ensemble; recovery of the cold series'
generator truth; SBC per k.

**Success criteria**: (1) at k = 14 the final system's mean scaled CRPS is
below v1's on both splits; (2) on stockout days it is better than v2 and on
in-stock days not worse; (3) 90% coverage within 0.85-0.95 at every k;
(4) better than the reference VI and the baselines at every k. Whatever the
outcome, the results report it.

## Code consolidation

One library and one pipeline (`scripts/01-08`). Removed: v1's fixed-length
dataset, base prior, endogenous-availability simulation and the example
panel model (v1 and v2 results are frozen as reference forecasts and their
documents moved to `docs/history/`; the earlier code is in the previous
release). Kept as options because they are tested and documented:
the sampled-path likelihood and the `cuthbert` filter backend.
