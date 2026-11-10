# amortized-stockout

**Cold-start retail demand forecasting under stockouts**, built from three
libraries that each do one job:

- [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast): the
  hierarchical panel model of the fresh-retail stockout example (damped
  local-linear trend, zero-sum weekly profile, store-pooled promotion
  effects, floored saturating availability factor), fitted with SVI;
- `dynestyx`'s Kalman filter (the integration pattern of
  [numpyro_forecast#148](https://github.com/juanitorduz/numpyro_forecast/pull/148)):
  integrates the panel's latent level/slope path out exactly, so the
  variational guide only approximates static parameters;
- [BayesFlow](https://bayesflow.org) (JAX backend): an amortized posterior
  for any **new** store-product series from any number of days of history
  (1 to 28, or none), trained on simulations from the panel's posterior
  predictive.

A new series gets, in milliseconds and without refitting anything, a
posterior over its interpretable parameters (demand level, availability
curve, noise, weekly profile, promotion effects), a sales forecast given the
planned availability, and a **counterfactual full-availability demand
forecast**.

Results: [`RESULTS.md`](RESULTS.md), scored against the criteria fixed in
advance in [`PLAN_FINAL.md`](PLAN_FINAL.md). In short: from 7 days of sales
the system is calibrated (86-90% coverage of 90% intervals) and 35-50%
better than seasonal naive. It beats the previous iteration (v2) everywhere,
ties the first one (v1) and exact per-series VI at a fraction of the cost,
and still trails v1 on sold-out days and at day 0, for diagnosed reasons
with a concrete next step (`RESULTS.md` sections 4, 5 and 8). The two earlier iterations
(plans, reviews, results and code) are in [`docs/history/`](docs/history/);
their forecasts are frozen in `outputs/references/` and scored on the same
cold series. Everything runs on a schema-faithful **synthetic** stand-in of
FreshRetailNet-50K with a hidden true demand (the build environment could not
reach huggingface.co); the real data is one preset field away
(`source="huggingface"`).

## Pipeline

```
scripts/01_make_data.py        long frame -> panel -> train / cold_known / cold_new series
scripts/02_fit_panel.py        panel model, SVI; path filtered by dynestyx (the system) vs sampled (diagnostic)
scripts/03_build_priors.py     hyperposterior -> hierarchical predictive prior; mixture prior (ablation); prior check
scripts/04_train_amortizer.py  variable-length simulations -> one BayesFlow estimator (--prior, --replicate)
scripts/05_sbc.py              simulation-based checks per context length (ensemble, replicates, ablation)
scripts/06_evaluate.py         every method x {known, new store} x k in {7, 14, 28} and day 0 -> daily scores
scripts/07_figures.py          figures (outputs/<preset>/figures)
scripts/08_summary.py          every saved result as markdown (outputs/<preset>/summary.md)
scripts/09_fit_applications.py the panel model fitted four ways for the applications notebook (needs step 1)
```

```bash
uv sync                     # Python 3.12, all dependencies (JAX on CPU)
make all PRESET=smoke       # the whole pipeline in a few minutes
make all                    # the reported results (~1 h on 2 CPU cores)
make check                  # ruff + ty + pytest (fast tests)
uv run pytest -m slow       # plus the end-to-end smoke pipeline
make notebook               # rebuild and execute the walkthrough notebook
make data applications      # the four panel fits of the applications notebook (~30 min)
make applications-notebook  # rebuild and execute the applications notebook
```

## Walkthrough notebook

[`notebooks/cold_start_walkthrough.ipynb`](notebooks/cold_start_walkthrough.ipynb)
explains the approach and the results step by step: the data, the model, why
the path is filtered, the new-series prior, the amortizer and its checks,
and the cold-start results with the stockout and day-0 diagnoses. It is a
presentation layer only: every cell calls `amortized_stockout.report` on the
saved outputs of a finished run (`make all`), so nothing is fitted in the
notebook and the pipeline's figures and summary come from the same
functions. Edit the jupytext source `notebooks/cold_start_walkthrough.py`
(percent format) and run `make notebook` to regenerate and execute the
`.ipynb`.

## Kalman-filter applications notebook

[`notebooks/kalman_filter_applications.ipynb`](notebooks/kalman_filter_applications.ipynb)
is about the panel model alone, without the amortizer: what changes when the
level/slope random walk is filtered by dynestyx instead of sampled through
its daily innovations, and what the filtered model is for in production. It
compares the two fits of the same model on the same series (evidence bound,
recovered dynamics, past demand), checks the availability-curve prior,
shows the "fit slow, filter fast" loop (static parameters refitted
occasionally, the state updated each day in milliseconds and identical to
re-filtering the history), and scores four
applications against the synthetic generator's hidden demand: newsvendor
ordering, lost-sales accounting, the value of being in stock, and
phantom-inventory alerts. The logic lives in `amortized_stockout.applications`;
the notebook only reads a fitted study (`make data applications`) and calls
`applications.report`.

The prior check matters beyond the notebook. The `numpyro_forecast`
example's curvature prior (`log b_avail ~ N(1, 0.5)`) is too concave for
sales-weighted availability: a prior centred near linear
(`model.panel_model.SALES_WEIGHTED_AVAILABILITY`) gives a bound about 220
nats tighter, a fitted curve closer to the truth, and lost-sales estimates
that recover 75% of the true loss instead of 66%. The applications fits use
it; the cold-start pipeline above still uses the example's prior.

## The system in one paragraph

The panel model is fitted once (mean-field SVI with the one-cycle Adam +
reduce-on-plateau optimizer of
[*Forecasting Hierarchical Models, Part III*](https://juanitorduz.github.io/numpyro_hierarchical_forecasting_3/)),
with the level/slope path filtered by dynestyx. Its posterior predictive for
a new series in a new store is the prior of a single-series simulator that
shares the panel's observation model; the state is run from the panel's day
0 to the forecast origin, so a simulated window looks like the tail of a
real running series. A BayesFlow estimator (GRU summary over a left-padded,
masked context; coupling flow) learns the posterior of the parameters and the
terminal state from any context length; two independently trained replicates
are pooled. Forecasts simulate forward from posterior draws, with the
realized (or planned) availability for sales and availability pinned to one
for the counterfactual demand. Day 0 (no history) is the prior's predictive.

## Package layout (`src/amortized_stockout`)

| module | role |
| --- | --- |
| `data/` | schema; polars features (sales-weighted availability, cleaned discount); dense `(time, series)` panel and splits; synthetic generator with endogenous stockouts and hidden true demand; loaders |
| `model/observation.py` | the availability factor and noise shared by the panel model and the simulator |
| `model/kalman.py` | the damped local-linear trend as a `dynestyx.DynamicalModel` with a day-varying observation; the `dynestyx.Filter` handler; terminal state; forward rollout |
| `model/panel_model.py`, `model/panel_fit.py` | the `numpyro_forecast` panel model (path filtered or sampled); SVI, posterior draws, forecasts |
| `model/series.py` | the single-series simulator and the unconstrained parameter vector |
| `model/hier_prior.py`, `model/priors.py` | the hierarchical predictive prior (the system); the mixture prior (ablation); pooling |
| `model/reference_vi.py` | the non-amortized reference: per-series VI under the same prior, the context filtered exactly |
| `amortized/` | covariate windows; variable-length simulated sets and the matching featurization of real contexts; the BayesFlow estimator and replicate ensembles; posterior draws to forecasts |
| `evaluation/` | CRPS and coverage; baselines; daily scores and every aggregate (strata, bootstraps, by availability); the cold-start methods; recovery against the synthetic truth; simulation-based checks |
| `report/` | a finished run's outputs (`Results`), its tables and its figures, shared by scripts 07-08 and the notebook |
| `applications/` | the panel model fitted four ways (`study`); dynestyx's filter and smoother re-run per posterior draw, daily updates and one-step predictions (`filtering`); ordering, lost sales, availability value and alerts (`decisions`); the applications notebook's computations, tables and figures (`analysis`, `report`) |
| `config.py` | the frozen `Config` (`final`, `smoke`) and output paths |

Every array-taking function carries `jaxtyping` shape annotations checked at
runtime by `beartype` (`amortized_stockout.typing.typechecked`); docstrings
are numpy-style; `ruff`, `ty` and `pytest` run clean.

## Integrating numpyro_forecast and dynestyx

The panel model is a `numpyro_forecast` custom model (`model(covariates,
data=None)`) whose static part (hierarchies, weekly profile, store-pooled
coefficients, availability factor) is ordinary NumPyro and whose level/slope
path is a dynestyx `DynamicalModel` conditioned by exact Kalman filtering:

```python
with kalman_filter(backend), dsx.plate("series", n_series):  # the Filter outside the plate
    dynamics = local_linear_dynamics(
        init_level, drift_scale, phi, tau_trend, factor, offset, noise_sd, backend=backend
    )
    result = dsx.sample("f", dynamics, obs_times=days, obs_values=sales)
numpyro.deterministic("state_last_mean", ...)  # the filtered terminal state, for forecasting
```

The handler sits inside the model, so SVI, `Predictive` and the
`numpyro_forecast` drivers need no special treatment, and the same function
filters a cold series' context in the reference VI, started mid-panel with
`propagated_covariance`. Worth knowing (all pinned by `tests/test_kalman.py`
against a dense Gaussian of the whole path):

- build the `DynamicalModel` inside `dsx.plate` (dynestyx reads per-series
  event shapes from it); `dsx.plate` takes no `dim`;
- the observation matrix, bias and noise change every day (they carry the
  availability factor): dynestyx's documented route is callables of `t` with
  the `cuthbert` backend (`TimeIndexed`); dynamax's leading-time-axis arrays
  also pass through the `cd_dynamax` backend, ~15x faster on a 2-core CPU;
  both are selectable (`Config.kalman_backend`);
- dynestyx's `Simulator` rollout needs callable time-varying parameters, so
  forecasts roll out from the filtered terminal state with a short forward
  simulation (`simulate_forward`), checked against the simulator's recursion.

## What "cold start" means here

A series the panel fit never saw, observed for the last `k` training days of
a running series (`k` in {7, 14, 28}; `k = 0` is a series with no history),
forecast over the 14 test days given the realized future covariates,
availability included (sales scores are conditional on realized
availability; the counterfactual demand forecast pins it to one). Two
splits: a **new product in a known store** (the store has other series in the
panel) and a **new store** (every series of 15 stores held out).
