# Amortized cold-start forecasts of retail demand under stockouts

A study of one question on the [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) data: when a new store-product series appears with 0 to 28 days of sales, can a neural network trained on simulations of a Bayesian state space model give it a probabilistic 14-day forecast at once, without refitting the model, and is that forecast competitive?

The model is the panel model of the [fresh retail stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast): a random-walk level with a damped slope, a weekly profile, promotion effects and an availability factor that scales demand down on stockout days. The amortized posterior is a [BayesFlow](https://bayesflow.org) network. The comparison methods are an SVI refit, Nixtla models ([`statsforecast`](https://github.com/Nixtla/statsforecast), [`mlforecast`](https://github.com/Nixtla/mlforecast) with LightGBM) and [Chronos-2](https://github.com/amazon-science/chronos-forecasting).

The methodology and all results are in one notebook: [`notebooks/amortized_cold_start.ipynb`](notebooks/amortized_cold_start.ipynb).

## How it works

1. **Warm fit.** The panel model is fitted with SVI on the 800 warm series of the top 1,000 series by sales.
2. **Population prior.** The posterior draws of the warm series are pooled into a multivariate Normal over the parameters and the state of a series: the prior of a new series.
3. **Amortized posterior.** A BayesFlow network is trained on simulations of the same model under that prior. For a series with `k` days of sales it returns draws of the scale, the current level and slope and the static parameters.
4. **Forecast.** The model is run over the forecast days from each draw. Nothing is refitted.

The 200 cold series play the new listings. A method sees the last `k` days of a cold series, `k` in {0, 3, 7, 14, 28}, and forecasts the next 14 days. Every forecast is reduced to the same 19 quantile levels and scored with the CRPS approximated on those levels.

## Results

Final forecast origin (day 76, run once), 200 cold series, 14 forecast days. The score is the CRPS approximated on 19 quantile levels, in sale units; lower is better. The table is for planned availability, where a method knows the promotions and the calendar of the forecast days and receives the mean availability of the last week in place of the recorded one.

| Method | k = 3 | k = 7 | k = 14 | k = 28 | mean |
|---|---|---|---|---|---|
| amortized (BayesFlow network) | 1.491 | 1.383 | 1.372 | 1.386 | 1.408 |
| svi (refit, same prior) | 1.491 | 1.380 | 1.380 | 1.404 | 1.414 |
| Chronos-2 + covariates + cross-learning | 1.630 | 1.461 | 1.443 | 1.482 | 1.504 |
| svi (refit, priors of the example) | 1.831 | 1.471 | 1.405 | 1.407 | 1.529 |
| LightGBM | 1.727 | 1.540 | 1.527 | 1.547 | 1.585 |
| HistoricAverage (the local model with the lowest mean) | 1.608 | 1.523 | 1.577 | 1.718 | 1.606 |

- **The network can stand in for the refit.** Its score is 0.4% below that of the SVI refit under the same prior, with the 95% interval [-0.9, 0.2]: "not worse" by the rule fixed before the run. For 200 series it needs 0.55 s where the refit needs 35 s.
- **Most of the gain comes from the prior, not from the network.** The refit with the population prior is 18.6% better than the refit with the priors of the example at 3 days of context, and 6.2% better at 7 days. A refit gets that gain too.
- **Against LightGBM the evidence is mixed.** At the final origin the network is 11.2% better. At the development origin (day 62) LightGBM was 1.6% ahead and the verdict was undecided, and the final verdict does not survive when products are resampled instead of series.
- **Against Chronos-2 the network is better on the mean at both origins.** With covariates, cross-learning and 28 days of context Chronos-2 was ahead at the development origin.
- **The intervals are too wide when the context is short.** With 3 and 7 days the 90% intervals cover 94% to 96% of the sales; with 14 and 28 days, 85% to 92%.
- **The cost of training is paid back at volume.** Simulation and training take about 9 minutes on a laptop, which the network repays after about 3,200 series forecast in batches of 200.
- **Without any sales of a series the approach has nothing to offer.**

This is a proof of concept on one data set. The cold series are high-volume series seen through a short window, not product launches; their products also appear among the warm series; the network is trained for one forecast origin; the availability plan is a naive one. The notebook lists these limitations and reports every method, both information sets and both origins.

The results were produced by `make study` at commit `4278188`. The commits after it change tests, docstrings, the notebook and the documentation.

## Reproduce

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs `brew install libomp`.

```bash
make setup              # uv sync --extra all
make study ORIGIN=62    # the development origin: every design choice was made here
make study ORIGIN=76    # the final origin: run once, with the frozen configuration
make notebook           # execute the notebook from results/
```

`make study` runs the stages of `scripts/run.py` one after the other, each in its own process: `panel`, `warm`, `recovery`, `train`, `checks`, `amortized`, `refit`, `timing`, `nixtla`, `lightgbm`, `chronos`, `score`. The first run downloads the data (106 MB) and the Chronos-2 weights from Hugging Face, both at a pinned revision. Large artifacts go to `outputs/` (not committed); the tables the notebook loads go to `results/`.

Every stage records the last commit that changed the code and its configuration. `score` refuses to write the tables when the stages disagree, so commit before you run a study whose results you keep.

LightGBM and torch must not be loaded in one process on macOS: they ship two OpenMP runtimes and crash each other. This is why `lightgbm` and `chronos` are separate stages.

## Layout

| Path | Content |
|---|---|
| `src/data.py` | download, pandera schemas, polars features, the panel, the warm/cold split and the cold-start windows |
| `src/model.py` | the panel model, its Gaussian prior and the base prior |
| `src/inference.py` | the SVI fit, the population prior and draws of the pooled posteriors |
| `src/amortizer.py` | simulation, network inputs, the BayesFlow workflow, forecasts from posterior draws |
| `src/benchmarks.py` | statsforecast, mlforecast with LightGBM, Chronos-2 and the no-history reference, as quantile forecasts |
| `src/evaluation.py` | quantiles from draws, the score, coverage, PIT and the paired bootstrap |
| `scripts/run.py` | the stages of the study and their configuration |
| `tests/` | one test file per module |
| `results/` | the tables of both origins |

The package composes libraries and adds little of its own: `numpyro_forecast` and NumPyro for the model, the fit, the simulation and the forecasts, BayesFlow for the network, the Nixtla libraries and Chronos-2 for the benchmarks, `utilsforecast` for the pinball loss, SciPy for the bootstrap. `AGENTS.md` holds the conventions.

## Development

```bash
make prek     # ruff, ty and the file checks
make tests    # pytest in parallel
```

Every function is type-checked at call time with beartype through the jaxtyping import hook, so a wrong argument type or array shape raises where it happens.
