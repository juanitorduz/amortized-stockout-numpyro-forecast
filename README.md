# Amortized cold-start forecasts of retail demand under stockouts

A study of one question on the [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) data: when a new store-product series appears with 0 to 28 days of sales, can a neural network trained on simulations of a Bayesian state space model give it a probabilistic 14-day forecast at once, without refitting the model, and is that forecast competitive?

The model is the panel model of the [fresh retail stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast): a random-walk level with a damped slope, a weekly profile, promotion effects and an availability factor that scales demand down on stockout days. The amortized posterior is a [BayesFlow](https://bayesflow.org) network. The comparison methods are an SVI refit, Nixtla models ([`statsforecast`](https://github.com/Nixtla/statsforecast), [`mlforecast`](https://github.com/Nixtla/mlforecast) with LightGBM) and [Chronos-2](https://github.com/amazon-science/chronos-forecasting).

The methodology and all results are in one notebook: [`notebooks/amortized_cold_start.ipynb`](notebooks/amortized_cold_start.ipynb).

## How it works

1. **Warm fit.** The panel model is fitted with SVI on the 800 warm series of the top 1,000 series by sales.
2. **Population prior.** The posterior draws of the warm series are pooled into a multivariate Normal over the parameters and the state of a series: the prior of a new series.
3. **Amortized posterior.** A BayesFlow network is trained on simulations of the same model under that prior. For a series with `k` days of sales it returns draws of the scale, the current level and slope and the static parameters.
4. **Forecast.** The model is run over the forecast days from each draw. Nothing is refitted.

The 200 cold series play the new listings. A method sees the last `k` days of a cold series, `k` in {0, 3, 7, 14, 28}, and forecasts the next 14 days. Every forecast is reduced to the same 19 quantile levels and scored with the CRPS approximated on those levels. The four steps are repeated at each forecast origin: a network belongs to one origin.

## Results

Four forecast origins (days 34, 48, 62 and 76 of the 90 days of data), 200 cold series and 14 forecast days each. The score is the CRPS approximated on 19 quantile levels, in sale units; lower is better. The table is for planned availability, where a method knows the promotions and the calendar of the forecast days and receives the mean availability of the last week in place of the recorded one. Each number is the mean over the four context lengths (3, 7, 14 and 28 days).

| Method | origin 34 | origin 48 | origin 62 | origin 76 |
|---|---|---|---|---|
| amortized (BayesFlow network) | 1.520 | 1.395 | 1.354 | 1.408 |
| svi (refit, same prior) | 1.534 | 1.419 | 1.367 | 1.415 |
| svi (refit, priors of the example) | 1.590 | 1.579 | 1.498 | 1.527 |
| LightGBM | 1.843 | 1.402 | 1.325 | 1.564 |
| Chronos-2 + covariates + cross-learning, last inputs repeated | 1.484 | 1.631 | 1.439 | 1.504 |
| Chronos-2 + covariates + cross-learning, inputs ahead | 1.467 | 1.548 | 1.489 | 1.505 |
| HistoricAverage (a local model) | 1.926 | 1.765 | 1.559 | 1.606 |

What the origins are. Day 62 is the development origin, where the design was chosen. Day 76 was the final origin of a first run and was run a second time after a review that had seen its results. Days 34 and 48 were added after that review and run once; they are backtests on days that the later origins train on. At origin 34 the training window holds 4 days after a launch date on which the sales of the panel step up, and every context of 7 days or more contains that step. Each origin has its own 200 cold series.

The verdicts compare amortized with another method on the same cold series, with a 95% bootstrap interval of the difference and a 2% margin: better, not worse, worse or undecided.

| amortized against | origin 34 | origin 48 | origin 62 | origin 76 |
|---|---|---|---|---|
| svi (refit, same prior) | -0.9%, better | -1.7%, better | -0.9%, better | -0.4%, not worse |
| LightGBM | -17.5%, better | -0.5%, undecided | +2.3%, undecided | -9.9%, better |
| Chronos-2 + covariates + cross-learning, last inputs repeated | +2.4%, undecided | -14.5%, better | -5.9%, better | -6.4%, better |
| Chronos-2 + covariates + cross-learning, inputs ahead | +3.6%, worse | -9.9%, better | -9.0%, better | -6.4%, better |

- **The network can stand in for the refit.** At every origin its score is below that of the SVI refit under the same prior, by 0.4% to 1.7%, and the verdict is "better" or "not worse". For 200 series it needs about half a second where the refit needs 35 s.
- **Most of the gain comes from the prior, not from the network.** At 3 days of context the refit with the population prior is 17% to 20% better than the refit with the priors of the example. A refit gets that gain too. At origin 34, with contexts that contain the launch step, the population prior is worse than the priors of the example at 14 and 28 days.
- **Against LightGBM the evidence is mixed.** The difference moves by 20 points between the origins. At origin 62 LightGBM has the lowest score of all methods, under planned and under realized availability. When products are resampled instead of series, no origin gives "better". LightGBM runs on the defaults of the library.
- **Against Chronos-2 with covariates the result depends on the window.** The network is better at the three later origins and not at origin 34.
- **The predictive intervals are not calibrated.** With 3 days of context the 90% intervals cover 96% to 99% of the sales at the origins 48 and 62. On the days with availability below one half they cover 25% to 57% with 28 days of context. The coverage claim that was stated before the first run holds in 5 of 16 combinations of origin and context length.
- **The cost of training is paid at every origin.** Simulation and training take about 9 minutes per origin on a laptop, which the network repays after 190 to 272 series forecast one at a time, or about 3,100 to 3,400 in batches of 200, at that origin.
- **Without any sales of a series the approach has nothing to offer.**

This is a proof of concept on one data set. The cold series are high-volume series seen through a short window, not product launches; their products also appear among the warm series; the four origins are windows of the same 90 days; the benchmarks are not tuned; the availability plan is a naive one. The notebook lists these limitations, reports every method under both information sets at every origin, and lists every comparison in which the network is worse.

The tables were produced by `make study` at commit `35946d7`. `results/origin_<n>/runs.jsonl` logs every stage run, and `results/first_run/` keeps the tables of the first run of origins 62 and 76. The plan of the study and the plan of the response to its review are in `docs/`.

## Reproduce

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs `brew install libomp`.

```bash
make setup                      # uv sync --extra all
make study ORIGIN=62            # the development origin: about 100 minutes on an Apple M4 Pro
make study ORIGIN=34            # about 65 minutes each
make study ORIGIN=48
make study ORIGIN=76
make notebook                   # execute the notebook from results/
```

`make study` runs the stages of `scripts/run.py` one after the other, each in its own process: `panel`, `warm`, `recovery`, `train`, `checks`, `amortized`, `refit`, `timing`, `nixtla`, `lightgbm`, `chronos`, `score`. The first run downloads the data (106 MB) and the Chronos-2 weights from Hugging Face, both at a pinned revision. Large artifacts go to `outputs/` (not committed); the tables the notebook loads go to `results/`.

Every stage records the last commit that changed the code and its configuration. `score` refuses to write the tables when a record is missing or when the stages disagree, so commit before you run a study whose results you keep. Every stage run adds a line to `results/origin_<n>/runs.jsonl`. In this repository the four logs are filled, so `scripts/run.py` refuses to run a stage of origin 34, 48 or 76 again: add `FORCE=1`, and the log records the forced run. The development origin needs no force.

LightGBM and torch must not be loaded in one process on macOS: they ship two OpenMP runtimes and crash each other. This is why `lightgbm` and `chronos` are separate stages.

### The full panel on a GPU

`scripts/run.py` takes `--panel`. Its default, `top_1k`, is the study above. The full panel, `--panel full`, keeps every series that sold before the origin, up to 50,000, and 10,000 of them are cold. `make run` runs the stages of one origin of the full panel in one [Modal](https://modal.com) container with a GPU.

```bash
uv run modal setup                  # once: log in to Modal
make run ORIGIN=62 STAGES=panel     # the first run: build the image, run the preflight, count the series
make run PANEL=top_1k ORIGIN=62     # a rehearsal of all twelve stages at the 1K size
git restore results/origin_62 && git clean -fd results/origin_62
make run ORIGIN=62                  # every stage of origin 62 of the full panel
```

- **Setup.** Run `uv run modal setup` once. The Modal workspace needs an image builder version after 2024.10.
- **First run.** The first run on the full panel is `make run ORIGIN=62 STAGES=panel`. It builds the image, runs the preflight and counts the series.
- **Rehearsal.** A rehearsal of all twelve stages at the 1K size comes before the first 50K run: `make run PANEL=top_1k ORIGIN=62`. Then run `git restore results/origin_62 && git clean -fd results/origin_62`, because the download replaces the committed 1K tables.
- **Hardware.** `make run ORIGIN=<n>` runs one origin on one B200 GPU with 64 CPUs and 1 TiB of memory, for at most 24 hours. A preflight stops the run before the first stage unless JAX and torch both see the GPU.
- **Stages.** These stages run on the GPU: `warm`, `recovery`, `train`, `checks`, `amortized`, `refit` and `timing` with JAX, and `chronos` with torch. These stages run on the CPUs: `panel`, `nixtla`, `lightgbm` and `score`.
- **Resume.** `STAGES="refit score"` runs the named stages. It resumes a run that stopped without a code change, for example after a timeout or a lost container. After a code fix, `score` refuses the earlier stages, so every stage of the origin runs again, with `FORCE=1` at origins 34, 48 and 76. After a preemption Modal restarts the container, and the stages that finished are skipped.
- **Tables.** The tables land in `results/full/origin_<n>/`, with the run log `runs.jsonl`. The large artifacts of `outputs/` stay on the Modal Volume `amortized-stockout-study`.
- **Lost client.** The run goes on in Modal when the local client stops, but the tables are then not downloaded. Fetch them with `mkdir -p results/full && uv run modal volume get --force amortized-stockout-study results/full/origin_<n> results/full/`.
- **GPU memory.** GPU memory has not been tuned. A stage that runs out of memory is fixed, and the origin runs again as above.

## Layout

| Path | Content |
|---|---|
| `src/data.py` | download, pandera schemas, polars features, the panel, the warm/cold split and the cold-start windows |
| `src/model.py` | the panel model, its Gaussian prior and the base prior |
| `src/inference.py` | the SVI fit, the population prior and draws of the pooled posteriors |
| `src/amortizer.py` | simulation, network inputs, the BayesFlow workflow, forecasts from posterior draws |
| `src/benchmarks.py` | statsforecast, mlforecast with LightGBM, Chronos-2 and the no-history reference, as quantile forecasts |
| `src/evaluation.py` | quantiles from draws, the score, coverage, PIT and the paired bootstrap |
| `scripts/run.py` | the stages of the study, their configuration and the run log |
| `scripts/modal_run.py` | the Modal launcher: the stages of one origin on a GPU, the preflight and the download of the tables |
| `scripts/names.py` | the names and settings of the launcher, as named tuples: the Modal app and Volume, the container |
| `scripts/paths.py` | the root of the project, found with `pyprojroot` |
| `tests/` | one test file per module, and the pipeline tests |
| `results/` | the tables of the four origins, and of the first run under `first_run/` |
| `docs/` | the plan of the study and the plan of the response to its review |

The package composes libraries and adds little of its own: `numpyro_forecast` and NumPyro for the model, the fit, the simulation and the forecasts, BayesFlow for the network, the Nixtla libraries and Chronos-2 for the benchmarks, `utilsforecast` for the pinball loss, SciPy for the bootstrap. `AGENTS.md` holds the conventions.

## Development

```bash
make prek     # ruff, ty and the file checks
make tests    # pytest in parallel
```

Every function is type-checked at call time with beartype through the jaxtyping import hook, so a wrong argument type or array shape raises where it happens.
