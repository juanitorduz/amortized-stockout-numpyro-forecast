# Amortized Cold-Start Forecasts of Retail Demand Under Stockouts

We forecast the demand of products that a store has just started to sell with a Bayesian model, and we compare two ways to compute its posterior: a refit with stochastic variational inference (SVI), and a neural network trained on simulations of the model. The [one-pager](docs/one_pager/v1/one-pager-amortized-stockout-numpyro-forecast-v1.pdf) is a summary of the study. For more details, see the [white paper](docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.pdf) and the [notebook](notebooks/amortized_cold_start.ipynb), which reports every method and every comparison.

## Motivation

A retailer needs a forecast for every product in every store, and new series appear all the time. With a few days of sales there is little to learn from (the **cold-start problem**), and stockouts hide a part of the demand on these days.

A Bayesian model can combine those few days with a prior learned from the series with a long history, but a refit solves an optimization problem for every batch of new series. With **amortized inference** we pay this cost in advance: a trained network returns the posterior in a fraction of a second.

A forecast also serves a decision, so accuracy is not enough. We want parameters with a business meaning, and an answer to questions such as how much we would sell with a full shelf.

## The Experiment

<!-- Figure 1 of the white paper, cropped from its PDF. Crop it again when the figure changes. -->
![The fit of the warm series gives the population prior, simulations from this prior train the network, and the network turns the context of a cold series into a posterior and a forecast. A dashed path shows the SVI refit that the network replaces.](docs/images/experiment.png)

*The data is black, the SVI fits are orange, the population prior and the network are blue, and what we get for a new series is green. The dashed path is the refit that the network replaces.*

- **Data.** We use the 1,000 best-selling series of [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) before each of four forecast dates, the **origins** (days 34, 48, 62 and 76). The 800 **warm** series keep their history, and the 200 **cold** series are treated as new.
- **Task.** A method sees the last 3, 7, 14 or 28 days of a cold series (its **context**) and a planned availability, and forecasts the next 14 days.
- **Model.** The [stockout model](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast) multiplies the demand by a factor that depends on the availability. We fit it with the priors of that example, `svi (base prior)`, and with a prior learned from the warm series (the **population prior**), `svi (population prior)`. The [BayesFlow](https://bayesflow.org) network, `amortized`, has the population prior too.
- **Benchmarks.** We compare with [LightGBM](https://lightgbm.readthedocs.io), trained on the warm series, and with the pretrained [Chronos-2](https://github.com/amazon-science/chronos-forecasting).

## Results

### Accuracy

| Method | Origin 34 | Origin 48 | Origin 62 | Origin 76 |
|---|---:|---:|---:|---:|
| `amortized` | 1.519 | **1.392** | 1.353 | **1.406** |
| `svi (population prior)` | 1.534 | 1.419 | 1.367 | 1.415 |
| `svi (base prior)` | 1.590 | 1.579 | 1.498 | 1.527 |
| LightGBM | 1.796 | 1.402 | **1.317** | 1.569 |
| Chronos-2, inputs ahead | **1.467** | 1.548 | 1.489 | 1.505 |
| Chronos-2, last inputs repeated | 1.484 | 1.631 | 1.439 | 1.504 |

*The CRPS of the cold series in units sold (the error of the whole forecast distribution, lower is better), under planned availability and on the mean over the four context lengths. Bold marks the lowest score of an origin, which does not mean that the difference is decided (see the verdicts in the white paper).*

- The network **can replace the refit**: its score is 0.6% to 1.9% lower than that of the refit with the same prior.
- **The prior matters more than the inference method.** With 3 days of context, the population prior lowers the score of the refit by 17% to 20%. At origin 34, however, it makes the forecast worse with 14 and 28 days.
- **No method is the most accurate at every origin.** The network is better than LightGBM at origins 34 and 76, and the comparison is undecided at the other two, where LightGBM is better with only 3 days of context. These verdicts do not hold when we resample products instead of series. Against Chronos-2 the network is better at three origins, and at origin 34 it is worse than the version with the inputs ahead.

### Interpretability

The parameters of the model state how the availability acts on the sales, which neither LightGBM nor Chronos-2 does. At the median of the population prior for origin 76, a day without stock sells 4.9% of the demand and a day with half availability sells 70.7%. The model also gives the holiday effect of a typical series: 0.29 to 0.30 times the sales of an average day. The discount and promotion effects, on the other hand, stay at the base prior, so this study does not inform them.

### Interventions

<!-- Figure 7 of the white paper, cropped from its PDF. Crop it again when the figure changes. -->
![Forecasts of the network, LightGBM and Chronos-2 for one cold series under the plan and at full availability, above the lift of every cold series against its planned availability. The lift of the network is never negative.](docs/images/counterfactual.png)

*Top: the forecasts of one cold series under the planned availability (dashed) and at full availability (solid). Bottom: the lift of every cold series, the relative change of its expected sales from the plan to full availability.*

More stock cannot lower the sales, and by construction the forecast of the network never falls at full availability. LightGBM learns this effect from the data: it agrees on the direction for the series with a plan below 80%, but it lowers its forecast for 12.5% to 45.0% of all the cold series, by at most 3.1%. Chronos-2 lowers its forecast for 14.5% to 31.5% of them and moves much less. We cannot score these forecasts, as the dataset does not record the demand.

### Cost

For 200 new series, the network needs about half a second and the refit about 35 seconds. In exchange, each origin needs 9 to 10 minutes to simulate and train on a laptop, which the network pays back after 224 to 264 new series one at a time, or 3,100 to 3,300 in batches of 200. Both need the fit of the warm series first (2 to 3 minutes).

## Limitations

- This is a proof of concept on one dataset, and the cold series are best sellers seen through a short window, not product launches.
- The forecast intervals are not yet good enough to set a safety stock, as they miss often on the days with a stockout.
- Without any sales of a series, the forecast does not beat the sales distribution of the warm series.
- None of the origins is an untouched test set, and we did not tune LightGBM or train Chronos-2.
- The size of the availability effect rests on the model assumptions, and no experiment checks it.

## Reproduce

The study requires Python 3.14 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs `brew install libomp`.

```bash
make setup                      # uv sync --extra all
make study ORIGIN=62            # the development origin: about 90 minutes on an Apple M4 Pro
make study ORIGIN=34 FORCE=1    # about 60 minutes each, also for 48 and 76
make notebook                   # execute the notebook from results/
```

The first run downloads the data (106 MB) and the Chronos-2 weights at pinned revisions. `FORCE=1` is needed at origins 34, 48 and 76, as their runs are already logged in `results/`.

The package is in `src/`, the stages of the study in `scripts/run.py` and the tables that the notebook loads in `results/`. Run `make prek` and `make tests` to check a change. [`AGENTS.md`](AGENTS.md) holds the study protocol and the conventions.
