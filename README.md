# Amortized Cold-Start Forecasts of Retail Demand Under Stockouts

We study a Bayesian time series model of retail demand on the [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) dataset. We are interested in three requirements:

1. We need **accurate forecasts** of the next 14 days, with intervals that contain the sales as often as they should (coverage).
2. We need to **understand the impact of the availability** on the sales (interpretability), as an empty shelf hides demand.
3. We need **forecasts for products with a short history**, as a new product has only a few days of sales (the cold-start problem).

**In this proof of concept, the amortized Bayesian model is the one that best balances the three requirements.** It is not the most accurate method at every forecast date. The one-pager below is a summary of the study. For more details, see the [white paper](docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.pdf) and the [notebook](notebooks/amortized_cold_start.ipynb), which reports every method and every comparison.

<!-- The first page of the PDF as an image. `make one-pager` renders both. -->
[![The one-pager of the study: the three requirements, the four approaches, the steps of the amortization, the availability factor, the lift at full availability, the scores and the conclusion. The sections below hold the same content as text.](docs/images/one-pager.png)](docs/one_pager/v1/one-pager-amortized-stockout-numpyro-forecast-v1.pdf)

*The one-pager, also as a [PDF](docs/one_pager/v1/one-pager-amortized-stockout-numpyro-forecast-v1.pdf).*

## The Experiment

Our Bayesian model is the [stockout model](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast). We compare four approaches:

- The **refit** fits our Bayesian model to every batch of new series with stochastic variational inference (SVI).
- The **network** is the **amortized** Bayesian model, which we train with [BayesFlow](https://bayesflow.org). It returns the posterior of the same model without a new fit.
- **LightGBM** is a [tree-based model](https://lightgbm.readthedocs.io) that we train on the series with a long history.
- **Chronos-2** is a [pretrained model](https://github.com/amazon-science/chronos-forecasting) that we use without any training.

The amortization has three steps:

1. We fit the model to 800 **warm** series, which have a long history. This fit gives the **population prior**, which describes a typical series.
2. We simulate many series from this prior and train a neural network on them.
3. The network reads the few days of sales of a new (**cold**) series, its **context**, and returns the posterior in a single pass.

We test this at four forecast dates of 2024: May 1, May 15, May 29 and June 12. The code and the white paper call them the origins 34, 48, 62 and 76. Each date has 200 cold series: best sellers whose older sales we hide. A method sees the last 3, 7, 14 or 28 days of a cold series and a planned availability, and forecasts the next 14 days.

## Interpretability

We do not want the model to read an empty shelf as low demand. Hence, we write the expected sales of a day as a product of three terms:

$$\text{expected sales} = \text{scale} \times \text{availability factor} \times \text{demand}$$

The **scale** is the sales of an average day. The **demand** is what the series would sell with full availability, in units of an average day. The **availability factor** is the share of this demand that is sold.

We tailor this factor to our intuition. With full availability, we forecast the unconstrained demand. With zero availability, the sales should be close to zero (residual sales can remain). In between, the curve varies continuously and saturates, as the first hours on the shelf sell the most.

At the latest forecast date, a typical series sells 70.7% of its demand at half availability and only 4.9% on a day without recorded stock. Hence, the parameters of this curve give us the cost of a stockout.

## Counterfactuals

A retailer wants to optimize the shelf (see [From Forecasts to Decisions](https://juanitorduz.github.io/forecast_to_decision/)). Hence, we need to understand how the availability of a product changes its sales. We forecast every cold series under its **plan** (the mean availability of the last 7 days) and under full availability. The **lift** is the relative change between the two. We would expect that more availability never lowers the sales.

<!-- Figure 7 of the white paper, cropped from its PDF. Crop it again when the figure changes. -->
![Forecasts of the network, LightGBM and Chronos-2 for one cold series under the plan and under full availability, above the lift of every cold series against its planned availability. The lift of the network is never negative.](docs/images/counterfactual.png)

*Top: the forecasts of one cold series under its plan (dashed) and under full availability (solid). Bottom: the lift of each cold series at the four dates, with 28 days of context. The label `amortized` stands for the network. For LightGBM, we use the model trained on the recorded availability.*

The lift of the network is never negative. The structure of the Bayesian model guarantees this, as its availability factor can only rise with the availability. The parameters of the model also give the size of this effect.

LightGBM and Chronos-2 read the availability as one more input, and nothing in them fixes the direction of its effect. Both lower the forecast of some series when we add stock, which is the wrong sign. LightGBM does so for 12.5% to 45.0% of the series, all with a plan above 80% and by at most 3.1%. Chronos-2 does so for 14.5% to 31.5%, and it reacts much less: for a plan below 80% its median lift is 0.3% to 7.4%, against 15.1% to 21.6% for the network.

## Accuracy, Coverage and Cost

**Accuracy is not the main dimension we are interested in**, but a forecast still has to be good.

| Method | May 1 | May 15 | May 29 | June 12 | Sales inside the 90% interval |
|---|---:|---:|---:|---:|---:|
| Network | 1.519 | **1.392** | 1.353 | **1.406** | 88.8% to 94.1% |
| Refit | 1.534 | 1.419 | 1.367 | 1.415 | 85.6% to 92.6% |
| LightGBM | 1.796 | 1.402 | **1.317** | 1.569 | 66.6% to 81.5% |
| Chronos-2 | **1.484** | 1.631 | 1.439 | 1.504 | 89.8% to 93.1% |

*The score of the cold series (CRPS, lower is better) averaged over 3, 7, 14 and 28 days of context. Bold marks the lowest score of a date, and a small difference can be noise. The white paper also scores a refit with priors set by hand and a second version of Chronos-2, which has a lower score on May 1 (1.467).*

Amortizing a fitted model gives good forecasts, as the network is as accurate as the refit. There is no absolute winner, as the best method changes with the date. The network is better than LightGBM on May 1 and June 12 and undecided at the other two dates, and these verdicts do not hold when we resample products instead of series. It is better than Chronos-2 at every date but May 1.

With 3 days of sales, the network is the only method whose score is among the two lowest at every date, although LightGBM is lower at two of them. The population prior matters most here: it lowers the score of the refit by 17% to 20%, compared with the priors set by hand.

A 90% interval should contain about 90% of the sales. **LightGBM is not well calibrated**, as its intervals contain only 66.6% to 81.5%. Those of the network contain 88.8% to 94.1%. They are too wide with 3 days of sales and miss on the days with a stockout, so we would not set a safety stock with them yet.

For 200 new series the refit takes about 35 seconds, and the network about half a second. Its training (9 to 10 minutes per date on a laptop) pays off after 224 to 264 new series one at a time, or 3,100 to 3,300 in batches of 200.

## Conclusions and Next Steps

> **In these experiments, the amortized Bayesian model is the best one to balance the requirements: accuracy, interpretability, coverage and forecasts for short time series.**

LightGBM and Chronos-2 each have the lowest score at one date, but neither states how the availability acts on the sales. The refit does, but it needs a new fit for every batch of new series. Our next steps are:

1. Run the study on all 50,000 series.
2. Train one network for several dates.
3. Compare against [`pymc-pfn-core`](https://github.com/pymc-labs/pymc-pfn-core).
4. Bring the simulator closer to the data.
5. Test on held-out products.
6. Add the price to the model.

## Limitations

- This is a proof of concept on one dataset, and the cold series are best sellers seen through a short window, not product launches.
- Without any sales of a series, the forecast does not beat the sales distribution of the warm series.
- None of the four dates is an untouched test set, and we did not tune LightGBM or train Chronos-2.
- The size of the availability effect rests on the model assumptions, and we cannot score the forecasts under full availability, as the dataset does not record the demand.
- The discount and promotion effects stay at the priors set by hand, so this study does not inform them.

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
