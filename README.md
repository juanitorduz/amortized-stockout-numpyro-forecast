# Amortized Cold-Start Forecasts of Retail Demand Under Stockouts

We study a Bayesian time series model of retail demand on the [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) dataset. We are interested in three requirements:

1. We need **accurate forecasts** of the next 14 days, with intervals that contain the sales as often as they should (coverage).
2. We need to **understand the impact of the availability** on the sales (interpretability), as an empty shelf hides demand.
3. We need **forecasts for products with a short history**, as a new product has only a few days of sales (the cold-start problem).

**In this proof of concept, the amortized Bayesian model is the one that best balances the three requirements.** It is not the most accurate method at every forecast date. The one-pager below is a summary of the study. For more details, see the [white paper](docs/white_paper/v2/amortized-stockout-numpyro-forecast-v2.pdf) and the [notebook](notebooks/v2/amortized_cold_start.ipynb), which reports every method and every comparison.

This is version 2 of the study: the 5,000 series with the highest sales, on one GPU in the cloud. Version 1 ran the top 1,000 series on a laptop, and its [white paper](docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.pdf), [one-pager](docs/one_pager/v1/one-pager-amortized-stockout-numpyro-forecast-v1.pdf) and [notebook](notebooks/amortized_cold_start.ipynb) stay as they are.

<!-- The first page of the PDF as an image. `make one-pager` renders both. -->
[![The one-pager of the study: the three requirements, the four approaches, the steps of the amortization, the availability factor, the lift at full availability, the scores and the conclusion. The sections below hold the same content as text.](docs/images/one-pager-v2.png)](docs/one_pager/v2/one-pager-amortized-stockout-numpyro-forecast-v2.pdf)

*The one-pager, also as a [PDF](docs/one_pager/v2/one-pager-amortized-stockout-numpyro-forecast-v2.pdf).*

## The Experiment

Our Bayesian model is the [stockout model](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast). We compare four approaches:

- The **refit** fits our Bayesian model to every batch of new series with stochastic variational inference (SVI).
- The **network** is the **amortized** Bayesian model, which we train with [BayesFlow](https://bayesflow.org). It returns the posterior of the same model without a new fit.
- **LightGBM** is a [tree-based model](https://lightgbm.readthedocs.io) that we train on the series with a long history.
- **Chronos-2** is a [pretrained model](https://github.com/amazon-science/chronos-forecasting) that we use without any training.

The amortization has three steps:

1. We fit the model to 4,000 **warm** series, which have a long history. This fit gives the **population prior**, which describes a typical series.
2. We simulate many series from this prior and train a neural network on them.
3. The network reads the few days of sales of a new (**cold**) series, its **context**, and returns the posterior in a single pass.

We test this at four forecast dates of 2024: May 1, May 15, May 29 and June 12. The code and the white paper call them the origins 34, 48, 62 and 76. Each date has 1,000 cold series: best sellers whose older sales we hide. A method sees the last 3, 7, 14 or 28 days of a cold series and a planned availability, and forecasts the next 14 days.

## Interpretability

We do not want the model to read an empty shelf as low demand. Hence, we write the expected sales of a day as a product of three terms:

$$\text{expected sales} = \text{scale} \times \text{availability factor} \times \text{demand}$$

The **scale** is the sales of an average day. The **demand** is what the series would sell with full availability, in units of an average day. The **availability factor** is the share of this demand that is sold.

We tailor this factor to our intuition. With full availability, we forecast the unconstrained demand. With zero availability, the sales should be close to zero (residual sales can remain). In between, the curve varies continuously and saturates, as the first hours on the shelf sell the most.

At the latest forecast date, a typical series sells 73.7% of its demand at half availability and only 5.0% on a day without recorded stock. Hence, the parameters of this curve give us the cost of a stockout.

## Counterfactuals

A retailer wants to optimize the shelf (see [From Forecasts to Decisions](https://juanitorduz.github.io/forecast_to_decision/)). Hence, we need to understand how the availability of a product changes its sales. We forecast every cold series under its **plan** (the mean availability of the last 7 days) and under full availability. The **lift** is the relative change between the two. We would expect that more availability never lowers the sales.

<!-- The figure of the counterfactuals of the white paper: the output of the notebook cell with the tag white-paper-counterfactual. Save it again when the figure changes. -->
![Forecasts of the network, LightGBM and Chronos-2 for one cold series under the plan and under full availability, above the lift of every cold series against its planned availability. The lift of the network is never negative.](docs/images/counterfactual-v2.png)

*Top: the forecasts of one cold series under its plan (dashed) and under full availability (solid). Bottom: the lift of each cold series at the four dates, with 28 days of context, on an axis that ends at 100% (9 series of the network, 4 of LightGBM and 1 of Chronos-2 are above it). The label `amortized` stands for the network. For LightGBM, we use the model trained on the recorded availability.*

The lift of the network is never negative. The structure of the Bayesian model guarantees this, as its availability factor can only rise with the availability. The parameters of the model also give the size of this effect.

LightGBM and Chronos-2 read the availability as one more input, and nothing in them fixes the direction of its effect. Both lower the forecast of many series when we add stock, which is the wrong sign. LightGBM does so for 47.5% to 68.0% of the series, by at most 16.3%. Chronos-2 does so for 22.0% to 35.3%, and it reacts much less: for a plan below 80% its median lift is 1.1% to 3.0%, against 13.2% to 14.5% for the network.

## Accuracy, Coverage and Cost

**Accuracy is not the main dimension we are interested in**, but a forecast still has to be good.

| Method | May 1 | May 15 | May 29 | June 12 | Sales inside the 90% interval |
|---|---:|---:|---:|---:|---:|
| Network | **0.881** | 0.778 | 0.782 | **0.834** | 91.0% to 95.0% |
| Refit | 0.888 | 0.785 | 0.785 | 0.841 | 88.8% to 94.0% |
| LightGBM | 0.973 | **0.773** | **0.723** | 0.863 | 76.8% to 86.5% |
| Chronos-2 | 0.945 | 0.904 | 0.839 | 0.904 | 91.1% to 94.3% |

*The score of the cold series (CRPS, lower is better) averaged over 3, 7, 14 and 28 days of context. Bold marks the lowest score of a date, and a small difference can be noise. The white paper also scores a refit with priors set by hand and a second version of Chronos-2.*

Amortizing a fitted model gives good forecasts, as the network is as accurate as the refit when both read a planned availability. There is no absolute winner, as the best method changes with the date.

The network is better than LightGBM on May 1 and June 12, undecided on May 15 and worse on May 29, where its score is 8.1% higher. With the products resampled, it is better than LightGBM at none of the dates, and still worse on May 29. It is better than both versions of Chronos-2 at every date.

With 3 days of sales, the network is the only method whose score is among the two lowest at every date, although LightGBM is lower at two of them. The population prior matters most here: it lowers the score of the refit by 10% to 15%, compared with the priors set by hand.

A 90% interval should contain about 90% of the sales. **LightGBM is not well calibrated**, as its intervals contain only 76.8% to 86.5%. Those of the network contain 91.0% to 95.0%. They are too wide with 3 days of sales and miss on the days with a stockout, so we would check them before we set a safety stock.

For 1,000 new series the refit takes about 29 seconds, and the network about 2.4 seconds. The simulation and the training (about 5 minutes per date) pay off after 10,600 to 12,000 new series in batches of 1,000, which is more than the 1,000 of this study. One series at a time they pay off after 10 to 12 new series, a number that describes the GPU of this study more than the method.

The conclusions of version 1 hold on the panel five times larger, with three changes. The measured gain from the population prior is smaller (17% to 20% in version 1), on May 1, May 15 and May 29 mostly as the refit with the priors set by hand improved. LightGBM scores the shared series lower at three of the four dates, and on May 29 the network is now worse than LightGBM, where version 1 was undecided. When the methods read the recorded availability instead of a plan, the network is now worse than the refit on May 1 and than LightGBM on May 15.

## Conclusions and Next Steps

> **In these experiments, the amortized Bayesian model is the best one to balance the requirements: accuracy, interpretability, coverage and forecasts for short time series.**

LightGBM has the lowest score at two dates, but neither it nor Chronos-2 states how the availability acts on the sales. The refit does, but it needs a new fit for every batch of new series. Our next steps are:

1. Run the study on all 50,000 series.
2. Train one network for several dates.
3. Compare against [`pymc-pfn-core`](https://github.com/pymc-labs/pymc-pfn-core).
4. Bring the simulator closer to the data.
5. Test on held-out products.
6. Add the price to the model.

## Limitations

- This is a proof of concept on one dataset, and the cold series are best sellers seen through a short window, not product launches.
- Without any sales of a series, the score of the forecast under planned availability is higher than that of the sales distribution of the warm series on May 1, May 15 and May 29, and the two tie on June 12.
- None of the four dates is an untouched test set, and we did not tune LightGBM or train Chronos-2.
- The size of the availability effect rests on the model assumptions, and we cannot score the forecasts under full availability, as the dataset does not record the demand.
- This study informs the discount and promotion effects least: with 28 days of sales, the posterior variance of the discount effect is only 2% to 9% below that of the population prior.
- The out-of-distribution test of the amortized Bayesian workflow flags 3.1% to 6.5% of the forecasts of the cold series, and 50% to 67% of the flags fall on the quarter of the series that sells most. We read a flag as a diagnostic, as the study has no reference posterior to judge it against.

## Reproduce

The study requires Python 3.14 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs `brew install libomp`. Version 2 runs on one L4 GPU in [Modal](https://modal.com), which needs a Modal account and `uv run modal setup`.

```bash
make setup                      # uv sync --extra all
make run PANEL=smoke ORIGIN=62  # a rehearsal of the container in minutes, whose tables mean nothing
make run ORIGIN=62              # the development origin of the top 5,000 series, on a GPU in Modal
make run ORIGIN=34 FORCE=1      # also for 48 and 76
make notebook                   # execute the notebook of version 2 from results/v2/
make one-pager                  # render the one-pager and its image in this README (needs Quarto and poppler)
```

The first run downloads the data (106 MB) and the Chronos-2 weights at pinned revisions, on the laptop and in Modal.

A run costs money. The 13 launches of the four origins ran for 6.8 hours and cost 9.71 USD. The stages of an origin take 1.3 to 1.7 hours and cost 1.91 to 2.62 USD at origins 34, 48 and 76. They take 2.1 hours and cost 3.23 USD at origin 62, the development origin, which runs a second variant of the population prior.

`FORCE=1` is needed at origins 34, 48 and 76, as their runs are already logged in `results/v2/`.

Keep `make run` running until it ends, or pass fewer stages at a time (`make run ORIGIN=62 STAGES="panel warm recovery train checks"`). Check `uv run modal app list` after a lost or interrupted client: the launch may be canceled or still running. The tables come back to `results/v2/origin_<n>/` when a launch ends. To fetch them by hand, run `uv run modal volume get amortized-stockout-study results/v2/origin_<n> results/v2/ --force`.

`make study ORIGIN=62 FORCE=1` is the laptop route of version 1. It runs the top 1,000 series and overwrites the committed tables of `results/origin_<n>/` with those of the upgraded packages. Without `FORCE=1` the first stage is refused.

The package is in `src/`, the stages of the study in `scripts/run.py`, the Modal launcher in `scripts/modal_run.py` and the tables that the notebooks load in `results/`. Run `make prek` and `make tests` to check a change. [`AGENTS.md`](AGENTS.md) holds the study protocol and the conventions.
