# Plan: response to the first review of the white paper (pull request 9)

Status: revision 2, after one adversarial review of revision 1 (section 5). Section 6 lists the findings of the review of the text. Written on 2026-12-17 after the review "Initial comments" of commit `3a35610` and before any change to the code or the tables. It is committed before the code, and the code before the new runs, as `AGENTS.md` asks.

## 1. The comments

The review has 17 comments on `docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.qmd` (R1 to R17, in the order of the lines).

| Comment | Line | What it asks | Response |
|---|---|---|---|
| R1 | 36 | The first sentence reads as AI writing. Go from the general (forecasting in retail) to the specific case. | Rewrite the first paragraphs: forecasting in retail, the cold start, the stockouts, then the case of a product with three days of sales. |
| R2 | 38 | Write the two sources of information as bullets. | Two bullets: the prior and the sales of the new series. |
| R3, R4 | 40 | The posterior is an optimization only with SVI, which we use at scale. Motivate the refit: a forecast must use the latest sales. | Say that at the scale of a retailer we use SVI, which turns inference into an optimization. Say that the posterior has to be updated whenever new days of sales arrive, so the refit runs again and again. |
| R5 | 42 | Say that the posterior also gives counterfactuals of a causal forecasting model, and add a figure of them. | One paragraph in the introduction, a new subsection *Counterfactuals* in *Results* and a new figure (section 2, D1). |
| R6 | 44 | Link `numpyro_forecast`. | Link the repository. |
| R7 | 44 | Footnote on the $1{,}000$ series: chosen for simplicity, the whole dataset comes next, and the model was already fitted to all $50{,}000$ series on a GPU. | Footnote with a link to [Forecasting Retail Demand Under Stockouts](https://juanitorduz.github.io/fresh_retail_stockout/). |
| R8 | 44 | The paragraph is confusing: explain more. | Replace the paragraph by a numbered list of the steps of the experiment. |
| R9 | 46 | Define the context and explain Figure 1 better. | Define the context where it first appears. Redraw Figure 1 (D3) and write a caption that says what each line and area is. |
| R10 | 47 | Use the first colors of the palette (`C0`, `C1`, `C2`) in all figures. | D3. |
| R11 | 54 | Do we need to fit at all? | A question: answered in the text. We fit the model once per forecast date, to the warm series, to learn the population prior and to simulate the training data of the network. No new series needs a fit. Most of the gain comes from that one fit (*Prior*), so it is not optional. |
| R12 | 55 | Explain what "prior" means: a prior set by hand, or the result of inference? | Say it in the introduction and in *Amortization*: the **base prior** is the prior of the stockout example, set by hand, except its prior of the scale, which comes from the warm series. The **population prior** is the result of inference: the posterior draws of the warm series, summarized by one multivariate Normal (an empirical Bayes step), except the three parameters of the dynamics of the level, which keep the base prior. |
| R13 | 56 | Can Chronos-2 and LightGBM give counterfactuals on the availability (availability set to one)? How do they compare? | A question: checked with a new stage (D1). The scores under realized availability that `results/` already holds add whether a method reads the recorded availability of a stockout day (D2). |
| R14 | 57 | Quantify how far the intervals are off. Maybe the forecast is good enough even if the intervals are not. | Give the coverage over all days and context lengths next to the two failures (D2). |
| R15 | 69 | Add interpretability to *Motivation*: the effect of the availability, and price elasticities in a model with prices. | A third motivation in *Motivation*, and prices in *Next Steps*. |
| R16 | 180 | Figure 2 is too small. | Width from $30\%$ to $60\%$ of the text. |
| R17 | 206 | Add interpretability and counterfactuals to the results: where a transparent causal model differs from a black box. | The subsection *Counterfactuals* (D1, D2) and one lesson in *Conclusions*. |

## 2. Decisions

**D1. A counterfactual forecast of each method.** No result in `results/` holds a forecast at an availability that differs from the plan or the recorded one. Two new stages of `scripts/run.py` compute one, and the notebook plots it.

- **The scenarios.** The cold series of each origin with the longest context ($k = 28$), and their $14$ forecast days under two availabilities: the plan (the mean of the last $7$ days, as in every planned forecast), and **full availability** ($1$ on every forecast day). The promotions and the calendar stay. One model per method, with one set of random numbers, serves both scenarios.
- **The network.** The first network of the reported treatment, with the random keys of the `amortized` stage. A helper `network_keys` gives both stages the same keys.
- **LightGBM.** The model trained on the recorded availability (information set `realized`), because it is the one that reads the availability of each forecast day. The model trained on the plan reads the mean availability of the week before a day, so a plan of one says that the past week had no stockout, not that the forecast days have none. Choosing the model that can answer the question is the fair choice.
- **Chronos-2.** The version with covariates and cross-learning that the notebook shows (last inputs repeated). The availability of every cold series changes at once, and the warm series keep their inputs. With cross-learning a cold series shares its batch with other cold series, so its lift can also move with theirs. The series whose plan is already $1$ show how much (there are $7$ to $19$ per origin).
- **A check against the scored forecasts.** Every stage of the four origins ran at commit `35946d7`, and the new stages run at a later commit, so `score` cannot check them without a rerun of every stage. Each new stage therefore checks itself and stops on a mismatch: the forecast of the network under the plan equals the stored forecast of the same network and context, the LightGBM model given the recorded availability equals the stored realized forecast, and Chronos-2 under the plan equals its stored planned forecast. Two read-only checks before this revision found exact equality for the network at origins $34$, $62$ and $76$, for LightGBM at origin $62$ and for Chronos-2 on MPS at origin $62$. The checks also run in the small study of `tests/test_run.py`, which runs the two new stages, so no separate test is needed.
- **Two stages.** LightGBM and torch cannot share a process on macOS, so `counterfactual` runs the network and LightGBM, and `counterfactual_chronos` runs Chronos-2. They come before `score` in `STAGES` and in the `Makefile`, so that a fresh `make study` runs them in order. They use no new random stream, so the keys of every other stage stay the same.
- **The tables.** `results/origin_<n>/counterfactual.parquet` and `counterfactual_chronos.parquet`: one row per method, scenario, series and day, with the availability that the forecast read, the mean of the $19$ quantiles and the quantiles $5\%$, $50\%$ and $95\%$. The $19$ quantiles would exceed the $500$ kB limit of `check-added-large-files` (about $1.3$ MB for the first table).
- **What it shows.** The demand is not recorded, so no counterfactual can be scored. One check needs no demand: if the stock limits the sales, more stock cannot lower the expected sales. The **lift** of a series is the sum over the $14$ days of the mean forecast at full availability, divided by the same sum under the plan, minus one. The notebook gives, per method and origin, the median lift, the share of series with a negative lift, and the lift of the series whose plan is $1$. The figure shows the lift against the plan of each series at the four origins, and one series under both scenarios for each method. The series is chosen by a rule fixed now: of the six example series of origin $76$ (`example_series.parquet`), the one with the lowest plan. The lift of the network follows its availability factor approximately (the forecast is clipped at zero, and the mean of $19$ quantiles leaves out the tails).

**D2. Numbers from the tables that exist.** Two answers need no new run, only a new table in the notebook.

- **The offset of the intervals (R14).** The coverage of the $90\%$ interval over all forecast days and the four context lengths, per method, origin and information set. Under planned availability the network covers $88.8\%$ to $94.2\%$, LightGBM $66.9\%$ to $81.7\%$ and Chronos-2 (last inputs repeated) $89.8\%$ to $93.1\%$. Under realized availability the network covers $93.4\%$ to $97.9\%$. The two failures of the paper stay, with the share of the days they concern.
- **Does a method read the availability of a stockout day?** The score on the days below half availability under planned and under realized availability, per method and origin, pooled over the context lengths. When the recorded availability is given, the score of the network falls from $2.26$ to $3.61$ to $0.55$ to $1.75$, that of LightGBM from $2.47$ to $3.74$ to $0.63$ to $1.80$, and that of Chronos-2 (last inputs repeated) barely moves, from $2.40$ to $3.26$ to $2.33$ to $3.14$. This check does not say whether a counterfactual is valid: a method can follow the recorded availability and still move the wrong way when the availability is set to $1$. Only D1 answers R13.

**D3. Colors.** Observed sales are black in every figure, as in the example forecasts of the notebook. The other elements of a figure take the colors in order: in Figure 1 the availability `C0`, the context `C1` and the forecast window `C2`, with the starts of the four contexts as labeled lines in place of four shaded areas. In Figure 2 the population prior `C0` and the base prior `C1`, and the same in the figure of the two priors in the notebook. The scores and the counterfactual figure keep the color of each method (`amortized` `C0`, `svi` `C1`, LightGBM `C2`, Chronos-2 `C3`), as `AGENTS.md` asks.

**D4. The text.** The paper keeps its eight sections. *Motivation* gets a third motivation (interpretability) and a sixth question (counterfactuals). *Results* gets *Counterfactuals* after *Uncertainty*. *Conclusions* gets one lesson, one limit and a fifth next step (prices). Every new number is read from the executed notebook, and the number check of pull request 9 is run again with checks for the new numbers.

**D5. The provenance table of the notebook.** It says whether every stage of an origin ran at the commit of its tables. The new stages run at a later commit, so the table compares only the stages that `score` recorded (`stage_seconds` of `config.json`) and `score` itself, and a new column gives the commit of the two new stages. The two sentences under it that count the stage runs are corrected.

## 3. Order of the commits

1. This plan.
2. The two stages, their checks, the helper, the stage list of `tests/test_run.py`, of the `Makefile`, of the `README` and of the docstring of `scripts/run.py`.
3. The tables of origin $62$ (the development origin), then those of $34$, $48$ and $76$, each origin in its own commit, with its `runs.jsonl`.
4. The notebook: Figure 1 and the two prior figures redrawn, the provenance table (D5), the two tables of D2, the subsection on full availability with its table and figure (tag `white-paper-counterfactual`), one key finding.
5. The `README`: one bullet on the counterfactuals.
6. The paper and its PDF.

## 4. What is not done

- **No score of a counterfactual.** The dataset does not record the demand.
- **No other context length, network or version of Chronos-2 in the counterfactual.** One of each answers the question of R13.
- **No rerun of `score`.** It would need every stage of every origin again at the new commit.
- **No change to any scored result.** The two stages add tables and change none.

## 5. Review of revision 1

One adversarial review read revision 1 against the code and the tables. All the numbers of D2 reproduce. Its findings and what changed:

1. **Provenance.** The new stages would make the provenance table of the notebook say that the stages of an origin ran at two commits, and `score` would never check them. Changed: D5, and the checks inside the stages (D1).
2. **The test.** A test in the small study runs both stages at one commit, so it cannot catch a mismatch with the forecasts stored at `35946d7`. Changed: the checks inside the stages replace it.
3. **The sign of a lift.** The response to the availability on recorded stockout days does not show that a counterfactual is valid. At origin $62$ (the development origin) the LightGBM model trained on the recorded availability forecasts less at full availability than under the plan for $94\%$ of the cold series, with a median lift of $-6.5\%$. Changed: D2 no longer answers R13, and D1 reports the share of negative lifts.
4. **Information sets.** The coverage ranges were for planned availability only. Changed: both information sets.
5. **The priors.** The answer to R12 left out the scale prior of the base prior and the dynamics of the population prior. Changed.
6. **Chronos-2 batches.** With cross-learning, a lift can move with the other cold series of a batch. Changed: the lift of the series with a plan of $1$ is reported.
7. **The example series.** Changed: the rule is fixed in D1 before the runs.
8. **The statistic of the lift.** The median does not follow the factor. Changed: the tables store the mean of the $19$ quantiles.
9. **The color of the sales.** Changed: black in every figure (D3).

## 6. Review of the text

One adversarial review read the new text of the paper, the notebook and the `README` against the tables, before the commits of steps 4 to 6. Its findings and what changed:

1. **The sign of a lift of Chronos-2.** The text gave "a lift of up to $5.1\%$" for the series with a plan of $1$, from an absolute value. The lift runs from $-5.1\%$ to $1.5\%$. Changed: the text gives both ends.
2. **Chronos-2 at origin $76$.** "Chronos-2 barely moves" does not hold at every origin. For a plan below $80\%$ its median lift is $2.7\%$, $0.3\%$, $2.2\%$ and $7.4\%$ at the four origins. Changed: the text gives this range next to that of the network.
3. **The cause of the sign of LightGBM.** The text stated as a fact that LightGBM learns the association between a partial availability and high sales. No output tests it. Changed: the text says so.
4. **The base prior.** "Set by hand, before any data" is wrong: the stockout example reads the prior of the floor from the data. Changed: "set by hand in the stockout example".
5. **The offset under realized availability.** "Too wide" does not hold at origin $34$, where the interval is $2.2$ points above its nominal level. Changed: the text gives the offset per origin.
6. **The answer to R14.** "Useful as they are" did not follow from the comparison with the refit, which has the same model. Changed: the text gives the verdicts against the refit, LightGBM and Chronos-2.
7. **Interpretability.** The posterior of a new series barely narrows the effects of the discount and of the promotion: on simulated series its contraction is at most $0.12$. Changed: *Motivation* says that these two effects are those of a typical series.
8. **The footnote on the whole dataset.** The linked post fits the model with its hierarchy of stores, not the model of this study. Changed.
9. **Smaller points.** Changed: the LightGBM model of the counterfactual is told apart from the one of the scores, the caption of the counterfactual figure names its bands, and four sentences that staged a contrast or repeated a stock phrase are cut.

The number check of pull request 9 has a check for each new number.

**What was seen before this revision.** The read-only checks of D1 computed the lift of the network at origins $34$ and $76$ and the lift of LightGBM at origin $62$. The rule for the example series and the sign check were fixed after them, and no choice of D1 depends on a number from origin $34$ or $76$.
