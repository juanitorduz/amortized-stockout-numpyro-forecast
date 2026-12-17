# Plan: response to the second review of the white paper (pull request 9)

Status: revision 2, after one adversarial review of revision 1 (section 6). Section 7 lists the findings of the two reviews of the result. Section 8 is the plan of the follow-up, and section 9 the review of that plan. Written on 2026-12-17 after the second review of commit `6054da1` and before any change to the code, the tables or the paper. It is committed before the code, and the code before the new runs, as `AGENTS.md` asks.

## 1. The comments

The review has 5 comments on `docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.qmd` (S1 to S5, in the order of the lines).

| Comment | Line | What it asks | Response |
|---|---|---|---|
| S1 | 36 | The text still reads as AI writing. Look at the blog and at two posts of PyMC Labs. | Rewrite the prose of the whole paper against those texts (D1). |
| S2 | 245 | Make the figure of the scores much bigger. | A grid of two by two panels at the full width of the text (D4). |
| S3 | 311 | Also generate counterfactuals with the availability set to $1$, to model the true demand, as one more figure. | A new figure of the demand forecast of the model, which needs one more scenario in the `counterfactual` stage (D3). |
| S4 | 320 | Put the results in tables that are easy to read, not in the prose, and mark the winner in bold. | One table per question of *Results*, with the winner in bold (D2). |
| S5 | 320 | S4 applies to the whole paper. | A table in *The Dataset* and in every subsection of *Results*, and an introduction that points to them (D2). |

## 2. Decisions

**D1. The voice.** The paper was written to the simplified English of `AGENTS.md`. The result is correct and it does not read like the author. We compared it with [Demand Forecasting with Censored Likelihood](https://juanitorduz.github.io/demand/), [Probabilistic Time Series Analysis](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting) and [Cohort Revenue & Retention Analysis](https://www.pymc-labs.com/blog-posts/cohort-revenue-retention). The sentences are about as long as those of the posts ($16$ to $18$ words), so their length is not the difference. These are:

- **The opening.** The posts start with the general problem and its place in a business, and then narrow down. The first review asked for this (R1). The response then deleted the general sentence, on the advice of a checklist of AI patterns. That was a mistake. The posts are the standard here, not the checklist.
- **How a sentence starts.** About two of three sentences of the paper open with their subject. In the posts it is about half: the others open with the context or a connective ("In practice", "Nevertheless", "In addition", "Hence", "For example").
- **The lists.** Every one of the $70$ list items of the paper has a bold lead. The posts are prose with a few plain lists.
- **The noun phrases.** The paper uses "of" $4.9$ times per $100$ words, against $1.7$ to $2.5$ in the posts ("the prior of the scale of a series").
- **No passive.** The paper avoids the passive, which gives $21$ times "that we" ("the prior that we learn from the series with a long history").
- **The words.** The paper says "the series with a long history" five times. The posts use the term of the field, once it is defined.
- **No stance.** The posts hedge and judge ("often", "it seems", "as expected", "this is exactly what we want"). The paper almost never does.

The rewrite follows these rules:

1. The introduction goes from forecasting in a business, to retail demand, to the cold start and the stockouts, to Bayesian models and the cost of inference, to what this work does. It names the business question: what a planner should order.
2. A paragraph has one to four sentences. About half of the sentences open with the context or a connective, and a reason goes in the sentence of its claim ("as", "since", "so").
3. A noun phrase has at most one "of". A compound or a participle replaces the rest ("the prior learned from the warm series", "each series' scale"). The passive is allowed.
4. The terms of the field are used (censored demand, baseline, covariates, global model), and "warm" and "cold" series from their definition on.
5. A list stays where the items are parallel and the reader looks them up: the two sources of information (R2), the steps of the experiment (R8), the six questions, the design, the methods, the terms of the availability factor, the steps of the amortization and the next steps. A kept list has plain items. Only a list that defines terms keeps them in bold. The reading of a table and the conclusions are paragraphs.
6. Results go to tables (D2). A paragraph on a table gives the takeaway and at most two numbers.
7. A result gets a plain judgment where the numbers support one ("as expected", "which is good!", "quite reasonable"), and a hedge where they do not ("it seems", "consistent with"). No judgment is added that the current paper does not support.
8. The signposts of the posts are used: "In this work, we", "Let's", "Note that", "Recall that", "In other words", "Hence", "In particular", "Overall", and `**Remark:**` for a side note.
9. The rules of `AGENTS.md` that do not touch the above stay: no em-dash, no semicolon, American spelling, numbers in math mode, a term defined before its use, "we" as the voice, links that resolve, no hype, no emoji.

Here is the first paragraph under these rules, as a sample:

> Time series forecasting is a crucial component of many real applications, and retail is a prime example: a retailer needs a forecast for every product in every store, often every day, as these forecasts determine how much to order. Most forecasting models learn from the history of each **series** (the daily sales of one product in one store), which works well when there are months of data. In practice, however, new series appear all the time, for instance when a product is launched, when a store opens, or when a store lists a product it never sold before. With little or no history to learn from, we face what is known as the **cold-start problem**.

Where the two disagree, the comment of the reviewer wins over `AGENTS.md` for this paper, because the rules of `AGENTS.md` are an attempt to write down his voice. These rules of its *Writing* section are not followed here:

- the baseline of short sentences with one idea each, in the active voice;
- "a concrete case of the problem" as the first element of the introduction, which gave the opening that R1 rejected;
- "Write several items as a bullet list" and "List items open with a bold lead".

`AGENTS.md` itself is not changed. The description of the pull request asks the reviewer whether it should be, because the next change to the paper would otherwise follow the old rules again.

Every claim and every number of the current paper stays, unless a table now carries it. The answers to R1 to R17 stay. A review of the new text reads it next to the three posts before the commit (section 3).

**D2. Tables.** Each table has the four origins as columns, and the number check builds every row (D5). The rows and the rule for bold are fixed here, before the tables are built for the paper.

| Table | Section | Rows | Bold |
|---|---|---|---|
| The panel | *The Dataset* | Forecast date, days since the jump, products, share of the series in five products, days below half availability, days without sales, median daily sales | None |
| The scores | *Results* | The six methods of the scores figure (`amortized`, `svi`, `svi (base prior)`, LightGBM, the two versions of Chronos-2 with cross-learning), in two blocks: the mean CRPS over the four context lengths, and the CRPS with $3$ days of context | The lowest score of an origin in each block, on the unrounded values |
| The verdicts | *Results* | `amortized` against `svi`, LightGBM, LightGBM with $3$ days of context, and the two versions of Chronos-2: the difference in percent and the verdict with the series resampled | A difference that is decided ("better" or "worse") with the series resampled and with the products resampled |
| The prior | *Prior* | `svi` against `svi (base prior)` for $3$, $7$, $14$ and $28$ days of context and their mean | As for the verdicts |
| The coverage | *Uncertainty* | Two blocks. First, the six methods: the coverage of the $90\%$ interval over all days and context lengths, with its offset from the nominal level of the method. Second, the network: the coverage for each context length with "pass" or "fail" of the check on the three parts of the horizon, the coverage on the days below half availability with $28$ days of context, and the coverage under the recorded availability | First block: the smallest absolute offset of an origin. Second block: none |
| The lift | *Counterfactuals* | The three methods with a counterfactual forecast: the median lift, the median lift below a plan of $80\%$, and the share of series with a negative lift | The lowest share of negative lifts |
| The stockout days | *Counterfactuals* | The six methods, in two blocks: the CRPS on the days below half availability under the plan, and under the recorded availability with its change in percent | The lowest score of an origin in each block |
| The cost | *Cost* | Seconds of the network and of the refit for $1$ and $200$ series, the warm fit, the simulation and training, and the two break-even counts | The faster of the network and the refit |

Three captions say what bold does not mean:

- **The scores.** Bold is the lowest score, not a decided difference. The table of the verdicts says which differences are decided.
- **The lift.** The network has no negative lift by construction: its availability factor cannot lower a forecast.
- **The verdicts.** A verdict in parentheses without bold does not hold with the products resampled.

The two checks of *Amortization* stay as two sentences: one passes and one fails, and their numbers are ranges over the context lengths. The count of the verdicts "worse" stays as one sentence. The introduction keeps its findings with at most one number each, and it points to the tables.

**D3. A figure of the demand forecast.** The figure of the lifts shows one series under the plan and at full availability for three methods. Under the plan the availability is one number per series, so the two forecasts of a series are almost parallel, and the figure does not show what the model does on a day with a stockout. The [stockout example](https://juanitorduz.github.io/numpyro_forecast/docs/examples/fresh_retail_stockout.html) shows it with two forecasts of the same days: the sales forecast under the recorded availability, which drops on the days with a stockout, and the demand forecast at an availability of $1$, which does not. We draw the same figure for the network.

- **What is missing.** `results/` holds the forecast of the network at full availability for every cold series (`counterfactual.parquet`). It holds the forecast under the recorded availability only as scores. The forecast itself is in `outputs/`, which is not committed. A figure from the tables of today can only show the plan against full availability.
- **The change.** `stage_counterfactual` gets a third scenario for the network, `recorded availability`, with the same posterior draws and the same key as the other two. It checks that this forecast equals the one that the study scored under realized availability, and stops on a mismatch. `stage_amortized` uses one key and one set of draws for both information sets, so the check must pass. The scenario is added in the body of the stage, not in `counterfactual_scenarios`, which LightGBM and Chronos-2 share: they get no new rows.
- **The runs.** The stage runs again at the four origins: first at origin $62$, then at $34$, $48$ and $76$ with `--force`, which the log records. The figure reads origin $76$ only. The other three runs keep the tables of the four origins alike. After each run we compare the rows of the two old scenarios with the committed table. They must be equal for the network, and equal within the tolerance of `check_scored` for LightGBM, which is fitted again. If they are not, we restore the table, stop and revise this plan. `counterfactual_chronos` does not run again, so the counterfactual tables come from two commits, and the paper and the `README` say so.
- **The figure.** The six example series of origin $76$ (`example_series.parquet`), which the first run fixed, in a grid of three by two panels. Each panel shows the last $14$ days of the context and the $14$ forecast days: the sales in black, the recorded availability in `C0` on the right axis as in Figure 1, the mean and the $90\%$ interval of the sales forecast under the recorded availability in `C1`, and of the demand forecast in `C2`. The context is $28$ days. The tag is `white-paper-demand`, and the figure goes before the figure of the lifts.
- **The colors.** `C1` and `C2` are the colors of `svi` and LightGBM in the figures of the scores and of the lifts. This figure has one method, so its colors separate the two forecasts, as R10 asked for the figures that do not compare methods. The caption names each color.
- **What it does not show.** The sales forecast reads the availability of the forecast days, which nobody knows at the forecast date. The caption says so. The demand is not recorded, so the gap between the two forecasts is the estimate of the model, not a measured loss.

**D4. The figure of the scores.** The four panels go from one row to a grid of two by two with shared axes (`figsize=(10, 7.5)`), and the figure takes the full width of the text, so its labels print at about $70\%$ of their size. The figure of the lifts takes the full width too.

**D5. The number check.** The check script of pull request 9 builds every table of D2 from `results/` and asserts that the paper holds each row as built. A table is then never typed by hand. The checks of the numbers that stay in the prose stay. The script is still not committed: its source and its output go in the description of the pull request.

## 3. Order of the commits

1. This plan.
2. The third scenario of `stage_counterfactual`.
3. The table of origin $62$, then those of $34$, $48$ and $76$, each origin in its own commit, with its `runs.jsonl`.
4. The notebook: the demand figure, the grid of the scores figure, the text of *Counterfactual Forecasts* that says "two scenarios" and lists the checks of the stage, and the sentences under the provenance table that count the stage runs.
5. The `README`: the commits of the counterfactual tables.
6. The paper and its PDF, after a review of the text next to the three posts and of the numbers against the tables.

## 4. What is not done

- **No change to a score.** The stage adds rows and changes none.
- **No demand forecast for LightGBM or Chronos-2.** *Counterfactuals* already compares the three methods on the lift.
- **No rewrite of the notebook prose.** S1 is a comment on the paper.
- **No change to `AGENTS.md`.** The description of the pull request asks the question.
- **No reply on the review threads.** This file holds the answers, as `review_response.md` does for the first review.

## 5. What was seen before this plan

To choose the figure of D3 we drew two drafts for the six example series of origin $76$: one from `counterfactual.parquet` (the plan against full availability) and one with the scored forecast under the recorded availability from `outputs/`. The first draft is why D3 asks for the third scenario. The series are the six example series, so no series was chosen on what the drafts show.

To choose the tables of D2 we computed the candidate tables from `results/`. The rows of each table were fixed after that, and the review of revision 1 found that the first choice of rows favored the network. Section 6 says what changed.

## 6. Review of revision 1

One adversarial review read revision 1 against the code, the tables of the four origins, the notebook, the tests and the three posts. It confirmed that the third scenario must equal the scored forecast, that a forced run is within the protocol and smaller than a new stage, and that nothing in the notebook or in the tests breaks. Its findings and what changed:

1. **Bold favored the network.** Bold on the verdicts "better" alone left the cells in which the other method wins plain, and half of those verdicts do not hold with the products resampled. Changed: bold needs a decided verdict under both ways of resampling.
2. **The rows were not fixed.** With three methods the network had the best coverage and the best score on the stockout days. With `svi` in the table it does not. Changed: the six methods of the scores figure in every table of scored results.
3. **The rules of the voice missed most of the differences.** The length of the sentences is not one of them, and "three to five sentences" per paragraph moved away from the posts. Changed: the seven differences and the rules 2, 3, 4, 5 and 7 of D1, a sample paragraph, and a review of the text next to the posts.
4. **The lowest score is not a decided difference.** Changed: the caption of the scores table.
5. **The lift of the network is non-negative by construction.** Changed: the caption of the lift table.
6. **Three rules of `AGENTS.md` were not named.** Changed: D1 names them, and the description of the pull request asks the reviewer.
7. **Four details of D3 were open.** Changed: where the scenario goes, what happens if an old row changes, the notebook text of step 4, and the caption sentence on the availability that the sales forecast reads.
8. **Ten tables were two too many.** Changed: no table of the checks of the network, and one table of the coverage with two blocks, which also holds the $16$ cases of the calibration check.
9. **The scores figure printed too small.** Changed: `figsize=(10, 7.5)`.
10. **The colors of the demand figure.** Changed: D3 names the exception.

## 7. Reviews of the result

Two adversarial reviews read the new paper before its commit: one next to the three posts, for the voice, and one against the tables of the four origins, for the numbers. Their findings and what changed:

1. **The misses on the stockout days.** The paper said since the first response that the upper end of the interval is too low on the days with a stockout. It is the other way: with $28$ days of context, $78\%$ to $100\%$ of the misses on those days are sales below the interval. Changed: the text says so, and the advice on the safety stock rests on a new last row of the coverage table, the share of the sales above the interval ($1.0\%$ to $8.7\%$, where $5\%$ is expected). This row is not in D2. The notebook said "too narrow on the days with a stockout" in three places, and now says that the intervals miss on those days.
2. **The comparison under the recorded availability.** "We get the same picture" was a judgment that the numbers do not support: the network is then never "better" than the refit. Changed.
3. **Judgments that the old paper does not hold.** "Clearly better" against LightGBM with $3$ days of context, and "we should not expect too much from a few days of data" for every parameter. Changed: both are gone.
4. **Connectives.** The first draft opened ten sentences with "Note that" and stacked "On the one hand", "However", "Hence" in *Motivation*, *Uncertainty* and *Counterfactuals*. Changed: those paragraphs are rewritten, and the six questions, the findings and the two failures of the intervals lost their list form or their bold leads.
5. **Terms.** "Panels" was used in the introduction before its definition, and the warm series had three names in *Methods*. Changed.
6. **The panel table.** The median sales are those of the warm series, and its rows count the days before the forecast date. Changed: the label and the caption.
7. **Captions.** The coverage table did not say what the nominal level is, and the table of the stockout days did not say that bold uses the unrounded values. Changed.
8. **The PDF.** A table started at the bottom of a page and printed its header twice. Changed: each table asks for the space it needs.
9. **Claims without a check.** Changed: the number check has a check for each comparative claim of the text ("mostly positive", "much smaller", "grows as the plan falls", "never falls").

Not taken: the plan says that a paragraph on a table has at most two numbers. The paragraphs on the stockout days and on the panel keep more, because their claims are ranges over the four origins that no single row holds.

## 8. Follow-up

After the second response the author asked for four more things: the prose of the notebook in the voice of the paper, a reply on every review thread, an `AGENTS.md` that holds this voice, and no page of the PDF that is mostly empty. This section is the plan for them. It reverses three items of section 4: the notebook prose, `AGENTS.md` and the replies on the threads. It is committed with the new `AGENTS.md`, before the notebook and the paper change.

**E1. `AGENTS.md` holds the voice.** The *Writing* section is rewritten from D1 and from the findings of section 7, so that the next change follows the voice of this paper. The text to match is now the paper itself, with the three posts as the source of its voice, and the paper wins where a post, a checklist of AI patterns or the `AGENTS.md` of `numpyro_forecast` disagrees with it. The rules on the rhythm, the connectives, the noun phrases, the names of the methods, the stance, the lists and the tables are new. The mechanical rules, the rules on math and the skeleton of the notebook stay. A short new section, *The white paper*, points to the check of the numbers and of the pages.

**E2. The prose of the notebook.** The $95$ markdown cells are rewritten to the rules of the new `AGENTS.md`, with the paper as the text to match. The notebook has about $16{,}000$ words of prose, and $122$ of its $150$ list items have a bold lead. A cell that already follows the rules stays as it is.

These things do not change: the code cells, the cell markers with their tags and their order, the headings, the links, the display formulas and the symbols, the quoted passages, the names in backticks, the wording of the claims C1 to C5, every claim with its direction and the strength of its hedge, and every number. There are two exceptions. A number may leave the prose when the output of the code cell next to it shows it, and the check lists each one. The introduction gets the opening of the paper, from the general problem to the concrete case, which adds sentences and no result.

The work has four steps:

1. A term sheet fixes one name per thing before any cell changes: the network and the refit in prose, `amortized` and `svi` for a row or a legend entry, "realized availability" for the information set (the headings and the outputs use it), "the jump" of 2024-04-27, "$3$ days of context" in prose and $k$ in formulas, "the data is".
2. One part is rewritten first, *Paired Comparisons* to *The Worse Verdicts*, as the example of the voice in a notebook.
3. The other parts are cut at cell markers, never inside a cell, and *Results on Cold Series* is cut at its `###` headings. Each rewrite starts from `AGENTS.md`, the term sheet and the example part.
4. The parts are put together and checked.

The checks are these. The lines outside the markdown cells are equal, the list of cell markers is equal, and every line of a markdown cell starts with `#`. For every markdown cell the digit strings, the formulas, the links and the names in backticks of the old and the new text are compared, and each difference is read against the output of the cell. A cell that lost more than a third of its words is read sentence by sentence. Over the whole notebook we count the exclamation marks and each capped phrase of `AGENTS.md`. The notebook is executed. Two adversarial reviews read the result, as for the paper: one reads the cells of *Results on Cold Series*, *Cost* and *Claims* against their outputs, for a claim or a direction that changed, and one reads the whole notebook in order next to the paper, for the voice.

**E3. No page that is mostly empty.** A pandoc table is a `longtable`, which cannot float: when it does not fit on a page it moves to the next one and leaves the rest empty (up to $54\%$ of a page in the last PDF). Every table becomes a LaTeX `tabular` inside a `#tbl-` div, which Quarto puts into a float, and the figures float too. The number check builds the lines of each `tabular`, as it built the rows before. The check is the largest blank gap of every page of the render: at most a quarter of the text height, except on the last page.

**E4. The review threads.** Each of the $18$ threads of the two reviews gets one reply of one to three sentences, written to the *Writing* rules, and is then resolved. The reply answers every comment of the thread, and a question gets its answer first. It names the section of the paper and the commit that hold the change, as $15$ of the threads no longer point to a line. The replies are posted from the author's account after the last commit is pushed, so each one says that the agent wrote it.

**E5. The number check is committed.** It builds the eight tables of the paper, so it cannot live in the description of a pull request any longer, where it also no longer fits. It becomes `docs/white_paper/v1/check_numbers.py`, with the check of the pages behind `--pages`.

The commits are in this order: this plan with `AGENTS.md`, the number check, the notebook, the paper with its PDF.

Not done: the prose of the `README` keeps its voice.

## 9. Review of the follow-up plan

One adversarial review read the first draft of section 8 and of the new `AGENTS.md`. It rewrote two cells of the notebook by the new rules alone and compared them with the paper. Its findings and what changed:

1. **The rhythm rule rebuilt the stack of connectives.** "About half of the sentences open with a connective" is above the paper, and "vary the connectives" allows six different ones in eight sentences. Changed: at most two per paragraph, each one doing its job, and a cap on six phrases per section.
2. **Findings were paragraphs in one rule and lists in another.** Changed: the rule says which is which, and what happens to a bold lead that is removed.
3. **The rules on numbers contradicted each other.** Changed: the prose reads a table and does not recite it, a sentence holds at most two results, and a small count stays a word.
4. **E2 could not catch a flipped claim and had no guard against drift between the parts.** Changed: the term sheet, the example part, the wider list of what does not change, the wider checks, and two reviews in place of one.
5. **The pointer to the standard was weak.** Changed: the paper is the text to match, and it wins over a post, a checklist and the upstream `AGENTS.md`.
6. **The stance rule handed out stock phrases.** Changed: a judgment needs its number first, and a rewrite adds none.
7. **The table rule could not be followed in the notebook.** Changed: bold and the layout by origin are for the paper and the `README`.
8. **The draft added twenty bold leads.** Changed: the bullets of *Writing* are plain.
9. **A method had no name for prose.** Changed: the network and the refit in a sentence, the labels in backticks for a row or a legend entry.
10. **The white paper section pointed to a script that was not there.** Changed: E5.

Not taken: a separate review of the example part before the other parts start. The two reviews of the result read every part.
