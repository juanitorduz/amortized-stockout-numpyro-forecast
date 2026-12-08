# Plan: response to the review of pull request 1

Status: revision 2, after two adversarial reviews of draft 1 (statistics and protocol, engineering). Section 6 lists every finding and what changed. Section 7 lists the findings of the review of the code, which was made before the code was frozen. Written on 2026-11-11, after the review of commit `cc27915` and before any code change or rerun. It is committed before the code, and the code before the reruns, so that the order is in the history.

## 1. What the review says and what holds

The review has 22 threads (T1 to T22, in the order of the pull request). Every statement of fact in them was checked against the code, `results/` and `outputs/`. All 22 hold. One proposed fix (T1) was measured at the development origin and makes the benchmark worse; it is added as a second variant instead of replacing the first.

| Thread | Claim | Check | Holds |
|---|---|---|---|
| T1 | Cross-learning Chronos-2 gets the inputs of the last training day repeated as the future inputs of the 800 warm series | `chronos_quantiles`; the mismatch shares reproduce (holiday flag 0.36 and 0.29, availability 0.84 and 0.81) | yes |
| T2 | The 90% interval starts at zero in 19% to 47% of the amortized cells; C5 at k = 28 is 0.851 against 0.85 | recomputed from `outputs/origin_76/forecasts/amortized.parquet`: 47%, 32%, 23%, 19%; coverage on two-sided cells 0.825; per network 850, 859, 853, 847, 848 of 1,000 | yes |
| T3 | The intervals of three of four C4 comparisons do not overlap between the two origins | `comparisons.parquet` of both origins | yes |
| T4 | The plan, "run once" and the order of the verdict rule are not in the git history | `git log --all --diff-filter=A`; the plan lived in the agent session | yes |
| T5 | `test_the_verdicts_follow_the_rule_on_the_stored_intervals` restates the rule in the pre-gate order | read | yes |
| T6 | Simulation and training are paid per forecast origin | `prior_k` and the simulated contexts are tied to the origin | yes |
| T7 | `stream` gives the same keys at both origins | compared four jobs | yes |
| T8 | The notebook leaves out the development origin under realized availability, six `worse` verdicts, and C5 and the product sensitivity under realized availability | `comparisons.parquet`, `scores_horizon.parquet` | yes |
| T9 to T11 | Four mutations pass the fast tests | reproduced through a pytest plugin: slope damping dropped, mean of cluster means, 90% level, `PLAN_WINDOW` ignored by the LightGBM rows | yes |
| T12, T13, T20 | The pipeline fixture skips three branches of `score`; the leak test skips Chronos-2, the availability of the forecast days and the cold rows before the context; `score` accepts a missing stage record | read | yes |
| T14 to T16 | LightGBM runs on defaults and its quantiles are sorted; training rows of the last 13 days have missing leads; a statsforecast model with one missing value is dropped without a trace | read | yes |
| T17, T18, T21 | `scipy>=1.14` admits a version without `rng=`; `numpyro_forecast` floats on `main`; `-m "not slow"` selects the network test; one docstring and one literal describe the old plan window | checked | yes |
| T19 | The base dynamics were chosen before the tables the notebook shows; two sentences have no table; "every choice at the development origin" contradicts limitation 3 | git history, stage records | yes |
| T22 | Figures show the weaker Chronos-2 variant; C5 at k = 28 is below the band for two of five networks; five sentences generalize from one origin; four convention nits | recomputed | yes |

## 2. Decisions

**D1. Four forecast origins (T3).** Origins 34 and 48 are added to 62 and 76. The four forecast windows (days 34 to 47, 48 to 61, 62 to 75, 76 to 89) do not overlap. All four use 5 networks and 3 SVI seeds; the development origin also runs the fitted dynamics.
- **What the new origins are.** They have never been scored. They are backtests, not held-out windows: their forecast days were training data of the development fit and of the panel selection of the two later origins, and every design choice was made on fits that used them.
- **The launch step.** `post_launch` switches on for the whole panel on day 30 (mean sales 4.8 before, 7.5 after). No more than two non-overlapping windows exist whose 28-day contexts are all after the launch (origins 58 to 76). At origin 34 the training window has 4 post-launch days, all 14 forecast days are post-launch, and every context of 7 days or more contains the step. At origin 48 the 28-day context does. A method that reads `post_launch` (amortized, svi, LightGBM, Chronos-2 with covariates) has an advantage there over one that does not (the local models, plain Chronos-2), for a reason that is not the cold start. `panel.json` stores the number of post-launch days of the training window, and every table that compares origins marks the contexts that contain the step. Origin 34 stays in the rule of D3: leaving it out could only make a statement easier to pass.
- **Cold samples.** Each origin ranks its own top 1,000 series and draws its own 200 cold series (36 are shared between origins 62 and 76). The origins differ in their window and in their cold sample. The notebook gives the shared counts.
- **Gates.** The gates of the first plan (calibration error of the network below 0.05 on simulations, validation loss within 2% of the training loss) and the diagnostics of the simulation gap (summary space, negative simulated sales) are computed and reported at every origin. A failing gate is reported. Nothing is tuned to pass it.
- **Full history.** The full-history rows use 34, 48, 62 and 76 days. The table states the length, and these rows are not read across origins.

**D2. Status of each origin.** Origin 62 is the development origin. Origin 76 was the final origin of the first run (code `4278188`, tables in commit `474eac7`). It is run a second time here, after a review that had seen its results, so it is no longer "run once". The complete tables of the first run of origins 62 and 76 are copied to `results/first_run/` before any rerun, and the notebook shows both runs side by side.

**D3. Reading across origins.** The verdict rule stays as it is and is applied per origin, information set and cluster.
- A statement without an origin is made only when the verdict has the same class (better, not worse, worse, undecided) at all four origins. A non-inferiority statement such as C1 needs "better" or "not worse" at every origin, and the text says which. Otherwise the four results are given.
- Next to the four intervals the tables give the four point estimates and their range. No interval is pooled over origins. The four results share series and training days, so their spread is a lower bound on the variation between windows.
- Every claim sentence names its information set. The claims C1 to C5 keep their wording. They were fixed for origin 76 under planned availability; their evaluation at the other origins and under realized availability is an extension made after the review, and so are the fourth Chronos-2 variant and the product-level reading of C3.
- No correction for multiplicity is applied. There are about 900 verdicts (four origins, two information sets, five context subsets, two clusters). They are read one comparison at a time, and the rule above is the only aggregation.

**D4. C5 and the clipped intervals (T2, T22).** C5 is reported as it was stated, for both information sets. Next to it, per origin, context length and third of the horizon, the notebook gives:
- the share of cells whose 5% quantile is zero, and the nominal coverage that follows from it, `0.90 + 0.05 * share`;
- the coverage on the cells with a positive 5% quantile;
- the share of sales below the 5% quantile, against `0.05 * (1 - share)`, and above the 95% quantile, against 0.05;
- the coverage of each single network, and how many networks are inside the band;
- the same counts by availability stratum (in stock, partial, below half), where the first run has the largest calibration failure of the study (coverage 0.25 to 0.78 on days below half availability under planned availability);
- for every method of the calibration figure, the clipped share next to its coverage.
These additions are post hoc and are labeled so. Under realized availability C5 fails at every context length in the first run. It is reported as a failure, with the note that the recorded availability is partly an outcome of the sales.

**D5. Changes to benchmarks.**
- **Correctness fixes are adopted whatever they do to the score, and their measured effect is reported.** T15: the leads of the LightGBM training rows are built over the inputs of the forecast days of the warm series (their sales are null there), so no training row has a missing lead. This is the rule "train on what is served" of `AGENTS.md`. Measured on the first-run panel of origin 62 before the freeze, the fix lowers the score of LightGBM from 1.332 to 1.324 under planned availability (mean over k of 3 to 28) and from 1.129 to 1.118 under realized availability. LightGBM and its panel are deterministic, so the first run is the comparison at origins 62 and 76.
- **Optional variants are added as rows at every origin.** T1: measured at the development origin on the first-run panel, warm futures built like the cold ones score 1.489 against 1.439 for the repeated inputs under planned availability (mean over k of 3 to 28) and 1.507 against 1.445 under realized availability. Both variants are stored at every origin, named by what their warm futures are: `Chronos-2 + covariates + cross-learning, last inputs repeated` and `Chronos-2 + covariates + cross-learning, inputs ahead`. Tables and C4 list both. The README shows the one with the lower primary endpoint at the development origin of this run and says so. `chronos.json` stores, per origin and information set, the share of warm forecast cells in which the repeated input differs from the input ahead.

**D6. Random numbers (T7).** `stream` folds the origin in, and the integer seeds of Keras and BayesFlow (network initialization, training order, posterior draws) are derived from `stream` keys. After this, every simulation, SVI run, network and posterior draw has its own random numbers per origin, treatment, context length and seed. Two seeds stay fixed and are named as such: the LightGBM seed (the fit is deterministic given the data) and the seed of the paired bootstrap (the same resample indices at every origin).

**D7. Protocol in the history (T4, T19, T20).**
- `docs/plan.md`: the plan of the study as it stood when the first code was committed (revision 3, 2026-11-10 19:21 UTC), recovered from the agent session log, with a note that the log is not in the repository and git cannot confirm the date. `docs/review_response.md`: this plan.
- `scripts/run.py` appends one line per completed stage run (UTC time, commit, seconds, forced) to `results/origin_<n>/runs.jsonl`. At an origin other than the development origin, a stage that already has a line there is refused unless `--force` is given. The log is the marker, so a crashed stage can be run again and a completed one cannot. The first runs of origins 62 and 76 are added to the logs from the stage records still on disk, marked as backfilled.
- `score` requires a record of every other stage and refuses a forecast file that no stage wrote (an explicit map from stage to file).
- No run identifier is added. Every stage is seeded, so a stage run again at the same commit and configuration gives the same output, and the provenance check already refuses another commit or configuration.
- Order of the commits of this round: plans and first-run tables; code and tests; tables of the development origin; tables of origin 34; of origin 48; of origin 76; notebook and README.
- The dynamics choice is not reopened: the three other origins run the base dynamics only. The rerun of the development origin is read and committed before the next origin starts, and the notebook reports what it shows, whichever treatment is ahead.
- If a stage fails for a technical reason after the freeze, the fix is recorded in the notebook and every origin is run again at the new commit.

**D8. Nothing is added to the method under test.** The model, the prior, the network and its training are unchanged. A network trained over a range of origins (T6) is not built; the notebook states the per-origin cost and that the study has no evidence on a network reused across origins.

## 3. Changes

### Package
- `src/benchmarks.py`
  - `chronos_quantiles(..., train=None, train_ahead=None)`: with `train_ahead` the warm futures are that frame (same series as `train`, checked with `_check_ahead`); without it the last inputs are repeated. The two methods carry the names of D5.
  - `lightgbm_rows(train, ahead, *, k, information)`: the training rows as a function of its own, so that the plan window can be tested without a fit. Leads are built on the training rows followed by `ahead` (the inputs of the forecast days of the same series, with null sales) and the rows are cut at the origin afterwards. mlforecast drops a row whose target is null, so no sales of the forecast days can enter. `fit_lightgbm(train, ahead, ...)` uses it.
  - `lightgbm_crossed_share(model, context, ahead)`: the share of forecast rows whose 19 quantiles are not in ascending order before they are sorted (T14).
  - `statsforecast_quantiles` raises, naming the model, when a model of the fixed set returns a missing value or a zero-width interval on every row (T16).
  - Docstrings: defaults of LightGBM, 266 models per fit, no inputs of the context days, sorted quantiles (T14).
- `src/evaluation.py`: `score_forecasts` adds `below` (sales under the 5% quantile), `above` (sales over the 95% quantile), `lower_at_zero` (5% quantile equal to zero) and `zero_width` (5% and 95% quantiles equal).
- `src/data.py`: docstring of `Information` (T21).
- `pyproject.toml`: `scipy>=1.15`; `numpyro_forecast` pinned to the commit of the lock file (`eba8bcc`); the `network` marker leaves `addopts` (T17, T18).

### Pipeline (`scripts/run.py`, `Makefile`)
- `CONFIGS` for origins 34, 48, 62, 76 (5 networks, 3 SVI seeds each); `Config.development`. The docstring of `CONFIGS` quotes no number.
- `stream` folds the origin in; `integer_seed(key)` gives Keras and BayesFlow their seeds.
- `warm_inputs_ahead(study, cfg, information)`: the inputs of the forecast days of the warm series, built with `inputs_ahead` over their last `PLAN_WINDOW` days; used by `stage_chronos` and `stage_lightgbm`. `PLAN_WINDOW` replaces the literal 7 in `load_study`.
- `stage_panel` adds to `panel.json`: post-launch days of the training window, number of products among the cold series and the share of the cold series in the five largest of them.
- `stage_train` stores the training seconds of every network (one alone, the others sharing the machine).
- `stage_chronos` stores both cross-learning variants and writes `batch_size` and the mismatch shares to `chronos.json`. `stage_lightgbm` writes `lightgbm.json` (the crossed share per fit, the training days per series and how many of them have a full rolling window).
- `stage_score` writes `scores_tails.parquet` (run, third of the horizon, stratum, `lower_at_zero`: cells, covered, below, above, zero width). The other tables keep their layout.
- `run_stage` (stage, record, log, guard), `--force`, `stage_seconds` with the two refusals of D7.
- `make study ORIGIN=<n> [FORCE=1]`.

### Tests
- `tests/conftest.py`: network tests run only with `--network`; the real Chronos-2 test moves to `tests/test_benchmarks_network.py`, away from the LightGBM tests. `AGENTS.md` records this exception to "one test file per module" (T18).
- `tests/test_evaluation.py`: four clusters with sums (+3, +3, +3, -9) and counts (1, 1, 1, 9), where the interval of the mean of sums contains negative values and the one of a mean of cluster means does not; the interval width of 400 independent differences within 10% of `2 * 1.96 * sd / 20`; the four new columns on rows computed by hand (T9, T2).
- `tests/test_model.py`: the slope path with damping 0.5 and a tiny slope scale equals `0.5 ** (1..T)` (T10).
- `tests/test_benchmarks.py`: for a planned fit at k = 28, the availability leads of `lightgbm_rows` equal the mean of the 7 days before each row, computed by hand, and no row has a null lead (T11, T15); the warm futures reach the Chronos-2 call, and are rejected when they hold sales or miss a series (T1); a model with a missing value or without width raises, which replaces the test that expected it to be dropped (T16); the crossed share on a hand-made frame (T14).
- `tests/test_run.py` (unit tests and one full run of the small study)
  - every stage runs through `run_stage`, Chronos-2 through a stub whose output depends on its inputs;
  - fixture: `split_seed=0` with 4 cold series gives two products with 3 and 1 series (asserted); both dynamics, two network seeds and two SVI seeds, a horizon of 11 days (T12);
  - `comparisons` has both clusters and one difference equals the one recomputed from `scores_series.parquet`; `horizon_tercile` on days 0 to 13; `loss_change` on a hand-made loss (T12);
  - the verdict column equals `verdict` applied to each row (T5);
  - `stream` and the network seeds: jobs that differ only in the stage or only in the origin get different keys and seeds (T7);
  - `score` raises and writes no table when a stage record is missing or a forecast file has no stage; `current_commit` marks a changed file in a temporary git repository (T20);
  - at an origin that is not the development origin, a stage with a line in the log is refused without `--force`; the log gets one line per run (T4).
- `tests/test_run_leaks.py` (its own file, so that xdist runs it beside the other): a baseline and two scrambled runs of the forecast stages with one treatment and one seed. (a) The sales of the forecast days scrambled in the raw frame: no stored forecast changes. (b) Sales and stock status of the forecast days scrambled in the raw frame, and the cold rows before the longest context scrambled in the panel: no `planned` forecast from a context of 3 or 7 days changes; the `realized` forecasts of the methods that read the availability change, and so do the full-history forecasts (T13).
- After the tests are written, the four mutations of the review are applied again. Each must fail a test.
- What stays a smoke test: the stages behind `recovery`, `simulated_*`, `summary_space`, `timings` and `prior` are run by the pipeline test, and their tables are not checked against hand-computed values. The pull request text says so.

### Notebook, README, AGENTS.md, pull request text
- Four origins: scores, verdicts and claims per origin for both information sets and both clusters, with per-k rows for C4; a table of every `worse` verdict; the rule of D3; the contexts that contain the launch step marked (T3, T8).
- The unfavorable results by name: LightGBM has the lowest primary endpoint at the development origin under both information sets; C1 is `worse` at k = 3 under realized availability at origin 76 in the first run; C3 is not "better" for every model when products are resampled; C5 under realized availability; coverage on the days below half availability. Whatever the rerun gives for each is reported in a sentence, not only in a table.
- The detailed figures stay at origin 76 and say so. The Chronos-2 line in the calibration, stockout and example figures is the cross-learning variant of the README (T22).
- C5 with the additions of D4 (T2, T22).
- Cost, per forecast origin, in the figure, the text and the README: simulation, training of one network alone, their sum, the warm fit (needed by both routes), the refit for one series and for 200 with its fixed cost, the network for one and for 200, the break-even as series per origin for both batch sizes, the training seconds of all networks. The text says that the score is the mean over five networks while the break-even counts one, that the refit time is an upper bound for a refit tuned for speed, and that a daily origin pays the cost daily (T6).
- Methods: what the warm futures of the two cross-learning variants are, with the mismatch shares; that the warm plan is a 7-day mean while a cold series with 3 days has a 3-day mean; LightGBM defaults, 266 models per fit, no tuning, no inputs of the context days, sorted quantiles with the crossed share; the share of zero-width rows of the local models next to C3 (T1, T14, T16).
- Protocol: an interval is conditional on its window and its cold sample; the history of the dynamics choice as it happened (chosen on tables that were not stored; the stored rerun of the first run kept the base treatment ahead on the primary endpoint, with a first-third coverage of 95.1%, just outside the band the configuration gave as its reason, which went unnoticed; the final origin started 29 seconds after that rerun ended); the two runs of origins 62 and 76 side by side; the SVI initialization named as the exception to "every choice at the development origin"; the two sentences without a table removed (T3, T19).
- Sentences that hold at one origin are scoped to it or dropped (T22).
- Conventions: blank lines around nested loops, `load` defined where it is first used, a markdown cell between outputs, means computed before rounding (T22).
- `README.md`: the results of four origins side by side; no "final origin, run once"; the reproduce block with the four origins and `FORCE`; the sentence on what the notebook reports made true; the commit of the results.
- `AGENTS.md`: the order of commits of D7, the run log and `--force`, the two kinds of benchmark change of D5, the network flag and its test file.
- The pull request description is rewritten from the new tables.

## 4. Runs

1. Done before the freeze, at no cost to the protocol: (a) the Chronos-2 and LightGBM measurements of D5 at the development origin; (b) a dry run of all twelve stages at origins 34 and 48 with the real panel, contexts and horizon and with few optimization steps, in a scratch directory outside the repository. Every stage ran, and every local model forecast all 200 cold series at every context length. No score was read and the directories were deleted.
2. Before the freeze: copy the first-run tables; implement; check in a throwaway script that the new `score_forecasts` reproduces the committed `crps` of the first-run forecasts; repeat the dry run with the new code at all four origins; apply the four mutations.
3. Commit the code. From here the code does not change.
4. `make study ORIGIN=62` (the development origin needs no `--force`); read the tables; commit them.
5. `make study ORIGIN=34`, commit; `ORIGIN=48`, commit; `ORIGIN=76 FORCE=1`, commit.
6. Write the notebook prose from the executed outputs, execute it, write the README and the pull request text from the same tables.

About 5 hours of computation on this machine: about 85 minutes for the development origin (two treatments with five networks each), about 65 for each of the others, about 20 for the dry runs.

## 5. Risks

- A stage fails at a new origin after the freeze. Mitigation: the dry runs of steps 1 and 2. If it still happens: D7, last bullet.
- The pipeline tests get slower (a larger fixture, three runs of the forecast stages). They are split over two files, which xdist runs side by side.
- Result files must stay under the 500 KB hook. The largest is `forecast_examples.parquet` (307 KB, about 335 KB with one more method).
- The notebook grows. Tables over four origins replace repeated figures where a table is enough.

## 6. Adversarial review of draft 1 and resolutions

Statistics and protocol (`PlanReviewStats2`):

| Id | Finding | Resolution |
|---|---|---|
| 1, 13 | The LightGBM lead fix was conditional on its score at the one origin where the defect is smallest; the rule suspended "train on what is served" | D5 split in two: correctness fixes are adopted whatever the score, optional variants become rows |
| 2 | Origin 34 is a launch-step window, and no set of four origins avoids one | D1 states it, `panel.json` stores the post-launch days, tables mark the contexts with the step. Not adopted: leaving origin 34 out of the rule of D3, which could only make statements easier |
| 3 | The band of C5 was not corrected for the clipped cells, and the coverage on two-sided cells was missing | D4: nominal coverage `0.90 + 0.05 * share` and the coverage on cells with a positive 5% quantile |
| 4 | C1 and C5 were worded without an information set while both fail under realized availability | D3 and D4: every claim sentence names its information set; realized failures are reported as failures |
| 5 | Three unfavorable results in the stored tables were in no sentence: coverage by availability stratum, C3 with products resampled, LightGBM lowest at the development origin | Section 3, notebook: named one by one; `scores_tails.parquet` carries the stratum |
| 6 | The dry run could not run as described | It was run from a scratch directory with the real panel and a patched commit lookup (section 4, step 1) and is repeated with the new code |
| 7 | Only the first-run comparisons were kept, and nothing separated the code change from the new keys | D2: the complete first-run tables of both origins; a check that the new score function reproduces the committed scores |
| 8 | "Same direction" was undefined for a four-value rule, and the windows are not independent | D3: same verdict class, non-inferiority spelled out, point estimates with their range, the spread named a lower bound |
| 9 | "Never scored" read as held out | D1: backtests, not held-out windows |
| 10 | The development origin had fewer seeds than the others | D1: 5 networks and 3 SVI seeds everywhere |
| 11 | The full-history rows are not comparable across origins | D1 |
| 12 | The gates of the first plan were not restated for the new origins | D1 |
| 14 | The headline Chronos-2 row kept made-up warm futures without saying so | D5: both variants named by their warm futures, mismatch shares stored, both labeled extensions of C4 |
| 15 | Not every cost number had a stored source | Section 3: training seconds of every network stored; the list of numbers the text must carry |
| 16 | The planned wording of the dynamics history claimed a check the timeline does not support | Section 3, protocol bullet |
| 17 | Per-network coverage and the clipped share per method were missing | D4 |
| 18 to 24 | Zero-width rows per model, the crossed share of LightGBM, the product cluster structure, README protocol sentences, multiplicity, stratum in the tails table, what stays a smoke test | `zero_width` column; `lightgbm_crossed_share`; `panel.json`; README bullet; D3; `scores_tails.parquet`; section 3, tests |

Engineering (`PlanReviewEng2`):

| Id | Finding | Resolution |
|---|---|---|
| B1 | The Keras and BayesFlow seeds ignored the origin, so "every random number changes" was false | D6: seeds derived from `stream` keys; the two fixed seeds named |
| B2 | The rerun of origin 62 would have destroyed its first-run tables | D2: both first runs copied in full before any rerun |
| B3 | The new gate of `score` would have failed the fixture, and no map from stage to forecast file existed | D7 and section 3: explicit map; the fixture runs every stage through `run_stage` |
| B4 | The planned bootstrap test could not fail under the mutation | Section 3: four clusters of unequal size |
| M1 | The raise of T16 breaks an existing test and does not count degenerate rows per series | The test is replaced; `zero_width` is stored per method, origin and context length; the error names the model |
| M2, m10 | Dry run and budget | Section 4 |
| M3 | The origins differ in their cold sample, not only in their window | D1 |
| M4 | Contexts that straddle the launch favor the methods that read the launch indicator | D1 |
| M5 | The LightGBM fix could have been rejected, leaving a documented skew | D5: adopted whatever the score |
| M6 | `warm_ahead` collided with `Study.warm_ahead` | `warm_inputs_ahead` |
| M7 | `config.json` was the wrong marker; three origins in one commit | D7: the log is the marker, per stage; one commit per origin. Not adopted: a run identifier (see D7) |
| M8 | The test cost landed on one xdist worker | The leak runs get their own file |
| M9 | No lever for two products of unequal size | `split_seed=0` with 4 cold series, asserted |
| m1 to m9 | Row sets of the leak run, the null target of the appended rows, the 3-day against 7-day plan, stored source of the training time, the test-file exception, a deterministic test for the plan window, the full history at origin 34, the extra configuration key, the two fixed seeds | Section 3 (tests, package, notebook), D1, D6 |

## 7. Adversarial review of the code and resolutions

Two reviews read the changes before the commit that freezes the code. Neither found a leak or a blocker. Between them they applied 16 mutations to the new code, on top of the four of the pull request review, and one survived (the crossed share, below).

| Finding | Resolution |
|---|---|
| The pipeline fixtures called the real `current_commit`, so a commit made while the tests ran failed them | The fixtures patch it again; `test_the_commit_is_marked_when_the_code_differs_from_it` tests the real function on a temporary repository |
| The test of `stream` passed when the stage name was ignored | Jobs of equal length that differ only in the stage were added |
| Nothing tested that a failed stage leaves no log line | `test_a_stage_that_failed_is_not_logged_and_runs_again_without_force` |
| `-dirty` was one name for every state of uncommitted code, and the commit was read only before a stage ran | The mark carries a hash of the changes, and `run_stage` refuses to record a stage when the code changed while it ran |
| `stage_score` could stop halfway and leave new tables under an old `config.json` | `config.json` is removed first and written last |
| `make study FORCE=0` forced; `make study` cannot resume after a failure | `FORCE=0` no longer forces; `AGENTS.md` says how to run the remaining stages |
| The keys of `STAGE_FORECASTS` were not read | `write_forecasts` takes the stage and looks its file up |
| `lightgbm.json` lacked the size of the training set, which is small at origin 34, where 6 of the 27 training days of a series have the full 28-day rolling window | The training days per series and those with a full window are stored and shown in the notebook |
| The new error of `statsforecast_quantiles` could stop `stage_warm` after its 60,000-step fit, and its message did not say which condition fired | The local models run before the fit; one message per condition, each with a test |
| `lightgbm_crossed_share` passed its test with `>=` in place of `>` | The test has a row with two equal quantiles |
| The test of the tails table did not need the thirds of the horizon or the strata | It asserts both |
| A tautological assertion on `warm_inputs_ahead`; an assertion that a setting is forwarded | Removed |
| `lightgbm_rows` did not check that `train` ends before `ahead` starts | It raises, with a test |
| Docstrings: a 7 in place of `PLAN_WINDOW`, a wrong "Raises" section, a guard credited to mlforecast | Corrected |

Not adopted: a single prediction pass in `stage_lightgbm` for the forecast and the crossed share (the second pass costs seconds), and dropping the record of the `score` stage (every stage keeps the same record).

## 8. What was done

The plan was executed in the order of D7. The commits: plans and first-run tables (`e954a45`), code (`35946d7`), tables of origin 62 (`b39c9a0`), of origin 34 (`2c7c242`), of origin 48 (`d9516e3`), of origin 76 (`fe75330`), then the notebook and the README.

- The code did not change after `35946d7`. No stage failed, and no origin was run more often than planned: 62 and 76 a second time, 34 and 48 once. `results/origin_<n>/runs.jsonl` has every stage run.
- During the `train` stage of origin 48 the laptop slept for 189 seconds on a low battery. The stage went on afterwards. Its timer does not count the sleep, and the network that is timed alone had finished before.
- One departure from D5: the README does not pick one cross-learning version of Chronos-2. It shows both, because neither is ahead at all four origins. The figures of the detail origin show the one with the lower primary endpoint at the development origin.
- The test job in CI takes 11 to 17 minutes where it took 6 to 9. The larger pipeline fixture and the three leak runs cost that.

What the four origins show is in the notebook. In one paragraph: the claim about the refit (C1) holds at every origin; against LightGBM and against Chronos-2 with covariates the verdict changes between origins; origin 34, the window after the launch step, is where the method does worst; and the coverage claim (C5) holds in 5 of 16 combinations of origin and context length, one fewer than the first run suggested, because the cell that was inside the band by 0.1 points at origin 76 fell below it with new random numbers.
