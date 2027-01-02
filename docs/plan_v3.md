# Plan of version 3: the top 15,000 series, with the stages spread over containers (revision 2, 2027-01-02)

**Where this file comes from.** This is the plan of version $3$ of the study, written before any result at the new size. It branches from version $2$ ([pull request 19](https://github.com/juanitorduz/amortized-stockout-numpyro-forecast/pull/19), [`docs/plan_v2.md`](plan_v2.md)), and it applies the four steps that a [comment of that pull request](https://github.com/juanitorduz/amortized-stockout-numpyro-forecast/pull/19#issuecomment-8298975437) recommends to make the run faster within the budget. Revision $2$ follows two adversarial reviews of revision $1$, one of the engineering and the cost and one of the statistics. Section 13 lists every finding and what changed.

**What it fixes.** Section 3 has what stays from version $2$. Section 4 has the panel. Section 5 has the new launcher, which is the one change of the code that matters. Section 7 has the run protocol and its gates, and section 8 the cost limit. Section 9 has the comparison with version $2$.

**Amendment of 2027-01-02, after the review of the code and before any run on Modal.** One review read the code against this plan (the second review of section 11). It asked not to run the launcher as it was, and these changes followed. None touches a claim, a gate or the comparison:

- **The driver stops a stage whenever its wait ends with an error (section 5).** The wait caught only its own timeout. When Modal left a call without an answer, the driver gave the stage up while its container ran on without being counted. Now it waits and asks again, up to $10$ times in a row, and it cancels the stage before it raises any error. A cancellation that gets no answer is tried again, and printed if it fails.
- **A driver that Modal starts again runs nothing.** Modal also starts a function again after a crash of its container, which the non-preemptible driver does not prevent. Its count of the cost would start at zero. The driver therefore marks its launch on the Volume, and refuses a launch that is marked.
- **The file of a stage holds the line of its own stage,** and not the last line of the run log, which another container may have written.
- **What the budget does not count (section 8).** The driver itself (about $0.10$ USD per hour, as a non-preemptible container costs three times the rate), the build of the image, and up to $30$ seconds per stage between two readings of the cost. The margin of section 8 covers them.
- **A risk we accept.** `lightgbm` fits its models in the CPU container, and `counterfactual` fits one of them again in the GPU container and checks its forecast against the stored one, within $10^{-3}$. In version $2$ both ran on one kind of machine. The fit has a fixed seed and a fixed number of threads, so we expect the same forecast. The rehearsal of step 2 compares the two forecasts at the four origins. If the check fails at origin $62$, the fix is a change of the code, and origin $62$ runs again.

**Amendment of 2027-01-02, after the first rehearsals on Modal (step 2).** The rehearsal of origin $62$ passed its $14$ stages in $17$ minutes, against $27$ minutes for the sum of its stage times. The driver counted $1.63$ USD and the bill was $1.08$ USD. LightGBM gave the same forecast, bit for bit, in the CPU container and in the GPU container. The rehearsals of the three other origins, started together, found two faults, and the launcher changed before any run on the $15{,}000$ series:

- **A run log with a torn line (section 5).** The plan assumed that a file that two containers write keeps the last write. On a Volume of version $2$ the run log came back with a line cut in the middle, and the stages that read it failed. Origin $62$ did not see it, as a stage reads the log only at an origin where it runs once. Now no container writes the run log: a stage writes its line to the file of its stage (`STAGE_LOG` in `scripts/run.py`), and the driver alone writes the log from these files, before the first stage and after the last one. The driver also writes the marker of the project root, which every container wrote before.
- **More than 10 GPUs at once (sections 5 and 7).** The plan of the Modal workspace allows $10$ GPUs, and the three rehearsals together asked for more, so Modal made stages wait and sent a warning. A launch now runs at most $3$ GPU containers at once, so three origins use $9$. A stage that finds no free container waits, and the budget counts the wait. Step 6 stays as planned: the three origins together.
- **The check of the paper of version 2** read the settings of the container from `scripts/names.py`, which version $3$ changed. It now reads them at the commit that ran version $2$.

The three rehearsals run again from empty folders with the new launcher, with a budget of $2.5$ USD each, as the count of the first one was close to $2$. Origin $62$ does not, as it runs the same code on a path that skips the reading of the log. The rehearsal whose local process we stopped ended on its own, and its driver wrote a run log with a line for each of the $12$ stages that had passed. The first rehearsals cost $3.3$ USD. With them, the launches of version $3$ add up to at most $57$ USD in place of $54$, and the study to $70$ USD.

**Amendment of 2027-01-02, after the rebase onto `main`.** Pull request 19 was merged into `main` as one commit while step 3 ran, and this branch was rebased onto it. A rebase gives every commit a new name: the commit of the code, `7c291e1` when step 3 started, is now `d282196`. The files are the same: `src/` and `scripts/` have the same git tree in both commits (`626ad36` and `5a24a4e`), and `pyproject.toml` and `uv.lock` the same content. `score` refuses stages that name two commits, so every stage of version $3$ records `7c291e1`, the name the first stages recorded, and the later launches pass it to the launcher (`STUDY_COMMIT`). The second rehearsals of the origins $34$, $48$ and $76$ passed their $14$ stages with the launcher as it is now, and LightGBM gave the same forecast bit for bit in both containers at the four origins.

**Amendment of 2027-01-02, after the tables of origin 62 and their review (steps 3 to 5), before the other origins run.** Origin $62$ is the development origin, where the rules for reading the tables may still change. The six gates pass on the `base` treatment: a loss change of $-0.21\%$, a warm fit at $0.429$ against $0.599$ for the seasonal naive forecast, a validation loss within $0.30\%$ of the training loss, a calibration error of at most $0.022$, a score on simulated futures $6.6\%$ below to $0.05\%$ above the refit, and $4.5\%$ to $5.7\%$ of the simulated series flagged. The check of the pipeline passes: the local models and Chronos-2 without cross-learning score the shared series at most $2 \times 10^{-6}$ apart in the two versions. The $14$ stages took $113$ minutes in two launches, against $179$ minutes for the sum of their times, and cost $4.92$ USD, for $7.00$ USD counted by the driver. A review read the tables (the third review of section 11) and found no reason to wait. Three rules change, and section 9 no longer holds on these points:

- **The paired differences on the shared series are also resampled by product (section 9, item 2).** On the shared series the network scores $1.35\%$ higher than in version $2$, with an interval of $[+0.79, +1.96]$ when we resample series. One product, with $22$ shared series that sell about $19.5$ units per day, carries it: without this product the difference is $+0.19\%$ $[-0.06, +0.44]$, and resampling products gives $[-0.69, +4.43]$. Its series are $4.9$ standard deviations above the mean of the prior of the scale, and the out-of-distribution test flags $94\%$ to $100\%$ of their forecasts. We therefore show both intervals, we name the product with the largest share of a difference, and we read an effect only when both intervals exclude zero.
- **The fifth claim is not computed again on the shared series (section 9, item 5).** It needs the coverage by third of the horizon, which the tables store for the whole cold set only. On the shared series we compute the claims C1 to C4, and the coverage per context length over the whole horizon.
- **The budgets of step 6 (section 8)** are $7$, $7$ and $9.5$ USD for the origins $34$, $48$ and $76$: one and a half times the stage times of version $2$, scaled by the ratios measured at origin $62$, at the limits of the containers.

The commit `7c291e1` has the tag `v3-run-code`, as no branch holds it after the rebase.

---

## 1. Goal and non-goals

**Goal.** We run the whole study on the $15{,}000$ series with the highest sales, three times the panel of version $2$, and we make the run faster. Version $3$ answers three questions. Do the results of version $2$ hold on a panel whose new series sell about half as much? Do the forecasts of the same cold series change when we add $8{,}000$ warm series that sell less? How much time do we save by spreading the stages over containers, and at what cost?

**Scope of the claim.** As in the two versions before, a cold series is a series of a retailer that already sells many others, seen through a short window. At every origin $11$ to $23$ of the $3{,}000$ cold series belong to a product that no warm series has, which is too few to score on their own.

**Non-goals.** We do not run the $50{,}000$ series. We do not change the model, the network, the benchmarks, the score, the checks or the gates. We do not spread the jobs inside a stage over containers (the networks of `train`, the jobs of `refit`): this needs an entry point per job in `scripts/run.py`, and the stage times of this run will say whether it pays (section 12). We do not use a larger GPU, as the comment above estimates a gain of $10\%$ to $15\%$ for three to five times the cost.

**Anti-goals.** A bill above $80$ USD for the study, the $12.86$ USD of version $2$ included. A result of version $1$ or of version $2$ that is deleted or overwritten. A comparison of two versions on raw scores of different series. A difference between the versions $2$ and $3$ that is read as "more warm data helps" or "hurts", as the new warm series differ from the old ones in their sales (section 9).

## 2. Evidence the plan rests on

| Fact | Value | Source |
|---|---|---|
| Stage times of version $2$ in one container (L4, $8$ cores) | $75$ to $128$ minutes per origin. The largest stages are `train` ($813$ to $1{,}716$ s), `refit` ($828$ to $1{,}627$ s) and `lightgbm` ($656$ to $1{,}419$ s) | `results/v2/origin_<n>/config.json` |
| Cost of version $2$ | $9.71$ USD for the four origins and $12.86$ USD with the rehearsals | `results/v2/billing.json` |
| Wall time of the four origins of version $2$ | about $4.6$ hours, as the origins ran one after another | same, and the run logs |
| One SVI step takes about as long for $1$ series as for $1{,}000$ | $0.30$ ms and $0.32$ ms | `results/v2/origin_62/timings.json` |
| The training of a network does not grow with the panel | $136$ to $159$ s per network at every origin | `results/v2/origin_62/training.json` |
| Three JAX processes on one GPU crashed once | a segmentation fault in the CUDA library | `docs/plan_v2.md`, the amendment after the rehearsal |
| The `lightgbm` stage has $8$ fits ($4$ context lengths and $2$ information sets), each with $4$ threads | version $2$ ran $6$ at a time on $8$ to $24$ cores | `stage_lightgbm` in `scripts/run.py` |
| A Volume keeps the last write when two containers change the same file | the other write is lost | [Modal, *Volumes*](https://modal.com/docs/guide/volumes) |
| A container sees the Volume as it was when it started, until it reloads | | same |
| A Volume of version $1$, the default, is made for at most five containers that write at once | a Volume of version $2$ for hundreds | same |
| Modal starts a preempted function again with the same input | a function without a GPU can be made non-preemptible, at three times the CPU and memory price | [Modal, *Preemption*](https://modal.com/docs/guide/preemption) |
| Modal rates on 2027-01-01 | L4 $0.74$ USD per hour, a CPU core $0.0473$ and a GiB of memory $0.008$ | `results/v2/billing.json` |
| The `top_15k` panel keeps the split of `top_5k` | at the four origins, the $5{,}000$ series of version $2$ have the same split, so its $1{,}000$ cold series are cold | `build_panel` on the laptop, before this plan |
| The `top_15k` panel | $326$ to $346$ products and $874$ to $880$ stores. The median warm series sells $1.35$ to $1.41$ units per day ($2.59$ in version $2$ at origin $62$) and the smallest $0.88$ to $0.91$ | same |
| The new warm series are the low sellers | at origin $62$, $3.5\%$ of the warm series sell more than $5$ units per day, against $10.4\%$ in version $2$ | the statistical review, from both panels |
| The run-to-run noise of a score difference on $1{,}000$ series | a standard deviation of $0.08\%$ to $0.30\%$ for the network and $0.04\%$ to $0.18\%$ for the refit, between two seeds of version $2$ | the statistical review, from `results/v2/` |

Three of these facts set the design. The stages of an origin mostly wait for each other and not for the GPU, so more containers of the same kind shorten the run and a larger GPU does not. A file that two containers write is lost for one of them, so the launcher must keep the containers from sharing a file. And the new warm series change the mix of the panel as well as its size, so the comparison with version $2$ cannot name one cause.

## 3. What stays from version 2

Everything that is not the panel or the launcher stays:

- the four forecast origins, with day $62$ as the development origin, the context lengths, the $14$ forecast days and the two information sets,
- the model, the base prior, the SVI recipe and its $60{,}000$ steps,
- the network and its training set of $4{,}096$ simulations per context length,
- the benchmarks and their settings,
- the score, the primary endpoint, the bootstrap with $10{,}000$ resamples, the verdict rule and the claims C1 to C5,
- the checks of the amortized Bayesian workflow of [Li et al. (2024)](https://arxiv.org/abs/2409.04332) (section 6 of `docs/plan_v2.md`), with the $2{,}000$ simulated series that are refitted,
- the rules for reading the tables that the third amendment of `docs/plan_v2.md` fixed (section 6),
- the split seed, the package versions and the GPU container (one L4, $8$ cores and $32$ GiB requested, one JAX process).

The reported treatment of the dynamics is `base`, and origin $62$ also runs `fitted`.

A version $3$ run differs from a version $2$ run in two things: the panel and the launcher. The hardware of a GPU stage and the packages are the same.

## 4. The panel

| Panel | Series | Warm | Cold | Tables | Status |
|---|---|---|---|---|---|
| `top_1k` | $1{,}000$ | $800$ | $200$ | `results/origin_<n>/` | version $1$, stays as committed |
| `top_5k` | $5{,}000$ | $4{,}000$ | $1{,}000$ | `results/v2/origin_<n>/` | version $2$, stays as committed |
| `top_15k` | $15{,}000$ | $12{,}000$ | $3{,}000$ | `results/v3/origin_<n>/` | this version |
| `full` | up to $50{,}000$ | $40{,}000$ | $10{,}000$ | `results/full/origin_<n>/` | defined, not run |
| `smoke` | $200$ | $160$ | $40$ | `results/smoke/origin_<n>/`, not committed | rehearsal of the launcher |

`top_15k` changes the two sizes and nothing else. The split is the nested one of version $2$: a stratum of $1{,}000$ sales ranks gets one cold series in five, so the $1{,}000$ cold series of version $2$ are cold in version $3$ and its $4{,}000$ warm series are warm (checked at the four origins). The $2{,}000$ new cold series have the ranks $5{,}001$ to $15{,}000$.

**File sizes.** The tables with one row per cold series grow with the cold set. The tables of an origin take about $6$ MB in version $2$, so we expect $15$ to $18$ MB per origin and $60$ to $70$ MB for the four. They are committed, as every number of the documents is read from `results/`, and the file check leaves out the parquet files of `results/v3/`. This is the last size at which the tables fit in the repository (section 12).

## 5. Infrastructure: one container per stage

`make run PANEL=top_15k ORIGIN=<n>` keeps its interface, with one new option, the budget of the launch. In version $2$ it ran the $14$ stages of an origin one after another in one container. In version $3$ every stage has its own container, and a stage starts as soon as the stages it reads from have passed.

```text
make run PANEL=top_15k ORIGIN=62 BUDGET=6 [STAGES="refit score"] [FORCE=1]
  main (local)              configuration of the origin, commit of the code
    seed                    upload results/<folder> if the Volume has no run log for it
    run_origin.spawn        the driver: a small container without a GPU
      write the run log of the origin from the files of the stages
      for every stage, once the stages it reads from have passed:
        run_stage_gpu or run_stage_cpu      one container for the stage
          reload the Volume
          preflight (GPU container): JAX and torch must see the GPU
          python scripts/run.py <stage> --origin <n> --panel <panel>
          store the log line of the stage in a file of its own, commit the Volume
        the driver counts the cost of the stages, and cancels them at the budget
      write the run log again
    fetch                   download results/<folder>, also after a failure
```

**The graph of the stages.** `scripts/run.py` gets one table, `REQUIRES`, which names for every stage the stages whose files it reads:

| Stage | Reads the files of | Container |
|---|---|---|
| `panel` | | CPU |
| `warm` | `panel` | GPU |
| `recovery` | `panel`, `warm` | GPU |
| `train` | `panel`, `warm` | GPU |
| `checks` | `panel`, `warm`, `train` | GPU |
| `amortized` | `panel`, `warm`, `train` | GPU |
| `refit` | `panel`, `warm` | GPU |
| `timing` | `panel`, `warm`, `train` | GPU |
| `nixtla` | `panel` | CPU |
| `lightgbm` | `panel` | CPU |
| `chronos` | `panel` | GPU |
| `counterfactual` | `panel`, `train`, `amortized`, `lightgbm` | GPU |
| `counterfactual_chronos` | `panel`, `chronos` | GPU |
| `score` | every other stage | CPU |

With `STAGES="..."` only the named stages run, and a stage that is not named counts as passed. A stage that fails stops the stages that read from it, and the others finish: their outputs stay valid, as only a change of the code makes a stage stale.

- **GPU container.** The container of version $2$: one L4, $8$ cores requested with a limit of $24$, $32$ GiB with a limit of $48$, and one JAX process. The `timing` stage is alone in its container, as it was alone on the GPU in version $2$, so the times for one series compare between the two versions. The times for the whole cold set do not, as the set is three times larger.
- **CPU container.** No GPU, $32$ cores and $64$ GiB, with JAX on the CPU. `lightgbm` runs its $8$ fits at once, one process each with its $4$ threads, in place of $6$ at a time. The comment of pull request 19 proposed $12$ processes, but the stage has only $8$ fits. `score` holds every forecast in memory: it took $6$ GiB in version $2$, so we expect about $18$. `panel` and `nixtla` do not need this size, and one CPU container for the four stages keeps the launcher simple at a cost of about $0.5$ USD per origin.
- **One stage per container.** A container runs one stage and stops. It is never used again, so it is not billed while it waits, and no stage inherits the view of the Volume of another one.
- **The driver.** A container with half a core that waits. It runs on Modal and not on the laptop, so a run goes on when the laptop sleeps or disconnects, and the local process only starts it, waits and downloads. It is not preemptible: Modal would start a preempted driver again, which would start again the stages that still run.
- **The Volume.** A new Volume of version $2$, `amortized-stockout-study-v3`, as up to $20$ containers write at once when three origins run. It starts empty, so a rehearsal cannot read the outputs of an older run, and the Volume of version $2$ of the study stays as it is.
- **Timeouts.** A stage container stops after $2$ hours and the driver after $6$. The longest stage of version $2$, three times as long, takes $1.4$ hours.
- **The panels of the versions 1 and 2 are refused.** `make run` downloads the tables of an origin over the local ones, and at origin $62$ a stage runs again without `--force`. The launcher therefore refuses `top_5k` as it refuses `top_1k`, and the default panel of `make run` is `top_15k`.

**The budget of a launch.** The driver counts, for every stage, the time from its call to its end at the most its container can cost: $2.26$ USD per hour for the GPU container and $2.03$ for the CPU one. When the sum reaches the budget of the launch, it cancels the stages that run, stops their containers and starts no other. The count runs on Modal, so it holds when the laptop is closed. It counts more than the bill: the limits in place of the use, and the time a stage waits for a free GPU.

**The files that two stages would share.** Two files of version $2$ are written by every stage, and both would lose lines when two containers write them at once:

- **The list of the stages of a launch that passed.** A restarted container reads it to skip a stage that already passed. It becomes one file per stage: `launches/<folder>/<launch>/<stage>`.
- **The run log, `results/<folder>/runs.jsonl`.** `scripts/run.py` adds a line to it when a stage passes, and the launcher does not change that. The file of a stage above holds this line. The driver writes the run log again before the first stage and after the last one: the lines of the log on the Volume and the lines of every stage file of the origin, each once, ordered by time. Hence a line that one container overwrote comes back, and the committed log has one line per stage run, as in version $2$. Before we commit the tables of an origin, we check that its log has a line for each of the $14$ stages.

Every other file has one writer: a stage writes its own tables, its forecast file and its record in `outputs/<folder>/stages/`.

**What changes in `scripts/run.py`.** The `top_15k` panel and its folder, and the table `REQUIRES`. No stage changes.

**Is the table right?** A missing entry would start a stage before its input exists. On a new folder this fails with a missing file. On a folder that already has outputs it would read the outputs of an older run, which is the dangerous case. The tests therefore run every stage of their small study in a folder where the files of the stages it does not name are hidden, and the rehearsal on Modal starts from an empty Volume.

**Two risks we accept.** A container that is preempted between the log line of its stage and the file of the stage finds, after its restart, a stage that `scripts/run.py` refuses to run again at an origin other than $62$. The window is a few milliseconds, and the remedy is to run the stage again with `FORCE=1`, which the log records. If the driver itself is stopped, the stages that run go on without a count until their timeout, and the run log is not written again: we then read the bill, and the next launch writes the log.

## 6. Checks of the network and their reading

The checks are those of version $2$: the rank statistics and the recovery on $2{,}000$ simulated series, and the out-of-distribution test on the simulated sets and on the cold series. The reading rules are those of `docs/plan_v2.md` with its third amendment:

- a series that the test does not flag is "not flagged", and there is no method that sends the flagged series to the refit,
- the coverage of the flagged series is read against the refit on the same series,
- one row per context length next to the pooled one, with the mean score of the reference,
- the bands of the rank statistics use $10{,}000$ simulations.

The sets of simulated contexts that the real contexts are read against grow with the cold set ($10$ sets of $3{,}000$ contexts per context length). The distance between two simulated sets shrinks with their size, so we compare the ratio of the real distance to the simulated one between the versions, and not the distances.

**No outcome is expected**, and the result is reported either way.

## 7. Run protocol and gates

The protocol of `AGENTS.md` holds: design choices at origin $62$, the other origins run once, one commit per origin.

| Step | What runs | Passes when |
|---|---|---|
| 1 | Tests, prek and the launcher tests on the laptop. Review of the code | all green, findings fixed |
| 2 | `smoke` on Modal, on the empty Volume: origin $62$, then the origins $34$, $48$ and $76$ together. The local process of one of them is stopped on purpose | every stage passes, the run log has one line per stage, the tables are downloaded, and the run whose local process stopped ends on its own |
| 3 | `top_15k`, origin $62$, the stages `panel`, `warm`, `recovery`, `train` and `checks` | the gates below, and budgets for the other launches that fit section 8 |
| 4 | `top_15k`, origin $62$, the other stages | every stage passes |
| 5 | Review of the tables of origin $62$ | findings fixed or listed |
| 6 | `top_15k`, the origins $34$, $48$ and $76$ together | every stage passes |

Step 3 is the fourth recommendation of the comment: we measure before we pay for the whole run. It also records what version $2$ did not measure: the memory of the largest process of every stage. Step 6 is the first: the three origins start together, which version $2$ did not dare before its launcher had run at every origin. Here the rehearsal of step 2 runs them together first.

**Gates at origin 62.** They are the six gates of version $2$, and none uses a score of the cold series. In step 3 no forecast of a cold series exists yet. They are read on the reported treatment, `base`.

| Gate | Passes when | Version $2$, origin $62$ |
|---|---|---|
| 1 | the loss of the warm fit changes by less than $0.5\%$ over the last $5\%$ of the steps | $0.17\%$ |
| 2 | the warm fit scores better than the seasonal naive forecast on the forecast days of the warm series | $0.67$ against $0.95$ |
| 3 | the validation loss of every network is within $2\%$ of its training loss | at most $0.37\%$ |
| 4 | the calibration error of the network on simulations is below $0.05$ for every coordinate and for the demand level | at most $0.021$ |
| 5 | the score of the network on simulated futures is at most $2\%$ above the score of the refit, at every context length | $-7.6\%$ to $+0.6\%$ |
| 6 | the out-of-distribution test flags between $3\%$ and $7\%$ of the simulated series from the prior | $3.7\%$ to $6.5\%$ |

**What the gates do not test.** The gates $3$ to $6$ simulate from the prior the network is trained on. They pass when the network is a good posterior for that prior, also if the prior describes the high sellers badly. With $12{,}000$ warm series the prior of the scale moves to the low sellers: under a Normal prior of the log scale, about $1.3\%$ of the simulated series sell more than $5$ units per day, against $10.3\%$ in version $2$. Section 9 reads this on the real series, by sales.

**Remedies, named now.** They are those of version $2$. If gate 1 fails we double the steps of the warm fit, once. If gate 3, 4 or 5 fails we double the simulations per context length, once. A remedy changes the configuration, so origin $62$ then runs again from `panel`, and the remedy holds for every origin. Gate 6 is a check of the test: if it fails we report it and read no flag. If gate 2 fails, or a gate fails again after its remedy, we stop and report.

**A change after a run.** `score` compares the commit and the configuration of every stage, so a fix in `src/`, `scripts/`, `pyproject.toml` or `uv.lock` means that every stage of that origin runs again. Hence no change of the code after step 3, except a remedy above.

## 8. Cost

The limit is $80$ USD of metered cost for the study. Version $2$ used $12.86$ USD, so version $3$ has $67$ USD.

| Launch | Budget (USD) | Three times the stage times of version $2$, at the limits (USD) |
|---|---|---|
| Step 2, four rehearsals | $2$ each, $8$ | $1$ each, $4$ |
| Step 3, origin $62$, five stages | $7$ | $6.0$ |
| Step 4, origin $62$, nine stages | $9$ | $8.3$ |
| Step 6, origin $34$ | $9$ | $8.5$ |
| Step 6, origin $48$ | $9$ | $8.4$ |
| Step 6, origin $76$ | $12$ | $11.4$ |
| **Version 3** | **$54$** | **$47$** |
| **The study, with version 2** | **$67$** | **$60$** |

The last column assumes that every stage takes three times as long as in version $2$ and that every container is billed at its limits ($2.26$ USD per hour for the GPU container and $2.03$ for the CPU one). It is an upper estimate: the training of a network does not grow with the panel, and a container is billed at its use, which was close to the requests in version $2$ ($1.37$ USD per hour). We expect $20$ to $35$ USD for version $3$. Spreading the stages does not change the sum of the stage times, so it costs about what one container would.

No stage has been measured at this size, which is why step 3 exists. After it, the budgets of the steps 4 and 6 are set again from the measured times, at one and a half times their projection and never above the table.

**The guard.** In version $2$ a launch was one container, and its timeout bounded its cost. Here a launch has up to $14$ containers, and their timeouts bound an origin at about $60$ USD, which is of no use. Hence the budget of a launch, which the driver enforces on Modal (section 5). The rules are:

- **The budgets add up.** A launch starts only when the bill of the study, the budgets of the launches that run and its own budget stay below $80$ USD. With the table above, $13$ USD are left for a remedy or for one more run of some stages.
- **The bill is read after every launch,** with `modal billing report`, next to the count of the driver, and stored in `results/v3/billing.json`.
- **One origin before three.** The three other origins start only after origin $62$ has run every stage with this launcher.
- **Stop at 65.** We stop and report when the bill of the study reaches $65$ USD.

A full second run of origin $62$ at the upper estimate ($14.3$ USD) does not fit in what is left. A remedy of section 7 runs again the five stages of step 3 ($7$ USD), which fits.

## 9. Comparison with version 2

The nested split gives the same paired comparison as in version $2$, on five times as many series: the $1{,}000$ cold series of version $2$ are cold in version $3$, with the same context windows and the same sales to forecast. All differences are in percent of the score of the reference, as in the claims.

**What differs between the two runs of a shared cold series.** The panel adds $8{,}000$ warm series, all of which sell less than the $4{,}000$ of version $2$. So the size of the warm panel and its sales mix change together, and no comparison here separates them.

| Method | What changes for a shared cold series |
|---|---|
| Local models (`Naive`, `SeasonalNaive`, `HistoricAverage`, `AutoETS`, `AutoTheta`) | nothing |
| Chronos-2 without cross-learning | the batch it is computed in, so the last digits |
| Forecasts without history (`population`, `prior`, `prior (pooled draws)`) | the warm series they are built from, and for the two priors the planned availability without history |
| The refit, with both priors | the prior, and the other cold series: the cold set is one joint fit |
| The network | the prior, the simulated inputs and the training |
| LightGBM | the training rows, with the same tree settings |
| Chronos-2 with cross-learning | the series that share its batch |

We compare in this order:

1. **A check of the pipeline.** For the local models and for Chronos-2 without cross-learning, the score of every shared cold series differs by at most $10^{-4}$ between the versions. If not, we stop before we read any other score, as the two runs then differ in something the plan does not name.
2. **The same series, paired.** For every other method, the score of version $3$ minus the score of version $2$ on the $1{,}000$ shared cold series, with the paired bootstrap of `src.evaluation`. We read a difference as an effect of the $8{,}000$ new warm series only when its interval excludes zero and its size is above the noise between two runs: $0.6\%$ for the network and $0.35\%$ for the refit on the mean over the context lengths, and $1.5\%$ for the network at one context length. These sizes are twice the largest standard deviation between two seeds of version $2$, which is a lower bound, as the seeds share one warm fit. For Chronos-2 with cross-learning we describe the differences and read no effect, as they had both signs between the versions $1$ and $2$.
3. **The shared series by sales.** The same differences for the highest sales quarter of the shared series and for the other three quarters. In version $2$ the network scored the highest quarter $4.5\%$ to $5.0\%$ higher than in version $1$ at three origins, and the prior of the scale moves further to the low sellers here (section 7). This split is fixed now.
4. **The new series.** The scores of version $3$ in three groups: the $1{,}000$ shared cold series, and the $2{,}000$ new ones in two halves by their mean daily sales in the context. The tables do not store the sales rank of a series, and the sales in the context are the measure that version $2$ used for its sales quarters. For each group, the difference of the network to LightGBM and to the refit with its interval, and the coverage. The new series sell less, so we compare the order of the methods and the relative differences, and not the raw scores. The score is not scaled by the sales of a series, so the shared series carry more than half of the mean score of the whole cold set.
5. **The claims.** The verdicts of C1 to C5 on the whole cold set of version $3$, next to those of version $2$. The intervals are $1.4$ to $1.75$ times narrower, so a verdict can change at the same estimate. We compare estimates and intervals. An estimate **differs for this panel** when the interval of version $2$ excludes the estimate of version $3$ (the rule of the third amendment of `docs/plan_v2.md`). As the series of version $2$ are a third of those of version $3$, this happens in about $1.6\%$ of the comparisons when nothing differs, and we report the count next to that number. A claim that differs is a statement about a panel with other series, and not a result of version $2$ that did not replicate. For the effect of the panel on a claim, we compute the claim again on the $1{,}000$ shared series.
6. **The coverage (C5).** In version $2$, $16$ of the $48$ cells of the planned availability had a coverage above $95\%$ and one below $85\%$. We keep the verdict and report the side of each failure, with the share of the intervals that start at zero, as version $2$ does.
7. **The rest.** The sign and the size of the lift at full availability, the population prior of the availability factor, and the checks of section 6.
8. **The time and the cost.** The wall time of an origin against the sum of its stage times, which is what one container would take, and the cost of an origin. We report which of the four recommendations held.

No outcome is expected. LightGBM trains on three times more rows and the network on the same number of simulations, as in the step from version $1$ to version $2$.

## 10. Deliverables

Version $1$ and version $2$ stay where they are, with their tables, notebooks, papers, one-pagers and images.

| Deliverable | Path | How |
|---|---|---|
| Tables | `results/v3/origin_<n>/` and `results/v3/billing.json` | the runs of section 7 |
| Notebook | `notebooks/v3/amortized_cold_start.ipynb` | the jupytext source of the version $2$ notebook, with `RESULTS` at `results/v3` and the comparison against `results/v2`. Every number in the prose is read again from the outputs |
| White paper | `docs/white_paper/v3/` | a copy of the version $2$ source and of `check_numbers.py`, which reads `results/v3` and, for the comparison, `results/v2`. Every number, table and comparative word goes through the check |
| One-pager | `docs/one_pager/v3/` and `docs/images/one-pager-v3.png` | a copy with the numbers of version $3$, checked by the same script |
| `README.md` | | tells the story of version $3$ and links the versions $1$ and $2$ |
| `AGENTS.md` | | the paths of version $3$ and the launcher |

The order of the commits follows the protocol: this plan, the code, the tables of origin $62$, the tables of each other origin, then the notebook, the white paper, the one-pager and the `README`.

## 11. Reviews

Every review is adversarial and independent of the author of the work it reads.

1. This plan, before any paid run (section 13).
2. The code, before step 2.
3. The tables of origin $62$ and the gates, before step 6.
4. The notebook, the white paper and the one-pager against `results/v3`, with the writing rules of `AGENTS.md`, before the pull request is ready.

## 12. What is left for 50,000 series

- The jobs inside a stage (the networks of `train`, the jobs of `refit` and of `checks`) still run one after another. The stage times of this run say how much spreading them would save.
- The tables with one row per cold series need another home than the repository.
- The other items of section 12 of `docs/plan_v2.md` stand: the size of the warm fit file, the memory of `score`, the time of Chronos-2 and of LightGBM, and one network for several origins.

## 13. Adversarial review of revision 1 and resolutions

Engineering and cost review (`PlanV3Eng`):

| Id | Finding | Resolution |
|---|---|---|
| E1 | The guard was a script on the laptop that reads the bill. With the laptop asleep only the timeouts are left: up to $61$ USD per origin, and $184$ for step 6 | A budget per launch, counted and enforced by the driver on Modal (sections 5 and 8). The script on the laptop is gone |
| E2 | The rehearsals of the origins $34$, $48$ and $76$ are in the run log of the Volume, so they would be refused, and old outputs would hide a missing entry of `REQUIRES` | A new Volume, which starts empty (section 5) |
| E3 | A preempted driver starts again and calls again the stages that still run | The driver is not preemptible (section 5) |
| E4 | `make run ORIGIN=62` still defaulted to `top_5k`, and the download replaces the committed tables of version $2$ | The launcher refuses `top_5k`, and the default of `make run` is `top_15k` (section 5) |
| E5 | The Volume of version $2$ of the study is a Volume of version $1$, made for five writers, and step 6 has about $18$ | A Volume of version $2$ (section 5) |
| E6 | A preemption between the log line and the stage file leaves a stage that is refused after the restart | Accepted, with its remedy (section 5). Not adopted: a second rule for "passed", read from the log |
| E7 | If the driver is stopped, the run log is downloaded without the lines that a container overwrote | Accepted (section 5): the next launch writes the log, and we check its $14$ lines before a commit. Not adopted: a merge in the download |
| E8 | Nobody tested what happens when the local process stops | One rehearsal stops it on purpose (section 7) |
| E9 | The upper estimate did not match its text: three times every stage gives $14.3$ USD for origin $62$ and $28.3$ for the others | The table of section 8 is computed that way, and the text says that a full second run of origin $62$ does not fit |
| E10 | The table `REQUIRES` listed one stage per row where a stage reads several: with `STAGES="warm checks"`, `checks` would start while `warm` writes | The table lists every stage whose files a stage reads (section 5) |
| E12 | A container that is used again keeps its view of the Volume, and a leftover process can keep a file open, which makes the reload fail | One stage per container (section 5), in place of the short idle time of revision $1$ |
| E13 | The memory of `lightgbm` with $8$ processes and the GPU memory are not measured | Step 3 records the memory of every stage (section 7). $64$ GiB is three times what `score` should need |
| E14 | Three origins can ask for more GPUs than the account may run at once, and the stages then wait | The budget counts the wait, which makes it stricter (section 5) |
| E15 | The tables are closer to $60$ MB than to $70$ | Section 4 gives the range |

Not adopted: merging the run log before every stage (revision $1$). The reviewer asked to drop it, and the driver now writes the log before the first stage and after the last one.

Statistical review (`PlanV3Stats`), with numbers from both panels at origin $62$ and from the tables of version $2$:

| Id | Finding | Resolution |
|---|---|---|
| S1 | The paired difference is not "the effect of a larger warm panel": the $8{,}000$ new warm series are all low sellers, so the size and the sales mix change together. Three methods without history were missing from the list, and the refit of a cold series also depends on the other cold series | The goal and section 9 name the change as it is, with a table of what changes per method, and the split of the shared series by sales is fixed now |
| S2 | The rule for a claim that differs is sound for noise ($1.6\%$ when nothing differs), but it fires on the sales mix: with the relative differences of the lowest quarter of version $2$ given to the new series, it fired in $4$ of $12$ comparisons | Percent of the reference, "differs for this panel" and never "did not replicate", the claims again on the shared series, and the count next to $1.6\%$ (section 9) |
| S3 | The bootstrap covers the series and not a second training | A size below which we read no effect, from the seeds of version $2$ (section 9) |
| S4 | A remedy changes the configuration, so every stage of origin $62$ runs again, which "no change after step 3" forbade. Gate 2 had no remedy, and nothing said what follows a second failure | Section 7 says so: a remedy runs origin $62$ again from `panel` and holds for every origin, and a second failure or gate 2 stops the study |
| S5 | The gates pass when the prior describes the high sellers badly, which is the new risk | Kept, with a paragraph on what they do not test (section 7) |
| S6 | Nothing breaks at the new size (the zero-sales days rise from $2.1\%$ to $3.6\%$), but the reading of the new series was left open | Three groups, with the differences to LightGBM and to the refit and the coverage (section 9). The reviewer proposed the rank bands $5{,}001$ to $10{,}000$ and $10{,}001$ to $15{,}000$ for the new series. The tables do not store the rank, so the new series are split by their sales in the context |
| S7 | C5 will probably fail from above, as in version $2$ | The verdict stays, with the side of each failure (section 9) |
| S8 | "A difference of zero" had no tolerance and no consequence | $10^{-4}$ per series, and we stop if it fails (section 9) |
| S9 | The time for the whole cold set and the distances between simulated sets do not compare between the versions | Sections 5 and 6 say which values compare |
| S10 | The table of the three versions on $200$ series has no verdict and mixes in the laptop of version $1$ | Deleted |
