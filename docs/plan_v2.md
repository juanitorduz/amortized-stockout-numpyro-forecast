# Plan of version 2: the top 5,000 series on a GPU (revision 2, 2027-01-01)

**Where this file comes from.** This is the plan of version $2$ of the study. It answers [issue 18](https://github.com/juanitorduz/amortized-stockout-numpyro-forecast/issues/18), and it was written before any result at the new size. It builds on the first runs of [pull request 7](https://github.com/juanitorduz/amortized-stockout-numpyro-forecast/pull/7), which is not merged, and it keeps the design of version $1$ ([`docs/plan.md`](plan.md)). Revision $2$ follows two adversarial reviews of revision $1$, one of the engineering and the cost and one of the statistics. Section 13 lists every finding and what changed.

**What it fixes.** Section 3 has what stays from version $1$: the claims, the metric and the verdict rule. Section 4 has the panel and its split. Section 6 has the new checks and how they are read. Section 7 has the run protocol and its gates, and section 8 the cost limit.

**Amendment of 2027-01-01, after the review of the code and before any run on Modal.** Two reviews read the code against this plan (the second review of section 11). They found no blocking bug, and they led to these changes, none of which touches a claim, a gate or the comparison:

- **The simulated sets of the out-of-distribution test are also refitted (section 6).** An interval built with the prior of the network covers $90\%$ only for series from that prior, so on the set from the prior twice as wide a lower coverage is no fault of a method. We therefore count the intervals of the network and of the refit by flag on both sets, and on the wide set we read the two methods against each other. The distances of the simulated series are stored (`simulated_distances.parquet`), as the plan reports their distribution.
- **The launcher refuses code that is not committed**, except for the `smoke` panel: `score` refuses stages of another commit, so one forgotten commit would cost both launches of an origin.
- **Chronos-2 fails when JAX is set to run on CUDA and torch sees no GPU**, in place of forecasting the panel on the CPU unnoticed.
- **A stage of the `top_1k` panel that is in its log runs again only with `--force`, also at origin $62$**, as its tables are those of version $1$.
- **The bound of a launch in section 8 leaves out a restart after a crash.** Modal starts a crashed container again, which then repeats the stage that crashed. The launcher prints the memory of the largest process after every stage, and we read it before step 4.
- **The full panel** holds $49{,}996$ and $49{,}997$ series at the origins $34$ and $48$, so the no-history forecast now takes the number of cold series from the panel and not from the configuration.

**Amendment of 2027-01-01, after the rehearsal on Modal (step 2).** The first rehearsal stopped in `checks`: one of the three JAX processes that shared the GPU died with a segmentation fault in the CUDA library, inside the loop of an SVI fit. The same stage passed when it ran again. The fault was in the launch of a CUDA graph, which XLA uses for the command buffers that make a loop fast on a GPU. A similar fault is reported when processes share a GPU ([openxla/xla issue 51747](https://github.com/openxla/xla/issues/51747)), for another GPU and with a flag that we do not set, so we did not confirm the cause. Without the command buffers the crash did not return in one rehearsal, but every step of a loop then waits for its turn on the GPU. Hence the container runs **one JAX process**, as pull request 7 did, and section 5 no longer holds on this point. The laptop keeps its three processes. The stages `train`, `checks` and `refit` therefore run their jobs one after another, which the estimate of section 8 now assumes.

The rehearsals found a second thing. The `counterfactual` stage computes the forecast of the network again and checks it against the scored one, with a relative tolerance of $10^{-5}$. On the GPU two processes gave the same forecast except for one cell of $10{,}640$, which differed by $2.4 \times 10^{-5}$ in relative terms, and the stage stopped. The check now allows $10^{-3}$: another seed, context or model moves a quantile by a percent or more, and the test of the check still refuses a change of $1\%$.

**Amendment of 2027-01-01, after the review of the analysis code and before any score of version $2$ exists.** A third review ran the new cells of the notebook and the new checks of the paper on the rehearsal tables and on the tables of version $1$. The stages and their tables stay as they are. Four rules for reading them change, and the sections 6 and 9 no longer hold on these points:

- **The coverage of the flagged series is read against the refit (section 6).** The nominal coverage of a series depends on how often the lower bound of its interval is at zero, and the tables do not hold that share per series. In version $1$ the coverage of the network goes from $93.9\%$ to $81.8\%$ with the context length at origin $34$, while its difference to the refit on the same series stays between $1.1$ and $4.1$ points. We therefore compare flagged and other series on the coverage of the network minus the coverage of the refit, and the coverage of the network alone is a description.
- **One row per context length next to the pooled one (section 6).** The share of flagged series and the relative score both change with the context length, so a pooled difference can come from where the flags fall. With flags drawn at random within each context length on the series of version $1$, the pooled interval excluded zero in $35\%$ of the draws at origin $48$. We also show the mean score of the reference for flagged and other series, as the relative score changes with the sales of a series.
- **The bands of the rank statistics use $10{,}000$ simulations (section 6).** With the default of $1{,}000$ the number of histograms outside their band changes with the seed of the band.
- **A claim differs from version $1$ when the interval of version $1$ excludes the estimate of version $2$ (section 9).** The rule of section 9 was the reverse, and it is met one time in three when nothing differs, as the estimate of version $1$ has its own noise, which is the wider one. The new rule is met about $4\%$ of the time when nothing differs. The table shows both estimates and both intervals.

---

## 1. Goal and non-goals

**Goal.** We build the code and the infrastructure that a run on all $50{,}000$ series needs, and we run the whole study with them on the $5{,}000$ series with the highest sales. Version $2$ then answers two questions. Does the pipeline of version $1$ run end to end on a GPU in the cloud, at a known cost? Do the results of version $1$ hold on a panel five times larger, whose new series sell less?

**Scope of the claim.** As in version $1$, a cold series is a series of a retailer that already sells many others, seen through a short window. One thing is new: at every origin a few cold series ($2$ to $9$ of $1{,}000$) belong to a product that no warm series has. They are too few to score on their own, and the `panel` stage counts them.

**Non-goals.** We do not run the $50{,}000$ series. We do not change the model, the network, the benchmarks or the score. We do not build the fan-out of jobs over many containers that the second comment of pull request 7 plans: one container per origin is enough at this size, and section 12 keeps the fan-out for the next version. We do not add MCMC or importance sampling (section 6).

**Anti-goals.** A bill above $80$ USD. A result of version $1$ that is deleted or overwritten. A comparison of the two versions on raw scores of different series, which depend on how much a series sells.

## 2. Evidence the plan rests on

| Fact | Value | Source |
|---|---|---|
| The launcher works in a real container after one fix (`g++`, `libgomp1`) | image built, JAX and torch saw a B200, Volume upload, commit and download worked | pull request 7, first comment |
| The full panel at origin $62$ | $50{,}000$ series, smallest scale $0.039$ | same |
| Stage times at the $1{,}000$ series size on a B200 against the laptop | `warm` $115$ s against $186$ s, `train` (ten networks, one after another) $1{,}084$ s against $3{,}341$ s | same |
| Cost of the container of pull request 7 | $18.69$ USD per hour, of which $8.18$ for a memory request of $1$ TiB | same |
| Modal bills the larger of the request and the use, up to the limit | for CPU and memory. Without a limit a container may use $16$ cores above its request, and any memory | [Modal, *Reserving CPU and memory*](https://modal.com/docs/guide/resources) |
| Stage times of version $1$ on the laptop | $57$ to $88$ minutes per origin, the largest stages are `train`, `refit`, `lightgbm` and `checks` | `results/origin_<n>/config.json` |
| Modal rates on 2027-01-01 | L4 $0.74$, A10G $0.99$, L40S $1.99$, B200 $7.49$ USD per hour. A CPU core $0.0473$ and a GiB of memory $0.008$ USD per hour | `modal billing rates` |
| Spent on Modal so far | $7.71$ USD for this study in December 2026 (pull request 7), next to $4.58$ for another app. $0$ in January 2027 | `modal billing report` |
| Modal GPU hosts | driver with CUDA $13.5$, which the `jax[cuda13]` wheels and the CUDA $13$ wheels of torch need | [Modal, *CUDA*](https://modal.com/docs/guide/cuda) |
| The upgraded packages pass the tests without a code change | numpyro $0.23.0$, numpyro_forecast $0.7.0$, jax $0.12.2$, bayesflow $2.1.1$, keras $3.16.0$, polars $2.2.0$, chronos-forecasting $3.0.0$, torch $2.16.0$. $187$ tests pass, and the test with the Chronos-2 weights | this branch, before any other change |
| The top $1{,}000$ series of the `top_5k` panel | are the panel of version $1$ at all four origins | checked against the stored panels of version $1$ |

Two of these facts set the design. On a GPU the stages of this study are limited by the number of small operations and not by the size of the arrays: a B200 was only $1.6$ times faster than the laptop for `warm`. Hence, a cheap GPU should do, and we measure this on the first stages before we pay for a whole origin. The memory request was the largest item of the bill, so we request what the panel needs and set limits.

## 3. What stays from version 1

The study design of [`docs/plan.md`](plan.md) stays as it is:

- the four forecast origins ($34$, $48$, $62$ and $76$), with day $62$ as the development origin,
- the context lengths ($0$, $3$, $7$, $14$ and $28$ days, and the full history), the $14$ forecast days and the two information sets,
- the model, the base prior, the SVI recipe and its $60{,}000$ steps,
- the network and its training set of $4{,}096$ simulations per context length,
- the $2{,}000$ simulated series of the `checks` stage that are refitted,
- the benchmarks and their settings,
- the score, the primary endpoint and the bootstrap with $10{,}000$ resamples,
- the verdict rule and the claims C1 to C5 (section 10 of `docs/plan.md`),
- the split seed.

The reported treatment of the dynamics is `base`, as chosen in version $1$. Origin $62$ also runs `fitted`, as a sensitivity result. We do not choose between the two again.

A version $2$ run differs from a version $1$ run in three things: the panel, the hardware and the package versions. Section 9 says how far we can separate them.

## 4. The panel and its split

| Panel | Series | Warm | Cold | Tables | Status |
|---|---|---|---|---|---|
| `top_1k` | $1{,}000$ | $800$ | $200$ | `results/origin_<n>/` | version $1$, stays as committed |
| `top_5k` | $5{,}000$ | $4{,}000$ | $1{,}000$ | `results/v2/origin_<n>/` | this version |
| `full` | up to $50{,}000$ | $40{,}000$ | $10{,}000$ | `results/full/origin_<n>/` | defined, not run |
| `smoke` | $200$ | $160$ | $40$ | `results/smoke/origin_<n>/`, not committed | rehearsal of the container |

- `top_5k` changes the two sizes and nothing else. In particular the training set of the network keeps its size: the simulations draw the inputs of $4{,}096$ warm series per context length, whatever the number of warm series, so the training cost does not grow with the panel.
- `smoke` also cuts the steps, the draws, the simulations, the epochs and the resamples, so that the $14$ stages run in minutes. It checks the container and no result.
- `build_panel` leaves out a series without sales before the origin, whose scale would be zero (from pull request 7). No series of `top_5k` is affected. The full panel needs it.

**The split is nested.** Version $1$ drew its $200$ cold series with a seeded permutation of the $1{,}000$ labels. A permutation of $5{,}000$ labels would draw other series: only $41$ to $55$ series per origin would be cold in both versions. We therefore draw the cold series by stratum of the sales rank. A stratum holds $1{,}000$ ranks and gets one cold series in five, and the first stratum is drawn exactly as version $1$ drew its panel. Hence the $200$ cold series of version $1$ are cold in version $2$, its $800$ warm series are warm, and the `top_1k` panel is unchanged (checked against the stored panels of the four origins). The full panel will keep the split of `top_5k` in the same way.

## 5. Infrastructure

`make run PANEL=top_5k ORIGIN=<n>` runs the stages of one origin in one [Modal](https://modal.com) container, as in pull request 7. We port its launcher to the current `main`, whose refactors are the reason for its conflicts.

```text
make run PANEL=top_5k ORIGIN=62 [STAGES="refit score"] [FORCE=1]
  uv run modal run --detach scripts/modal_run.py ...
    main (local)          config of the origin and the panel, commit of the code
      seed                upload results/<folder> if the Volume has no run log for it
      run_stages.remote   one container with a GPU, the Volume at /study
        preflight         JAX and torch must see the GPU
        for each stage    python scripts/run.py <stage> --origin <n> --panel <panel>
                          record the stage in launches/<launch_id>, commit the Volume
      fetch               download results/<folder>, also after a failure
```

- **`scripts/run.py`.** `--panel` and `PANELS`, `Config.panel`, and the folder of a panel under `outputs/` and `results/`. `current_commit` returns `STUDY_COMMIT` when it is set, as the container has no repository. `JAX_WORKERS` and the new `LIGHTGBM_WORKERS` are read from the environment, with the values of version $1$ as defaults ($3$ and $1$).
- **`scripts/modal_run.py` and `scripts/names.py`.** The launcher of pull request 7 and its settings, with the two review comments of that pull request already applied (named tuples, `pyprojroot`). The launcher refuses the `top_1k` panel, as its download would replace the committed tables of version $1$ with the rehearsal tables that pull request 7 left on the Volume. The name of a launch holds the panel and the origin, so that two launches of the same second do not share their list of passed stages.
- **Image.** `python:3.14-slim` with `g++` and `libgomp1`, then `uv sync` of the lock with the extras `benchmarks` and `gpu`. The `gpu` extra (`jax[cuda13]`, CUDA torch) conflicts with `all`, so the laptop and CI keep the CPU wheels.
- **Container.** One L4 GPU ($24$ GB). $8$ CPU cores requested with a limit of $24$, $32$ GiB requested with a limit of $48$, and at most $4$ hours per launch. The request costs $0.74 + 8 \times 0.0473 + 32 \times 0.008 = 1.37$ USD per hour and the limits $0.74 + 24 \times 0.0473 + 48 \times 0.008 = 2.26$, against $18.69$ for the container of pull request 7.
- **GPU memory.** `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so that JAX takes GPU memory as it needs it. With the default the first JAX process takes three quarters of the GPU, and neither torch (`chronos`) nor a second JAX process can use it.
- **Parallel JAX jobs.** Pull request 7 ran one JAX process on the GPU. We keep the three processes of version $1$: the GPU is mostly idle between small operations, and processes that take turns on it are at worst about as slow as one after another. The `train` stage measures it, as it trains the first network alone and the others three at a time, and it stores both times.
- **LightGBM.** The eight fits of the stage ($266$ models each) run one after another in version $1$, with four threads each. At five times the rows this is the longest stage without a GPU. The fits are independent, so they run in `LIGHTGBM_WORKERS` processes ($6$ in the container, which fills the $24$ cores, and $1$ on the laptop). The numbers do not change: the threads and the seed of a fit are fixed.
- **Chronos-2.** `load_chronos` picks CUDA, then MPS, then the CPU (from pull request 7).
- **Provenance.** Every stage records the commit and the configuration, and `score` refuses a mix, as in version $1$. The panel is part of the configuration. The hardware is in `scripts/names.py`, which is code: a change of the container makes every stage run again.
- **Lost client.** The run goes on in Modal when the local process stops, but nothing is downloaded. `uv run modal volume get amortized-stockout-study results/v2/origin_<n> results/v2/` fetches the tables by hand, and the `README` says so.

**Type checker.** The ty hook fails on the conflicting extras with a warning (`uv workspace metadata` refuses them). As in pull request 7, `[tool.ty.terminal] error-on-warning = false` keeps a warning from failing the hook, and an error still fails it.

**File sizes.** A table with one row per cold series is five times larger than in version $1$: `scores_series.parquet` and `counterfactual_chronos.parquet` pass the $500$ KB limit of the file check, so the hook leaves out the parquet files of `results/v2/`.

## 6. Diagnostics from the amortized Bayesian workflow

[Li et al. (2024), *Amortized Bayesian Workflow*](https://arxiv.org/abs/2409.04332) give the practice we follow for an amortized posterior. Their workflow has a training phase with two checks on simulations (simulation-based calibration and parameter recovery) and an inference phase in three steps: accept the amortized draws of a dataset that passes an out-of-distribution test, correct the others with Pareto-smoothed importance sampling, and run MCMC on what is left. Version $1$ already has the calibration error, the posterior contraction and the coverage on simulations, and one distance in summary space for the whole set of cold series. Version $2$ adds the two checks of the training phase and the test of the first step.

**Checks on simulations (`checks` stage, the network of the first seed and the refit).**

1. **Simulation-based calibration.** The rank of the true value among $199$ posterior draws, for every coordinate and for the demand level, counted in $20$ bins (`simulated_ranks.parquet`). With $199$ draws there are $200$ possible ranks, so every bin holds $10$ of them. The notebook draws the difference to the uniform distribution with simultaneous $95\%$ bands, which shows the kind of miscalibration (bias, too wide, too narrow) that one number hides. There are $21$ quantities, $4$ context lengths and $2$ methods, or $168$ panels per origin: about $8$ of them leave their band by chance.
2. **Parameter recovery.** The correlation between the true value and the posterior median (a column of `simulated_calibration.parquet`), and both values for $200$ simulations per context length (`simulated_recovery.parquet`).

**The out-of-distribution test.** For a network and a context length, the training simulations of that length give a mean and a covariance in the space of the learned summaries ($4{,}096$ summaries of $32$ numbers). A series is **flagged** when the Mahalanobis distance of its summary to that mean is above the $95\%$ quantile of the distances of the training simulations. This is Algorithm 3 of the paper with its default level, and the level stays.

- The `amortized` stage stores the distance of every cold series for every network (`summary_distances.parquet`), so a flag belongs to the network whose forecast it is read with.
- The `checks` stage runs the test on two sets of $2{,}000$ simulated series of known truth (`simulated_flags.parquet`): series from the prior, which the network never saw and which the test should flag at a rate close to $5\%$, and series from a prior with twice the standard deviations, as the paper does for its first example. For both we count how often the $90\%$ interval of the demand level holds the true value, among flagged and other series.

**How we read the flag.** The paper reads it against reference posteriors from MCMC, which we do not have. We do not use the refit as the reference either: on the simulations of version $1$ the refit is the less calibrated of the two, and on its cold series the network is at least as accurate. Hence there is no combined method that sends the flagged series to the refit. The analysis is **exploratory**, and it is fixed here:

- A series that is not flagged is "not flagged", never "accepted" or "in distribution". With the networks of version $1$ the test flags $0.5\%$ to $4.5\%$ of the real cold series, less than the $5\%$ it flags on simulations, while the set of real contexts as a whole is farther from the simulations than any simulated set. The test finds series outside the cloud of the simulations. It is silent on a set that sits inside the cloud with another shape.
- We report the share of flagged series and the two distributions of the distance (real and simulated), next to the distance of the whole set.
- We compare flagged and other series on two quantities of the network: the coverage of its $90\%$ interval, and its score relative to LightGBM and to the refit. One difference per origin with its bootstrap interval, the context lengths pooled, planned availability, and for each of the five networks its own flags with its own scores.
- The distance grows with how hard a series is for every method, so a higher score of the flagged series alone says nothing about the network. The relative score is what we read.

**No outcome is expected**, and the result is reported either way.

**What we leave out.** Importance sampling needs the likelihood of the context given the $20$ coordinates. The network targets the state at the end of the window, so this likelihood is an integral over the $2k$ values of the latent path, and the noise depends on the level through a softplus, which rules out a Kalman filter. The paper allows the first step alone (its lightweight mode). MCMC as a reference for a sample of series is the natural next step, and it is not part of this version.

The paper's advice on training (start from the defaults of the library, hold out a validation set, watch more than the loss) is what version $1$ does, so the training recipe stays.

## 7. Run protocol and gates

The protocol of `AGENTS.md` holds: design choices at origin $62$, the other origins run once, one commit per origin.

| Step | What runs | Passes when |
|---|---|---|
| 1 | Tests, prek and the launcher tests on the laptop. Review of the code | all green, findings fixed |
| 2 | `smoke` at the four origins, all $14$ stages on Modal | every stage passes, `score` writes its tables, the tables are downloaded |
| 3 | `top_5k`, origin $62$, the stages `panel` to `checks` | the gates below, which are read before any forecast of a cold series exists |
| 4 | `top_5k`, origin $62$, the other stages | every stage passes |
| 5 | Review of the tables of origin $62$ | findings fixed or listed |
| 6 | `top_5k`, origin $34$ alone until it has passed `train`, then origins $48$ and $76$ | every stage passes |

**Gates at origin 62.** None uses a score of the cold series:

1. The loss of the warm fit changes by less than $0.5\%$ over the last $5\%$ of the steps (version $1$: $0.17\%$).
2. The warm fit scores better than the seasonal naive forecast on the forecast days of the warm series (a gate of version $1$).
3. The validation loss of every network is within $2\%$ of its training loss.
4. The calibration error of the network on simulations is below $0.05$ for every coordinate and for the demand level (a gate of version $1$, which passed with $0.026$ at most).
5. The score of the network on simulated futures is at most $2\%$ above the score of the refit, at every context length (version $1$: $-5.1\%$ to $+0.1\%$). Calibration alone also passes when the posterior equals the prior, and this gate does not.
6. The out-of-distribution test flags between $3\%$ and $7\%$ of the simulated series from the prior.

**Remedies, named now.** If gate 1 fails we double the steps of the warm fit, once. If gate 3, 4 or 5 fails we double the simulations per context length, once. Gate 6 is a check of the test and not of the network: if it fails we report it and read no flag. Any other fix is made at origin $62$, where a stage may run again, and the notebook reports it. If `train` shows that an origin would take more than $4$ hours, we try the A10G and the L40S on the first stages and take the cheapest per origin.

**A change after a run.** `score` compares the commit of every stage, so a fix in `src/`, `scripts/`, `pyproject.toml` or `uv.lock` means that every stage of that origin runs again. Hence the order: smoke first, then the first stages of origin $62$, and no change of the code after step 3. The documents, the notebook, the tests, the `Makefile` and the hooks are not code in this sense.

## 8. Cost

The limit is $80$ USD of metered cost for the whole experiment: the $30$ USD of credit that Modal grants and $50$ USD. We read the bill of the app with `modal billing report` when a launch ends and every half hour while one runs, and the report of the runs is stored in `results/v2/billing.json`.

| Item | Estimate (USD) | Bound (USD) |
|---|---|---|
| Step 2, four smoke runs of about $10$ minutes, stopped by hand after $30$ | $1$ | $4.5$ |
| Origin $62$, $2$ to $3.5$ hours in two launches | $3$ to $6$ | $18.1$ |
| Origins $34$, $48$ and $76$, $1.5$ to $2.5$ hours each | $6$ to $12$ | $27.1$ |
| One more run of an origin after a fix | $0$ to $5$ | $9.0$ |
| **Total** | **$10$ to $24$** | **$58.7$** |

The estimates scale the laptop times of version $1$ and the B200 times of pull request 7 at the rate of the request. No stage has been measured at this size, which is why step 3 exists. The bound of a launch is its timeout at the rate of the limits: $4 \times 2.26 = 9.04$ USD. A container that Modal preempts starts again with a new timeout, but it skips the stages that passed, so it repeats at most one stage.

**Stop rules.** We do not start a launch when the bill, plus the bound of every launch that runs, plus the bound of the new one, would cross $80$ USD. We stop the experiment and report when the bill reaches $65$ USD.

## 9. Comparison with version 1

Issue 18 asks us to inspect the new results against version $1$. The nested split gives us a paired comparison: the $200$ cold series of version $1$ are cold in version $2$, with the same context windows and the same sales to forecast. We compare in this order:

1. **The same series, paired.** For every method, the score of version $2$ minus the score of version $1$ on the $200$ shared cold series, with the paired bootstrap of `src.evaluation`. For the network, the refit, LightGBM and Chronos-2 with cross-learning, this is the effect of a warm panel of $4{,}000$ series in place of $800$, together with the hardware and the package versions. The local models read only the context of a series, which is the same in both versions, so their difference isolates the hardware and the package versions.
2. **The new series.** The scores of version $2$ on the $800$ cold series of rank $1{,}001$ to $5{,}000$, next to those on the $200$ shared ones. These series sell less, so we compare the order of the methods and the relative differences, and not the raw scores.
3. **The claims.** The verdicts of C1 to C5 for the whole cold set of version $2$, next to those of version $1$. With $1{,}000$ cold series the intervals are about $2.2$ times narrower, so a verdict can change from "undecided" to "worse" or "better" at the same estimate. We therefore compare estimates and intervals, and we say that a result differs from version $1$ only when the interval of version $2$ excludes the estimate of version $1$.
4. **The rest.** The coverage of the $90\%$ interval, the sign and the size of the lift at full availability, the population prior of the availability factor, and the time and the cost (laptop against GPU, and what the times of this run imply for $50{,}000$ series).

No outcome is expected. LightGBM trains on five times more rows and the network on the same number of simulations, so a gain of LightGBM relative to the network would not surprise us.

## 10. Deliverables

Version $1$ stays where it is: `results/origin_<n>/`, `results/first_run/`, `results/second_run/`, `notebooks/amortized_cold_start.ipynb`, `docs/white_paper/v1/` and `docs/one_pager/v1/`.

| Deliverable | Path | How |
|---|---|---|
| Tables | `results/v2/origin_<n>/` | the runs of section 7 |
| Notebook | `notebooks/v2/amortized_cold_start.ipynb` | the jupytext source of the version $1$ notebook, with `RESULTS` at `results/v2`. The history of the three runs of version $1$ becomes a pointer to that notebook. New: the checks of section 6, the flagged series, the comparison of section 9 and the cost on the GPU. Every number in the prose is read again from the outputs |
| White paper | `docs/white_paper/v2/` | a copy of the version $1$ source and of `check_numbers.py`, which reads `results/v2` and, for the comparison, `results/`. Every number, table and comparative word goes through the check. New: the checks of section 6, a section on the scale with the comparison, and the reference to Li et al. |
| One-pager | `docs/one_pager/v2/` | a copy with the numbers of version $2$, checked by the same script |
| `README.md` | | tells the story of version $2$, links version $1$, and documents `make run` |
| `AGENTS.md` | | the paths of version $2$, the launcher and its test file |

The order of the commits follows the protocol: this plan, the code, the tables of origin $62$, the tables of each other origin, then the notebook, the white paper, the one-pager and the `README`.

## 11. Reviews

Every review is adversarial and independent of the author of the work it reads.

1. This plan, before any paid run (section 13).
2. The code, before step 2: no paid run on code nobody else has read.
3. The tables of origin $62$ and the gates, before step 6.
4. The notebook, the white paper and the one-pager against `results/v2`, with the writing rules of `AGENTS.md`, before the pull request is ready.

## 12. What is left for 50,000 series

- The fan-out of jobs over containers (pull request 7, second comment). The times of this run size it.
- The tables with one row per cold series (`scores_series`, `counterfactual`, `counterfactual_chronos`) are about $4$ MB per origin at $1{,}000$ cold series and would be ten times that. They need another home than the repository.
- The warm fit file is read once per job, and it grows to about $4$ GB.
- `score` holds every forecast in memory, about $31$ million rows at that size.
- Chronos-2 needs about $62{,}000$ forward passes, and LightGBM trains on $2.4$ million rows.
- One network for several origins, so that the training cost is paid once.

## 13. Adversarial review of revision 1 and resolutions

Engineering and cost review (`PlanReviewEng`):

| Id | Finding | Resolution |
|---|---|---|
| E1 | The rule for the number of JAX workers (`recovery` under $1.6$ times the warm fit) passes with no sharing at all: pull request 7 measured a ratio of $1.36$ with one worker | Rule deleted. Three workers stay, and `train` measures alone against shared (section 5) |
| E2 | The bounds of the cost table were computed at the rate of the request, and Modal bills the use up to $16$ cores above it and any memory | CPU and memory limits in the container, a timeout of $4$ hours, bounds at the rate of the limits (sections 5 and 8) |
| E3 | The stop at $35$ USD could not fire: nobody read the bill during the parallel runs, and the bill of the month counts another app | The bill of the app is read on a schedule, and a launch starts only if every bound fits (section 8). Not adopted: a budget of the Modal workspace, which would also stop the other app of the account |
| E4 | Three origins that never ran in a container start at once | `smoke` at the four origins, and origin $34$ starts alone (section 7) |
| E5 | The tables with one row per cold series fail the $500$ KB file check | The hook leaves out the parquet files of `results/v2/` (section 5), and the size in section 12 is corrected |
| E6 | `make run PANEL=top_1k` would replace the committed tables of version $1$ with rehearsal tables from the Volume | The launcher refuses `top_1k` (section 5) |
| E7 | The white paper and the one-pager of version $2$ were not asked for in issue 18 | Not adopted: the owner asked for the notebook, the white paper and the one-pager of version $2$ in the request that opened this work |
| E8 | Two launches of the same second share their list of passed stages, and a lost client downloads nothing | The panel and the origin are in the name of a launch, and the `README` gives the manual download (section 5) |
| E9 | Section 12 missed three needs of the full panel | Added: the memory of `score`, the time of Chronos-2, and the sampling in `checks`, which the next item solves |

Statistical review (`PlanReviewStats`), with numbers from the artifacts of version $1$ at origin $62$:

| Id | Finding | Resolution |
|---|---|---|
| S1 | The refit cannot judge the flag: it is the less calibrated method on simulations, the distance tracks how hard a series is for every method, and the flags change with the seed of the network | No combined method. Flagged and other series are compared on the coverage and the relative score of the network, per seed, and the analysis is exploratory (section 6) |
| S2 | The flag is one-sided and almost silent on real series ($0.5\%$ to $4.5\%$ flagged), while the distance of the whole set says that the real contexts differ | "Not flagged" in place of "accepted", both distributions reported, and a simulated set from a prior twice as wide with known truth (section 6) |
| S3 | $200$ draws give $201$ ranks, which do not split into $20$ equal bins: a calibrated quantity leaves the band in one case of four | Ranks among $199$ draws, and the expected number of panels outside their band is stated (section 6) |
| S4 | The gates differed from those of version $1$, and none catches a network whose posterior equals the prior | The two gates of version $1$ are back, gate 5 is new, the remedies are named, and the gates are read before any cold forecast exists (section 7) |
| S5 | The comparison with version $1$ was unpaired ($41$ to $55$ shared cold series), and verdicts move with the sample size | The split is nested, so all $200$ cold series are shared and the comparison is paired. Estimates and intervals are compared in place of verdicts (sections 4 and 9) |
| S6 | Refitting $10{,}000$ simulated series per context length does five times the work for no gain | The refit and the ranks keep $2{,}000$ series. Only the sets of simulated contexts grow with the cold set (sections 3 and 6) |
| S7 | BayesFlow's `correlation` correlates every draw with the truth, which repeats the contraction | The correlation is computed on the posterior median (section 6) |
| S8 | A few cold series belong to a product without a warm series | Stated in the scope, and counted by the `panel` stage (section 1) |
