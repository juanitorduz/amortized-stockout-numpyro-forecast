# Project notes for the factory

Every factory agent reads this file after `AGENTS.md` or `CLAUDE.md`. Keep it short: an agent reads all of it on every step.

## What this project is for

A study of amortized Bayesian inference for cold-start demand forecasting on FreshRetailNet-50K. The package in `src/` computes (data, model, SVI, BayesFlow amortizer, benchmarks, scoring), `scripts/run.py` runs the study stages and writes the small tables in `results/`, and the notebook in `notebooks/` loads those tables and plots them.

A good job is a small change to `src/`, `scripts/run.py`, `tests/` or the docs that follows the conventions of `AGENTS.md` and is tested on small generated panels. A job never runs a study stage (`make study`, `make pool`, `scripts/run.py <stage>`): the stages download the data, take hours and append to the tracked `results/*/runs.jsonl`. A job never edits the tables in `results/` by hand. Those come from runs a person makes under the study protocol of `AGENTS.md`.

## Setting up a fresh worktree

1. `uv sync --frozen --extra all` (the same as `make setup`, with the lock held). Python 3.14.

The repo installs no git hooks. Run the lint command below before you commit, then commit with `uv run git commit -m "<message>"`, so a prek hook that someone installs later finds its tools.

## Commands

- Lint the changed files (ruff check with `--fix`, ruff format, ty, file checks): `uv run prek run --from-ref origin/main --to-ref HEAD`. All files: `make prek`.
- Run one test file: `uv run pytest tests/test_model.py`. Leave out the slow pipeline tests with `-m "not slow"`. Never pass `--network`: those tests download the Chronos-2 weights.
- Import isolation (no benchmark library loads with `import src`): `make isolation`.
- Notebook: edit `notebooks/<name>.py` (jupytext `py:percent`), then `uv run jupytext --to notebook --execute notebooks/<name>.py`. `make notebook` executes the committed notebook again from `results/`. Only the `.ipynb` is committed.

## Modeling hot spots

Where a small change gives wrong numbers:

- **Array layout.** Time at axis `-2`, series at axis `-1`. Sales are `(time, series)`; model inputs are `(input, time, series)` in the order of `src.names.INPUTS` (availability, the features, then the weekday dummies). `panel_model` slices `covariates` by position, so a reordered `INPUTS` or a swapped axis broadcasts without an error.
- **Parameterization.** `src.model` samples one unconstrained vector `u` per series from a `MultivariateNormal` prior and maps it in `unpack_series_parameters`: `biject_to(positive)` for scales, `biject_to(unit_interval)` for damping and the availability floor, `ZeroSumTransform` for the weekday effects. The prior is stated through the links in `LINKS` (identity, log, logit). A new coordinate goes into `src.names.COORDINATES`, `unpack_series_parameters` and `base_prior` together; `src.names.TARGETS` follows `COORDINATES`. A prior is stated on the unconstrained scale: check what it implies in sale units.
- **Scale.** The observation mean and noise are multiplied by the series scale. `scale=None` means the log scale is the first coordinate of `u`. The same scale must be used at fit and at forecast.
- **Availability.** Stockouts enter through `availability_factor`, on the mean and on the noise. A method reads, in its training rows, the availability a forecast would read under the same information set (`AGENTS.md`, "Train on what is served").
- **Leaks.** A method gets the context window of a cold series and the inputs of the forecast days only. Whatever is read from the warm series is read before the origin. `tests/test_run_leaks.py` guards this.
- **Seeds.** Every random function takes `rng_key` first. `scripts/run.py` derives each job's key in `job_key` from the origin and the index of the stage in `STAGES`: inserting or reordering a stage changes the seeds, and so the results, of every later stage.
- **Sample CRPS and quantiles.** `numpyro_forecast.eval_crps` and `src.evaluation.quantile_forecast` take draws on the leading axis, `(draws, time, series)`. Sales draws are clipped at zero before they are scored. `src.evaluation.paired_bootstrap` keeps both methods on the same resample of clusters; `AGENTS.md` names the cluster and the interval the study uses.
- **Tests.** Tests run on the small generated panels of `tests/conftest.py`, with a few hundred SVI steps. No test may fit on the real data or train a network for long. The tests marked `slow` (in `tests/test_run.py` and `tests/test_run_leaks.py`) run the pipeline stages: include them in a test scope only when the branch touches `scripts/run.py`.

The diagnostics that count, with the values that are good enough (`docs/plan.md`, milestones M2 and M3). The stages compute them on the real data; a job does not run them, and the reviewer checks that a branch does not change how they are computed without saying so:

- Warm SVI fit converged: the relative change of the loss over the last $5\%$ of steps (`loss_change` in `scripts/run.py`) is near zero, and its sample CRPS beats seasonal naive at the development origin.
- Amortizer: validation loss within $2\%$ of training loss; on 2,000 held-out simulations per evaluated `k`, calibration error (`bayesflow.diagnostics.metrics.calibration_error`) below 0.05 for every target. Posterior contraction is reported.
- Forecast calibration: coverage of the central $90\%$ interval and PIT, by horizon tercile (days 1 to 5, 6 to 10, 11 to 14) and by availability stratum.
- Recovery run: fitted against true dynamics scales on a simulated panel. Level and launch effect are collinear in every cold window, and scale and level form a ridge, so per-parameter recovery of those is not interpretable.
