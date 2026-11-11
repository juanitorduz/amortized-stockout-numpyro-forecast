# AGENTS.md

Guidance for coding agents (and people) who work in this repository. The conventions are those of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast/blob/main/AGENTS.md), reduced to what applies here.

## What this is

A study of amortized Bayesian inference for cold-start demand forecasting on [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). A panel model is fitted with SVI on the warm series, a population prior is read from that fit, and a BayesFlow network learns the posterior of a new series from simulations of the same model. The forecasts are compared with an SVI refit, Nixtla models and Chronos-2.

The package in `src/` computes; the notebook in `notebooks/` explains and plots. `scripts/run.py` runs the stages and writes the small tables in `results/` that the notebook loads.

## Do not write what a library provides

The package is glue around libraries. Before you write a function, check that none of these has it:

- model building blocks, drivers and the sample CRPS: `numpyro_forecast` (`innovations`, `markov_series`, `predict`, `forecast`, `draw_posterior`, `eval_crps`);
- inference, simulation and transforms: `numpyro` (`SVI`, `AutoNormal`, `Predictive`, `biject_to`, `ZeroSumTransform`);
- the amortized posterior and its diagnostics: `bayesflow`;
- benchmark forecasters and quantile losses: `statsforecast`, `mlforecast`, `chronos`, `utilsforecast`;
- frames and validation: `polars`, `pandera`;
- bootstrap and parallel jobs: `scipy.stats.bootstrap`, `joblib`.

## Conventions

- **Array layout:** time at axis `-2`, the series axis at `-1`, batch axes to the left. Sales are `(time, series)`; the model inputs are `(input, time, series)` in the order of `src.data.INPUTS`.
- **Functional style:** plain functions and `NamedTuple` containers, no class hierarchy, no global state. The model is one module-level function `(covariates, data=None, *, prior, scale=None)`; bind `prior` and `scale` with `functools.partial`.
- **`rng_key` first:** every function that consumes JAX randomness takes `rng_key` as its first parameter, required and positional.
- **No nested functions.** The import hook decorates a nested function again on every call, and a decorated nested function cannot be pickled for joblib. Use a module-level function and `functools.partial`.
- **Integer literals:** write integers with four or more digits with underscore separators (`60_000`).
- **Runtime type checks:** `src/__init__.py` installs the jaxtyping import hook with beartype, so every function is checked at call time without a decorator. A module is only checked if it is imported inside the `install_import_hook` block: add every new module there.
- **Optional libraries:** `torch`, `chronos`, `statsforecast`, `mlforecast` and `lightgbm` are imported inside the functions that use them. `import src` must load none of them (CI checks this). LightGBM and torch must not be imported in one process on macOS: they ship two OpenMP runtimes and crash.
- **Frames:** polars only inside the package. A frame is validated against a `pandera.polars.DataFrameSchema` of `src.data` where it is produced and where it is scored: `build_panel` returns a `PANEL_SCHEMA` frame, every forecaster returns a `FORECAST_SCHEMA` frame, and `score_forecasts` validates the forecasts it receives. Convert to pandas only at the call into a library that needs it.
- **No leaks:** a method receives the context window of a cold series and the inputs of the forecast days, never the sales of the forecast days and never the sales before the context window.
- **Train on what is served:** a benchmark that is trained on the warm series reads, in its training rows, the inputs a forecast would read under the same information set.

## Hard requirements

- Every function has complete input and return type hints, checked with `ty`.
- Every public function has a NumPy-style docstring (ruff `D`).
- **Line length:** the formatter targets 99 characters; `E501` fires above 120.
- **jaxtyping:** annotate array shapes as `Float[Array, " time series"]` with a leading space in the shape string. Do not use `from __future__ import annotations`.
- **Sampled values and `ty`:** `numpyro.sample` is annotated as returning `ArrayLike`. Narrow with `jnp.asarray(numpyro.sample(...))` when the value is indexed.

## Tests

`uv run pytest` runs the suite; `make tests` runs it in parallel and keeps a test file on one worker. One test file per `src` module, with the same name (`src/model.py` and `tests/test_model.py`). Three files stand apart. `tests/test_run.py` and `tests/test_run_leaks.py` run the stages of `scripts/run.py`. `tests/test_benchmarks_network.py` holds the test that loads the Chronos-2 weights, so that torch never shares a process with the LightGBM tests.

- A test checks behavior a user of the function could get wrong or rely on: a value on rows you can check by hand, a boundary, an invariant, an error. Do not test that a function forwards its arguments, that an output is non-empty, or the text of the source.
- Tests run on small generated panels. They download nothing. A test that needs model weights is marked `network` and runs only with `uv run pytest --network`.
- Test files carry no explanatory comments: the name of the test and, when needed, its docstring say what it checks.

## The study protocol

- The study has four forecast origins (`CONFIGS` in `scripts/run.py`). Design choices are made at the development origin (`--origin 62`). At the other origins a stage runs once: `scripts/run.py` refuses to run it again without `--force`. Every stage run adds a line to `results/origin_<n>/runs.jsonl`, which is committed. After a failure, run the remaining stages one by one (`uv run python scripts/run.py <stage> --origin <n>`): `make study` starts again at `panel` and is refused there.
- The order is kept in the history. Commit the plan (`docs/`) first, then the code, then the tables of the development origin, then the tables of each other origin in a commit of its own, then the notebook and the README.
- Every stage records the commit and the configuration it ran with. `score` refuses to write the tables when a record is missing or when the stages disagree, so commit before you run a stage whose results you keep.
- A change to a benchmark is one of two kinds. A correctness fix (the benchmark did not get what a forecast is served) is adopted whatever it does to the score, and its effect is reported. A variant is added as a row of its own at every origin. It does not replace a row.
- Every number in the notebook and in the README is read from `results/`. After a new run, read the outputs again and correct the prose.
- Report every method and every claim of the notebook's *Claims* section, whatever the outcome, for every origin and both information sets. A statement without an origin needs the same verdict at every origin.

## The notebook

Write `notebooks/<name>.py` in the jupytext `py:percent` format, then convert and execute it with `uv run jupytext --to notebook --execute notebooks/<name>.py`. Only the executed `.ipynb` is committed. `make notebook` executes the committed notebook again from the tables in `results/`.

- One idea per section, in the order a reader needs it. The markdown cell before a figure says what is plotted; the one after says what it shows, with the numbers read from the output.
- `az.style.use("arviz-darkgrid")`. Legends outside the axes and never below the default font size. Multi-panel figures use `layout="constrained"` and a bold `suptitle`.
- No `print` in code cells, no `plt.show()`, no global `pl.Config` calls. Put a summary number in the title or as an annotation of the figure it describes.
- Define a function in the cell of its first use. Every `for` loop has a blank line before and after it.
- The notebook loads results. It does not fit a model.

## Writing

- No em-dashes. Use a colon, a comma, parentheses or a new sentence.
- No hard line breaks in prose: one line per paragraph, one line per bullet.
- Name distributions explicitly in formulas: $\text{Normal}(\mu, \sigma)$.
- Write percentages and interval levels in LaTeX in notebook prose and in plot labels: $90\%$.
- American English spelling. Short sentences, one idea each. Define a term before its first use.
- State what was measured. Do not describe a result with an adjective when a number is available.

## Commands

```bash
make setup                # uv sync --extra all
make prek                 # ruff, ty and the file checks
make tests                # pytest in parallel
make study ORIGIN=62      # every stage of scripts/run.py for one origin (34, 48, 62 or 76)
make study ORIGIN=76 FORCE=1   # run again an origin whose results have been seen
make notebook             # execute the notebook from results/
```

`make help` lists the targets.
