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

`uv run pytest` runs the suite; `make tests` runs it in parallel and keeps a test file on one worker. One test file per `src` module, with the same name (`src/model.py` and `tests/test_model.py`). Four files stand apart. `tests/test_run.py` and `tests/test_run_leaks.py` run the stages of `scripts/run.py`. `tests/test_benchmarks_network.py` holds the test that loads the Chronos-2 weights, so that torch never shares a process with the LightGBM tests. `tests/test_modal_run.py` tests the Modal launcher `scripts/modal_run.py` with a fake Volume and a recorder of the processes.

- A test checks behavior a user of the function could get wrong or rely on: a value on rows you can check by hand, a boundary, an invariant, an error. Do not test that a function forwards its arguments, that an output is non-empty, or the text of the source.
- Tests run on small generated panels. They download nothing. A test that needs model weights is marked `network` and runs only with `uv run pytest --network`.
- Test files carry no explanatory comments: the name of the test and, when needed, its docstring say what it checks.

## The study protocol

- The study has four forecast origins (`CONFIGS` in `scripts/run.py`). Design choices are made at the development origin (`--origin 62`). At the other origins a stage runs once: `scripts/run.py` refuses to run it again without `--force`. Every stage run adds a line to `results/origin_<n>/runs.jsonl`, or to `results/full/origin_<n>/runs.jsonl` for the full panel (`--panel full`), and both logs are committed. After a failure, run the remaining stages one by one (`uv run python scripts/run.py <stage> --origin <n>`): `make study` starts again at `panel` and is refused there.
- The order is kept in the history. Commit the plan (`docs/`) first, then the code, then the tables of the development origin, then the tables of each other origin in a commit of its own, then the notebook and the README.
- Every stage records the commit and the configuration it ran with. `score` refuses to write the tables when a record is missing or when the stages disagree, so commit before you run a stage whose results you keep.
- A change to a benchmark is one of two kinds. A correctness fix (the benchmark did not get what a forecast is served) is adopted whatever it does to the score, and its effect is reported. A variant is added as a row of its own at every origin. It does not replace a row.
- Every number in the notebook and in the README is read from `results/`. After a new run, read the outputs again and correct the prose.
- Report every method and every claim of the notebook's *Claims* section, whatever the outcome, for every origin and both information sets. A statement without an origin needs the same verdict at every origin.

## The notebook

Write `notebooks/<name>.py` in the jupytext `py:percent` format, then convert and execute it with `uv run jupytext --to notebook --execute notebooks/<name>.py`. Once the `.ipynb` exists, edit the `.py` script, write it back with `uv run jupytext --update --to notebook notebooks/<name>.py`, which keeps the cell ids, and execute the notebook with `make notebook`. Only the executed `.ipynb` is committed.

- `az.style.use("arviz-darkgrid")`. Multi-panel figures use `layout="constrained"`.
- No `print` in code cells, no `plt.show()`, no global `pl.Config` calls. Put a summary number in the title or as an annotation of the figure it describes. A short preview of a table (`df.head()`) is fine: round its numbers and keep it short.
- Define a function in the cell of its first use. Every `for` loop has a blank line before and after it.
- The notebook loads results. It does not fit a model.
- Read every number in the prose from the executed outputs, and read the prose again after every rerun. Every claim about the results is visible in a figure, a table or an `assert`. A claim from theory needs a derivation or a citation instead.
- Treat a question in a review as a question. Check it, and push back with the reason when the suggestion does not hold. Put the answer in the notebook only when the reader needs it.

### Plots

- Titles are bold and size 18: `fig.suptitle("...", fontsize=18, fontweight="bold")`. A summary number can go in the title through an f-string. Do not put a count of draws or series in a title.
- Prefer the arviz plot functions over hand-made matplotlib versions, and seaborn for bar plots (`sns.barplot` with `hue_order`, `palette` and `errorbar=None`) and heatmaps. Do not draw error bars on a bar plot: show the distribution or a forest plot instead.
- Build the legend from labeled artists and put it below the axes, outside the plot area: `fig.legend(loc="outside lower center", ncol=...)`. No legend title. A figure does not rely on the legend of another figure.
- Use the default matplotlib color cycle (`C0`, `C1`, ...). Give each method one color in the whole notebook, kept in a dict, and do not use that color for another meaning. Do not use gray for data: the `arviz-darkgrid` background is gray.
- Draw a time series as a line, not as points. Stack panels that share the x axis with `nrows=2, ncols=1, sharex=True`, and use `col_wrap=3` when a grid gets too wide.
- Format percentage axes with `PercentFormatter(xmax=1, decimals=0)` and count axes with `MaxNLocator(integer=True)`. Put numeric values on a numeric axis, not on evenly spaced categories. Add bar labels only when the values matter (`ax.bar_label(bars, fmt="{:,.0f}")`).
- Keep the default font sizes of legends, labels and ticks. Keep the `;` at the end of every plot cell.

## Writing

These rules apply to the markdown cells of the notebook, to `README.md` and to `docs/`. The baseline is ASD-STE100 simplified technical English: short sentences, active voice, one idea per sentence, the same word for the same thing.

- No em-dashes. Use a colon, a comma, parentheses or a new sentence, whichever reads most cleanly.
- No hard line breaks in prose. Write one line per paragraph and one line per bullet. Code blocks, tables and lists keep their line breaks.
- Use American English spelling.
- No fake citations. Cite only sources that exist, link each one inline and check its URL.

### Prose

- Write in the voice of the existing notebook: succinct, precise, no hype, no jokes, no metaphors. The model sentence comes from its intro: "For a new series the network returns posterior draws of its parameters and current state in a fraction of a second, and the model turns them into a forecast."
- The introduction is one connected story: a concrete case of the problem, why it is hard, the key references, what the notebook does, what it keeps simple on purpose and what it assumes of the reader. It states the estimand and the method before any math or code.
- List the assumptions and the scope as bullets, for example `- **Planned availability:** A forecast reads the mean availability of the last $7$ days of its series.`, not as one compressed sentence.
- Use the words of the domain and the simplest term ("the next two weeks", not "a horizon of $14$ steps"). Explain a technical phrase at its first use.
- Introduce a concept before the text uses it, or point to the section that defines it.
- When a later section uses a metric again, recall it in one sentence (the CRPS, lower is better).
- Justify a claim that is not obvious in one or two steps, or cite its source. When a check fails or a figure shows a pattern, explain why instead of only reporting it. Read the sign or size of a parameter in domain terms (an availability floor $\rho_s$ near zero means a day without stock sells almost nothing).
- Give a small worked example or plot before you use a concept on the data. Explain the idea of a non-trivial function in the markdown cell above it.
- Motivate a step by what it shows the reader, not by what the code needs.
- A variant we do not study gets one sentence at most. The main text draws no analogy to the API of another library and does not mention unreleased library features.
- Link background with "For more details, see ..." (the `numpyro_forecast` fresh retail stockout example, an introduction to SVI) instead of explaining it again.

### Math

- Define every symbol in prose before its display formula, and the estimand before the estimator.
- One letter means one thing: $k$ is the context length everywhere. The indices show how a symbol varies ($\rho_s$ differs by series). Use the notation of the field and relate it to the notation of the key reference.
- Write the data generating process of every model as a LaTeX block, and tie each formula to the code that implements it: `src/model.py`, `panel_model`, the transforms in `unpack`, the links in `_LINKS`.
- Put integrals and multi-step derivations in display math, one formula per line. Never write an integral inline, and never leave a blank line inside an `align*` block.
- Write distributions as `\text{Normal}` (also `\text{LogNormal}`, `\text{MultivariateNormal}`), never `\mathcal{N}`. Use `\text{E}` for expectations, `\text{P}` for probabilities, `\perp` for independence and `\mid` for conditioning.
- Add a short remark for a natural variant of a formula.

### Voice

- Use "we" for what the notebook does, "let's" for transitions and "you" for advice. Never write impersonally.
- Every code cell gets a one-sentence lead-in that says what we do and why. The setup cell under `## Prepare Notebook` needs none. Do not narrate the plotting call or restate what the code shows. Do explain a code idea the reader needs, and how to read a figure with a non-standard encoding.
- Right after every figure and table, one or two sentences or a short bullet list give the takeaway (a trend, a pattern, a consequence) and the number that carries it. They do not recite every value, and they never invent a takeaway.
- Use plain signposts ("First", "Next", "Now", "Finally", "Note that", "Recall", "In other words"). Open a paragraph with the context that leads to its step. A full question and its answer is fine a few times per notebook. A short question fragment ("Why the floor?") is not.
- End a section with a transition to the next one, not on a code detail.
- Say plainly whether a check passed, after its number ("which is good!", "quite reasonable"). Use at most one exclamation mark per section. An adjective never replaces a number that is available.

### Sentences and paragraphs

- A paragraph holds one idea in one to three sentences, about $30$ words on average. Do not pack many numbers into one sentence.
- Write several items (methods, origins, metrics) as a bullet list, and steps in order as a numbered list.
- Prefer full stops and never use a semicolon. A colon introduces only a list or a single explanation. Do not stage a reveal with a contrast and a colon, and do not write aphorisms.
- Every sentence has a subject and a verb. Do not open a paragraph with a verbless phrase and a colon. For example, "Same bar as the first run: ..." becomes "We hold the SVI refit to the same bar as the first run:".
- Do not use bold run-in pseudo-headings in a paragraph. The one exception is a side note opened with `**Remark:**`.
- Do not comment on the notebook or the writing, and do not repeat a stock sentence.
- Use modest verbs ("check", "confirm", "see", "support"), not "prove" or "certify". Write "consistent with" for a cause that no output tests.
- Use the precise statistical term ("right-skewed", "a point mass at zero").
- Use italics for a single word. Bold a new term where it is defined (the **context window**, the **population prior**). Elsewhere, bold at most one key term per sentence.
- Refer to a section by its name in italics ("*Calibration over the horizon* counts those cells.").

### Formatting

- Every number in prose is in math mode: `$90\%$` interval, `$200$` cold series, `$k = 3$`, `$10{,}000$` resamples, with thousands grouped by `{,}`. Percentages and interval levels are in LaTeX in plot labels too. Dates stay plain (2024-04-27).
- Show the arithmetic behind a derived count, for example where the $20$ coordinates of $u_s$ come from.
- Column, variable, parameter, function and class names go in backticks (`availability`, `discount_magnitude`, `log_scale`, `unique_id`, `AutoETS`).
- Ground a modeling decision in a linked paper or post, and quote the passage in a `>` block when it carries the argument.

### Structure

- Notebook headings are short Title Case noun phrases of one to four words, without numbers. An H2 has no question, no "vs" and no colon subtitle.
- The notebook follows this skeleton: intro, `## Prepare Notebook`, data, model, the amortizer and its diagnostics, forecasts and scores, `## Claims`, `## Conclusion` (with `### Key Findings`, `### Model Limitations` and `### Recommendations`), `## Next Steps`, `## Appendix`, `## References`.
- Split a long section into `###` subsections. A section that introduces a concept starts with what it is and why we care.
- After the problem, the intro gives a numbered outline whose items match the H2 headings.
- List items open with a bold lead.
- Each section holds one idea, in the order a reader needs it. Remove a section, figure or paragraph that adds nothing, including a figure without a takeaway.
- Keep the compared methods in one order everywhere (lists, tables, legends, colors): the order in which the notebook introduces them.
- *Key Findings* are general lessons that could carry over to other data, with noun-phrase leads. The numbers stay in *Claims*. *Model Limitations* is a bullet list, and *Recommendations* and *Next Steps* are numbered lists.
- Technical cross-checks (the recovery run on a simulated panel) go in `## Appendix`, and the main text points to them.

## Commands

```bash
make setup                # uv sync --extra all
make prek                 # ruff, ty and the file checks
make tests                # pytest in parallel
make study ORIGIN=62      # every stage of scripts/run.py for one origin (34, 48, 62 or 76)
make study ORIGIN=76 FORCE=1   # run again an origin whose results have been seen
make run ORIGIN=62        # every stage of one origin of the full panel, on a GPU in Modal
make notebook             # execute the notebook from results/
```

`make help` lists the targets.
