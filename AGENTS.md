# AGENTS.md

Guidance for coding agents (and people) who work in this repository. The conventions are those of [`numpyro_forecast`](https://github.com/juanitorduz/numpyro_forecast/blob/main/AGENTS.md), reduced to what applies here. The *Writing* section below replaces the one of that file.

## What this is

A study of amortized Bayesian inference for cold-start demand forecasting on [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). A panel model is fitted with SVI on the warm series, a population prior is read from that fit, and a BayesFlow network learns the posterior of a new series from simulations of the same model. The forecasts are compared with an SVI refit, Nixtla models and Chronos-2.

The package in `src/` computes; the notebook in `notebooks/` explains and plots. `scripts/run.py` runs the stages and writes the small tables in `results/` that the notebook loads.

The study has two versions. Version $1$ is the panel of the top $1{,}000$ series (`--panel top_1k`, the default), run on a laptop: `results/origin_<n>/`, `notebooks/amortized_cold_start.ipynb`, `docs/white_paper/v1/` and `docs/one_pager/v1/`. Version $2$ is the top $5{,}000$ series (`--panel top_5k`), run on a GPU in Modal with `scripts/modal_run.py`: `results/v2/origin_<n>/`, `notebooks/v2/`, `docs/white_paper/v2/` and `docs/one_pager/v2/`. The files of version $1$ stay as they are. `docs/plan.md` and `docs/plan_v2.md` are the plans.

## Do not write what a library provides

The package is glue around libraries. Before you write a function, check that none of these has it:

- model building blocks, drivers and the sample CRPS: `numpyro_forecast` (`innovations`, `markov_series`, `predict`, `forecast`, `draw_posterior`, `eval_crps`);
- inference, simulation and transforms: `numpyro` (`SVI`, `AutoNormal`, `Predictive`, `biject_to`, `ZeroSumTransform`);
- the amortized posterior and its diagnostics: `bayesflow`;
- benchmark forecasters and quantile losses: `statsforecast`, `mlforecast`, `chronos`, `utilsforecast`;
- frames and validation: `polars`, `pandera`;
- bootstrap and parallel jobs: `scipy.stats.bootstrap`, `joblib`.

## Conventions

- **Array layout:** time at axis `-2`, the series axis at `-1`, batch axes to the left. Sales are `(time, series)`; the model inputs are `(input, time, series)` in the order of `src.names.INPUTS`.
- **Functional style:** plain functions and `NamedTuple` containers, no class hierarchy, no global state. The model is one module-level function `(covariates, data=None, *, prior, scale=None)`; bind `prior` and `scale` with `functools.partial`.
- **Function names:** a name says what the function does and to what, so that a call reads without the docstring (`sort_and_validate_forecast`, `panel_to_arrays`). A word that fits any module (`validated`, `label`) needs its object.
- **`rng_key` first:** every function that consumes JAX randomness takes `rng_key` as its first parameter, required and positional.
- **JAX first:** write the array code of `src/` with `jax.numpy`, and use `jax.jit` and `jax.vmap` on small functions in place of a Python loop over arrays of one shape. Convert to NumPy once, where polars, BayesFlow or a file takes the array. The numbers of the study stay the same bit for bit, and `jit`, `vmap` or `jnp.arcsinh` can change the last bit. Compare the new code with the sets stored in `outputs/` by exact equality before you adopt it, and where the bits change keep the old operation with a line that says why (see `network_inputs` and `simulate_training_set`).
- **No nested functions.** The import hook decorates a nested function again on every call, and a decorated nested function cannot be pickled for joblib. Use a module-level function and `functools.partial`.
- **Names:** the columns, sites, coordinates, method labels, dictionary keys and download locations of `src/` live in `src/names.py`, each as a `Final` string attribute of a plain class (`Column.DS`, `Site.LEVEL`, `Method.LIGHTGBM`). The ordered tuples built from them (`INPUTS`, `COORDINATES`, `TARGETS`) are there too. Code in `src/` imports the constant. The tests spell the stored values, to pin them. The values never change, since the tables in `results/` store them. An option of a `Literal` hint and a helper column of one module stay literals. The fields of the pandera models in `src/schemas.py` spell the columns too, so a new column goes in both files. A numeric setting stays in the module that uses it, except `DAYS_PER_WEEK` and `QUANTILES`, from which names are built.
- **Constants:** a module constant of `src/` has no leading underscore (`LINKS`, not `_LINKS`) and a docstring below it.
- **Types:** the type aliases (`Posterior`, `Information`) and the `NamedTuple` containers (`MultivariateNormalPrior`, `PanelArrays`) of `src/` live in `src/types.py`. Neither `src/names.py` nor `src/types.py` imports from the package or holds a function, so they have no test file of their own.
- **Paths:** the root of the repository is `ROOT` in `scripts/paths.py`. The folders `outputs/` and `results/` are relative to the working directory, since the tests run the stages in a temporary folder and the Modal container runs them in its Volume. A panel other than `top_1k` has a folder of its own in both (`PANEL_FOLDERS` in `scripts/run.py`).
- **Modal:** the names and the settings of the launcher (the app, the Volume, the two containers and their limits, the rates) are the named tuples of `scripts/names.py`. `scripts/modal_run.py` is the only module that imports `modal`, and it imports neither `scripts/run.py` nor JAX at module level. Its behavior is in plain functions that take the Volume and the remote call as parameters. Every stage runs in a container of its own, as soon as the stages it reads from have passed: a stage that reads a new file names the stage that writes it in `REQUIRES` of `scripts/run.py`, and the small study of `tests/test_run.py` fails when it does not. Two stages never write the same file of the Volume, as one of the two writes would be lost.
- **Integer literals:** write integers with four or more digits with underscore separators (`60_000`).
- **Runtime type checks:** `src/__init__.py` installs the jaxtyping import hook with beartype, so every function is checked at call time without a decorator. A module is only checked if it is imported inside the `install_import_hook` block: add every new module there.
- **Optional libraries:** `torch`, `chronos`, `statsforecast`, `mlforecast` and `lightgbm` are imported inside the functions that use them. `import src` must load none of them (CI checks this). LightGBM and torch must not be imported in one process on macOS: they ship two OpenMP runtimes and crash.
- **Frames:** polars only inside the package. A frame is validated against a `pandera.polars.DataFrameModel` of `src/schemas.py` where it is produced and where it is scored: `build_panel` returns a `PanelSchema` frame, every forecaster returns a `ForecastSchema` frame, and `score_forecasts` validates the forecasts it receives. Convert to pandas only at the call into a library that needs it.
- **No leaks:** a method receives the context window of a cold series and the inputs of the forecast days, never the sales of the forecast days and never the sales before the context window.
- **Train on what is served:** a benchmark that is trained on the warm series reads, in its training rows, the inputs a forecast would read under the same information set.

## Hard requirements

- Every function has complete input and return type hints, checked with `ty`.
- Every function of `src/` is public, so its name has no leading underscore. It has a NumPy-style docstring with the *Parameters*, *Returns* and *Raises* sections that apply, and at least one unit test fails when it breaks: its own, or the one of a caller that already checks it.
- **Line length:** the formatter targets 99 characters; `E501` fires above 120.
- **jaxtyping:** annotate array shapes as `Float[Array, " time series"]` with a leading space in the shape string. Take `Array` and `PRNGKeyArray` (a random key) from `jaxtyping`, and write `Float[ArrayLike, " time series"]` with `jax.typing.ArrayLike` for a NumPy or JAX argument that the function converts with `jnp.asarray`. With a shape of only `*batch` or `...` that hint also accepts a scalar, so write `Float[Array | np.ndarray, " *batch"]` there. Do not define an alias of `jax.Array`. Do not use `from __future__ import annotations`.
- **Sampled values and `ty`:** `numpyro.sample` is annotated as returning `ArrayLike`. Narrow with `jnp.asarray(numpyro.sample(...))` when the value is indexed.

## Tests

`uv run pytest` runs the suite; `make tests` runs it in parallel and keeps a test file on one worker. One test file per `src` module, with the same name (`src/model.py` and `tests/test_model.py`). Five files stand apart. `tests/test_typecheck.py` checks the import hook of `src/__init__.py`. `tests/test_run.py` and `tests/test_run_leaks.py` run the stages of `scripts/run.py`. `tests/test_benchmarks_network.py` holds the test that loads the Chronos-2 weights, so that torch never shares a process with the LightGBM tests. `tests/test_modal_run.py` runs the Modal launcher with a fake Volume and a recorder of the processes.

- A test checks behavior a user of the function could get wrong or rely on: a value on rows you can check by hand, a boundary, an invariant, an error. Do not test that a function forwards its arguments, that an output is non-empty, or the text of the source.
- Before you add a test, break the code it protects and run the suite. The new test must fail, and if an existing test fails too, you do not need the new one. Do not test what a library does or repeat a declaration (the range of a schema column), and add a parameter case only for a new path or a boundary.
- Tests run on small generated panels. They download nothing. A test that needs model weights is marked `network` and runs only with `uv run pytest --network`.
- Test files carry no explanatory comments: the name of the test and, when needed, its docstring say what it checks.

## The study protocol

- The study has four forecast origins (`CONFIGS` in `scripts/run.py`). Design choices are made at the development origin (`--origin 62`). At the other origins a stage runs once: `scripts/run.py` refuses to run it again without `--force`. Every stage run adds a line to the `runs.jsonl` of the origin (`results/origin_<n>/`, or `results/v2/origin_<n>/` for version $2$), which is committed. After a failure, run the remaining stages one by one (`uv run python scripts/run.py <stage> --origin <n>`): `make study` starts again at `panel` and is refused there. On Modal, `make run ORIGIN=<n> STAGES="<the stages that are left>"` does the same.
- A run on Modal costs money. Rehearse the launcher first (`make run PANEL=smoke ORIGIN=<n>`), set the limits of the containers in `scripts/names.py` before the first stage, give every launch a budget (`BUDGET=<usd>`, which the driver enforces on Modal at the limits of the containers), and read the bill of the app when a launch ends (`uv run modal billing report`). A change of `scripts/names.py` is a change of the code: every stage of the origin runs again. The driver of a launch runs on Modal, so the launch goes on when its local client stops: check `uv run modal app list` before you launch again, and fetch the tables by hand (`uv run modal volume get amortized-stockout-study-v3 results/v3/origin_<n> results/v3/`). `results/v2/billing.json` and `results/v3/billing.json` hold the bill of each version, one entry per launch, written by hand from `modal billing report --json` and `modal app list --json`.
- The order is kept in the history. Commit the plan (`docs/`) first, then the code, then the tables of the development origin, then the tables of each other origin in a commit of its own, then the notebook and the README.
- Every stage records the commit and the configuration it ran with. `score` refuses to write the tables when a record is missing or when the stages disagree, so commit before you run a stage whose results you keep.
- A change to a benchmark is one of two kinds. A correctness fix (the benchmark did not get what a forecast is served) is adopted whatever it does to the score, and its effect is reported. A variant is added as a row of its own at every origin. It does not replace a row.
- Every number in the notebook and in the README is read from `results/`. After a new run, read the outputs again and correct the prose.
- Report every method and every claim of the notebook's *Claims* section, whatever the outcome, for every origin and both information sets. A statement without an origin needs the same verdict at every origin.

## The notebook

Write `notebooks/<name>.py` in the jupytext `py:percent` format, then convert and execute it with `uv run jupytext --to notebook --execute notebooks/<name>.py`. Once the `.ipynb` exists, edit the `.py` script, write it back with `uv run jupytext --update --to notebook notebooks/<name>.py`, which keeps the cell ids, and execute the notebook with `make notebook` (the notebook of version $2$, `notebooks/v2/amortized_cold_start.ipynb`). Only the executed `.ipynb` is committed.

- `az.style.use("arviz-darkgrid")`. Multi-panel figures use `layout="constrained"`.
- No `print` in code cells, no `plt.show()`, no global `pl.Config` calls. Put a summary number in the title or as an annotation of the figure it describes. A short preview of a table (`df.head()`) is fine: round its numbers and keep it short.
- Define a function in the cell of its first use. Every `for` loop has a blank line before and after it.
- The notebook loads results. It does not fit a model.
- Every code cell gets a one-sentence lead-in that says what we do and why. The setup cell under `## Prepare Notebook` needs none. Explain a code idea the reader needs and how to read a figure with a non-standard encoding, and leave out what the plotting call does.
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

These rules apply to the markdown cells of the notebook, to `README.md`, to `docs/` and to the text of a pull request. The text to match is the white paper, `docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.qmd`. Before you write prose, read its *Introduction* and the part of *Results* closest to your topic. Before you commit, put each paragraph you wrote next to one of its paragraphs.

The voice comes from three posts of the author: [Demand Forecasting with Censored Likelihood](https://juanitorduz.github.io/demand/), [Probabilistic Time Series Analysis](https://www.pymc-labs.com/blog-posts/probabilistic-forecasting) and [Cohort Revenue & Retention Analysis](https://www.pymc-labs.com/blog-posts/cohort-revenue-retention). Read the first one for how a notebook leads into a code cell. Where a post, a checklist of AI patterns or the `AGENTS.md` of `numpyro_forecast` disagrees with the paper, the paper wins.

Four mechanical rules hold everywhere:

- Use a comma, a colon, parentheses or a new sentence where an em-dash or a semicolon would go. The text has neither. A colon introduces a list or a single explanation.
- Write one line per paragraph and one line per bullet. Code blocks, tables and lists keep their line breaks.
- Use American English spelling.
- Cite only sources that exist, link each one inline and check its URL.

### Voice

- Use "we" for what the text does, "let's" for transitions and "you" for advice ("We would expect", not "One would expect"). The passive is fine when the actor does not matter ("the prior learned from the warm series").
- A sentence carries a claim together with its reason or its consequence ("as", "since", "so"). A paragraph has one to four sentences, and at most two of them open with a connective ("In practice", "For example", "Hence", "However", "Overall"). The others open with their subject or with the context that links them to the sentence before ("With $3$ days of context", "At origin $34$"). Every sentence has a subject and a verb.
- A connective does its job: "Hence" draws a consequence, "In other words" restates, and "on the other hand" opposes two things. Each of "Note that", "In other words", "Recall that", "that is,", "whereas" and "which is why" appears at most once per `##` section.
- A count that the text announces ("three reasons") matches what follows. A summary says what we saw ("We saw that", "We also saw"), in place of "First" to "Fifth".
- Keep one "of" per noun phrase, and use a compound, a possessive or a participle for the rest ("each series' scale", "the network's forecast", "the discount and promotion effects").
- Use the terms of the field (censored demand, baseline, covariates, global model), the precise statistical term ("right-skewed", "a point mass at zero") and the simplest term of the domain ("the next two weeks", not "a horizon of $14$ steps"). Explain a technical phrase at its first use, and keep one name per thing after its definition: the warm series are "the warm series" from then on. Write "the data is".
- In prose a method has its plain name (the network, the refit, the refit with the base prior, LightGBM, Chronos-2). Its label goes in backticks where the text points at a row or a legend entry (`amortized`, `svi (population prior)`, `svi (base prior)`). The two refits are named by their prior, and "the refit" alone is the one with the population prior.
- Say plainly what a number shows, once the number is there (the paper does it once, with "which is good!" after the comparison with the refit). "As expected" needs the expectation earlier in the text (a claim of *Claims*, a property of the model). Hedge a cause that no output tests ("consistent with", "the likely reason"). Every judgment has a number or an output behind it, and an adjective replaces a number only when the table or the figure next to it shows that number. Use modest verbs ("check", "confirm", "see", "support") and at most two exclamation marks per text.
- Every sentence says something about the problem, the model or the result, in plain verbs ("makes the forecast worse", not "pulls the forecast the wrong way"), without hype words and without emoji. A result is stated once, as a plain statement with its evidence.
- Data, a model, a table and a method do not "say", "tell us", "claim" or "know" anything. State the fact and what it rests on ("the population prior lowers the score of the refit by $3.5\%$ to $10.1\%$", not "what the warm series say about a new one matters").
- When you rewrite a text, keep its claims, their scope and the strength of its hedges, and add no judgment.
- A full question and its answer is fine a few times per text. A side note opens with `**Remark:**`.

### Prose

- The introduction is one connected story. It goes from the general problem and its place in a business to a concrete case, then to why it is hard, the key references, what the text does, what it keeps simple on purpose and what it assumes of the reader. It states the estimand and the method before any math or code.
- Introduce a concept before the text uses it, or point to the section that defines it. When a later section uses a metric again, recall it in one sentence (the CRPS, lower is better).
- Justify a claim that is not obvious in one or two steps, or cite its source. When a check fails or a figure shows a pattern, explain why. Read the sign or size of a parameter in domain terms (an availability floor $\rho_s$ near zero means a day without stock sells almost nothing).
- Give a small worked example or plot before you use a concept on the data, and explain the idea of a non-trivial function in the markdown cell above it. Motivate a step by what it shows the reader.
- A variant we do not study gets one sentence at most. Link background with "For more details, see ..." (the `numpyro_forecast` fresh retail stockout example, an introduction to SVI) instead of explaining it again.

### Lists and Tables

- Reasons and the reading of a figure or a table are paragraphs. The notebook's *Key Findings*, the findings that close an introduction and the conclusions of the paper are lists. The conclusions of the paper open with the key takeaway in a short paragraph, and each item of the list is one to three sentences.
- Use a list where the items are parallel and the reader looks them up: steps in order (numbered), the parts of a design, the methods, the assumptions, the limitations, the next steps. An item is made of full sentences, and the first one holds the claim with its evidence ("The network can replace the refit: its forecasts are as accurate at the four forecast dates"). When you remove a bold lead, merge what it says into that sentence.
- Bold only a term that an item defines (`- **Context.** A method sees only the last $k$ days of a cold series.`) or a label that the text refers to (C1 to C5). The findings that close the introduction of the paper also bold their key words, where they sit in the sentence and not as a lead.
- In the paper and the `README`, put results in a table with the origins as columns, and keep the same methods in every table of scored results. A table of the main text holds only the results that the text reads, and the other cuts go to the appendix with one table per cut. Fix the rows and the rule for bold before you compute the table (the lowest score of a column, a difference that is decided), and decide bold on the unrounded values. The caption says what bold means, what it does not mean and which series and days the rows cover. The notebook shows its tables as polars frames, without bold.
- Right after every figure and table of results in the main text, a short paragraph opens with the takeaway (a trend, a pattern, a consequence) and gives the number that carries it. The table or the figure reports the values and the prose reads them: a sentence holds at most two results, where a range counts as one and a label (an origin, a context length) does not count. The takeaway is never invented.

### Math

- Define every symbol in prose before its display formula, and the estimand before the estimator.
- One letter means one thing: $k$ is the context length everywhere. The indices show how a symbol varies ($\rho_s$ differs by series). Use the notation of the field and relate it to the notation of the key reference.
- Write the data generating process of every model as a LaTeX block, and tie each formula to the code that implements it: `src/model.py`, `panel_model`, the transforms in `unpack_series_parameters`, the links in `LINKS`.
- Put integrals and multi-step derivations in display math, one formula per line, with no blank line inside an `align*` block.
- Write distributions as `\text{Normal}` (also `\text{LogNormal}`, `\text{MultivariateNormal}`). Use `\text{E}` for expectations, `\text{P}` for probabilities, `\perp` for independence and `\mid` for conditioning.
- Add a short remark for a natural variant of a formula.

### Formatting

- Write a quantity in digits and in math mode: a measurement, a parameter value, a count that the design or a table holds (`$90\%$` interval, `$200$` cold series, `$3$` days of context, `$10{,}000$` resamples, with thousands grouped by `{,}`). A small count of things that the sentence names stays a word ("two patterns", "at three origins"). Percentages and interval levels are in LaTeX in plot labels too. Dates stay plain (2024-04-27).
- Show the arithmetic behind a derived count, for example where the $20$ coordinates of $u_s$ come from.
- Column, variable, parameter, function and class names go in backticks (`availability`, `discount_magnitude`, `log_scale`, `unique_id`, `AutoETS`).
- Use italics for a single word and for the name of a section ("*Calibration over the horizon* counts those cells."). Bold a new term where it is defined (the **context window**, the **population prior**). In a paragraph nothing else is bold, except the `**Remark:**` that opens a side note.
- Ground a modeling decision in a linked paper or post, and quote the passage in a `>` block when it carries the argument.

### Structure

- Notebook headings are short Title Case noun phrases of one to four words, without numbers. An H2 has no question, no "vs" and no colon subtitle.
- The notebook follows this skeleton: intro, `## Prepare Notebook`, data, model, the amortizer and its diagnostics, forecasts and scores, `## Claims`, `## Conclusion` (with `### Key Findings`, `### Model Limitations` and `### Recommendations`), `## Next Steps`, `## Appendix`, `## References`.
- Split a long section into `###` subsections. A section that introduces a concept starts with what it is and why we care, and it may end with a transition when the next step is not obvious.
- After the problem, the intro gives a numbered outline. Each item is a sentence that names its section in italics, as the six questions of the paper do.
- Each section holds one idea, in the order a reader needs it. Remove a section, figure or paragraph that adds nothing, including a figure without a takeaway.
- Keep the compared methods in one order everywhere (lists, tables, legends, colors): the order in which the notebook introduces them. The paper has one exception: where it introduces the methods (the steps of the introduction, the list that defines them), it goes from the simplest method to the one that builds on it (the refit before the network).
- *Key Findings* say what we saw in this study and what follows from it ("the comparison changes with the origin, so we need several origins to compare methods"), and the numbers stay in *Claims*. *Key Findings* and *Model Limitations* are bullet lists, and *Recommendations* and *Next Steps* are numbered lists.
- Technical cross-checks (the recovery run on a simulated panel) go in `## Appendix`, and the main text points to them.

## The white paper

Each version has its paper: `docs/white_paper/v1/` and `docs/white_paper/v2/` hold the Quarto source and its PDF. The comments at the top of the `.qmd` say how to render it and how its figures and tables are built. Copy an existing table when you add one, as a pandoc pipe table cannot float and leaves the rest of its page empty.

- The numbers and the tables are typed into the source. Before you commit, run `uv run python docs/white_paper/v2/check_numbers.py` (and the one of `v1/` when you touch version $1$): it recomputes each number, each table and each comparative word ("mostly", "never") from `results/`. With `--tables` it prints the lines of every table. The check of version $2$ reads `results/v2/`, and `results/origin_<n>/` for the comparison of the two versions.
- Check every page of the render with `uv run python docs/white_paper/v2/check_numbers.py --pages`: the largest blank gap of a page is at most a quarter of the text height, except on the last page, and no table is split.
- The paper names a section as "the [*Amortization*](#sec-amortization) section", with a link. A heading that starts with "The" loses its article in the mention ("the *Availability Factor* section").
- Accuracy is one dimension of the comparison, next to what we can read from the parameters of a method and to how it answers a question about an intervention. A verdict is about accuracy alone, so do not write that a method "wins".
- The paper opens with an abstract (`abstract:` in the header): one paragraph that opens with what we study ("We study ..."), and then gives the need behind it, the results with their limits and the takeaway. The cap of four sentences per paragraph does not apply to it.
- The caption of a table is below the table, as that of a figure (`tbl-cap-location: bottom`).
- The paper has an unnumbered *References* section before the *Appendix*, with one line per source that the text cites. Check the first author of every reference against its source.
- The two diagrams are TikZ pictures in the `.qmd`, in the first colors of the `arviz-darkgrid` palette. The figures of results come from the notebook.
- `docs/one_pager/v1/` and `docs/one_pager/v2/` each hold a one-page pitch of their paper: the amortized model is the best balance of accuracy, interpretability, coverage and forecasts for a short history, and not the most accurate method at every date. It has short sentences of its own, and it claims nothing that the paper does not support. `check_numbers.py` builds the rows of its table and its sentences with a result from `results/`, so change both together (with `--pages`, it checks that the page is still one). Its second figure is the bottom row of the paper's figure of the counterfactuals: when that figure changes, set the crop again (`\onlylifts`). The `README` shows the page of version $2$ as an image (`docs/images/one-pager-v2.png`) and tells the same story: render with `make one-pager`, which updates the image, and correct the text of the `README`, as no check compares the two.

## Commands

```bash
make setup                # uv sync --extra all
make prek                 # ruff, ty and the file checks
make tests                # pytest in parallel
make study ORIGIN=62      # every stage of scripts/run.py for one origin (34, 48, 62 or 76)
make study ORIGIN=76 FORCE=1   # run again an origin whose results have been seen
make run ORIGIN=62 BUDGET=9    # every stage of one origin of the top 15,000 series in Modal, within 9 USD
make run PANEL=smoke ORIGIN=62 # a rehearsal of the launcher in minutes, whose tables mean nothing
make notebook             # execute the notebook from results/
make one-pager            # render the one-pager and its image in the README
```

`make help` lists the targets.
