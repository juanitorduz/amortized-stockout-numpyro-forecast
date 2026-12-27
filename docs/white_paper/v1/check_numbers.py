"""Recompute every number and every table of the white paper from results/, and check the one-pager.

Run from the repository root:

    uv run python docs/white_paper/v1/check_numbers.py            # compare with the paper
    uv run python docs/white_paper/v1/check_numbers.py --tables   # print the lines of every table
    uv run python docs/white_paper/v1/check_numbers.py --pages    # blank gap of every page of the PDF

A number that stays in the prose has one `check` with the value as printed and its `quote`: the
fragment of the source of the paper that prints the value, copied verbatim with its math markup.
The quote is a tuple when the paper prints the value in several places, and it is the wording when
the paper prints a word instead of a number ("never", "most"). The paper must hold each fragment
exactly once, or `times` times, so an edit of a number in the prose fails here. A table is built
here as the lines of a LaTeX tabular, and the tabular of the paper must equal these lines: paste
the output of `--tables` into the source, never type a row. `--pages` needs `pdftoppm` (poppler).

The rows of the table of the one-pager and its sentences with a result are built here from results/,
and the one-pager must hold each of them exactly once. Its captions are not checked.
"""

import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import zip_longest
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from scipy.special import expit
from scipy.stats import spearmanr

PAPER = Path("docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.qmd")
TEXT = PAPER.read_text()
ONE_PAGER = Path("docs/one_pager/v1/one-pager-amortized-stockout-numpyro-forecast-v1.qmd")
ORIGINS = (34, 48, 62, 76)
CONTEXTS = (3, 7, 14, 28)
REPEATED = "Chronos-2 + covariates + cross-learning, last inputs repeated"
AHEAD = "Chronos-2 + covariates + cross-learning, inputs ahead"
REFIT = "svi (population prior)"
BASE = "svi (base prior)"
FIGURE = ("amortized", REFIT, BASE, "LightGBM", REPEATED, AHEAD)
PERCENT = r"\%"
CHECKS = 0
SKIPPED: list[str] = []
FAILED: list[str] = []
# A lift is in percent. A plan of exactly 1 gives 0, which another summation order turns into -1e-16.
NEGATIVE = pl.col("lift") < -1e-9


def blank_gaps(pdf: Path, resolution: int = 50) -> list[float]:
    """Return the largest blank vertical gap of every page, as a share of the text height.

    The text block is the page without its margins of 1.7 cm and without the page number.
    """
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(  # noqa: S603
            ["pdftoppm", "-r", str(resolution), "-png", str(pdf), f"{directory}/page"],  # noqa: S607
            check=True,
        )
        gaps = []
        for path in sorted(Path(directory).glob("page-*.png")):
            page = np.asarray(Image.open(path).convert("L"))
            height = page.shape[0]
            text = page[int(0.057 * height) : int(0.918 * height)]
            rows = np.flatnonzero((text < 200).any(axis=1))
            edges = np.concatenate([[-1], rows, [len(text)]])
            gaps.append(float(np.diff(edges).max() / len(text)))
    return gaps


if "--pages" in sys.argv:
    page_gaps = blank_gaps(PAPER.with_suffix(".pdf"))
    for page_number, gap in enumerate(page_gaps, 1):
        print(f"page {page_number}: largest blank gap {100 * gap:.0f}%")
    if max(page_gaps[:-1]) > 0.25:
        msg = "a page before the last one is more than a quarter empty"
        raise AssertionError(msg)
    one_pager_pages = len(blank_gaps(ONE_PAGER.with_suffix(".pdf")))
    print(f"one-pager: {one_pager_pages} page(s)")
    if one_pager_pages != 1:
        msg = "the one-pager does not fit on one page"
        raise AssertionError(msg)
    sys.exit()


def found(pattern: str, text: str) -> str:
    """Return the first group of a pattern that the text must hold."""
    match = re.search(pattern, text)
    if match is None:
        msg = f"the pattern {pattern} is not in the text"
        raise AssertionError(msg)
    return match[1]


def table(origin: int, name: str) -> pl.DataFrame:
    """Read a result table of one origin."""
    return pl.read_parquet(Path("results") / f"origin_{origin}" / name)


def summary(origin: int, name: str) -> dict:
    """Read a JSON summary of one origin."""
    return json.loads((Path("results") / f"origin_{origin}" / name).read_text())


def check(
    claim: str,
    computed: object,
    printed: object,
    quote: str | tuple[str, ...],
    times: int = 1,
    text: str = TEXT,
) -> None:
    """Compare a computed value with the printed one and with the text that prints it.

    The text (the paper by default) must hold every fragment of the quote exactly `times` times. A
    check that fails is listed and the run goes on, so that one run shows every number to read again.
    """
    global CHECKS
    CHECKS += 1
    errors = [f"computed {computed}, printed {printed}"] if computed != printed else []
    if "--tables" not in sys.argv:  # the tables are printed before the prose is final
        errors += [
            f"the text holds {text.count(fragment)} times, not {times}: {fragment}"
            for fragment in ((quote,) if isinstance(quote, str) else quote)
            if text.count(fragment) != times
        ]
    FAILED.extend(f"{claim}: {error}" for error in errors)
    print(f"{'FAIL' if errors else 'ok  '}  {claim}: {printed}")


def span(values: list[float], digits: int) -> tuple[float, float]:
    """Return the smallest and the largest value, rounded."""
    return round(min(values), digits), round(max(values), digits)


def comparison(
    origin: int, method: str, reference: str, k: str, information: str, cluster: str
) -> tuple[float, str]:
    """Return the difference of two methods in percent of the reference score, and its verdict."""
    row = (
        table(origin, "comparisons.parquet")
        .filter(
            pl.col("method") == method,
            pl.col("reference") == reference,
            pl.col("k") == k,
            pl.col("information") == information,
            pl.col("cluster") == cluster,
        )
        .row(0, named=True)
    )
    return 100 * row["difference"] / row["reference_score"], row["verdict"]


def percents(method: str, reference: str, k: str, information: str = "planned") -> list[float]:
    """Return the difference of two methods in percent, per origin."""
    return [
        round(comparison(o, method, reference, k, information, "unique_id")[0], 1) for o in ORIGINS
    ]


def verdicts_of(reference: str, information: str, cluster: str) -> list[str]:
    """Return the verdict of the network against a reference, per origin."""
    return [comparison(o, "amortized", reference, "all", information, cluster)[1] for o in ORIGINS]


def score_by_context(origin: int) -> pl.DataFrame:
    """Return the mean score of the six methods of the scores figure by context length."""
    primary = summary(origin, "config.json")["dynamics"][0]
    return (
        table(origin, "scores_series.parquet")
        .filter(
            pl.col("information") == "planned",
            pl.col("dynamics").is_in([primary, "none", "base prior"]),
            pl.col("k").is_in(CONTEXTS),
        )
        .filter(pl.col("method").is_in(FIGURE))
        .group_by("method", "k", "seed")
        .agg(pl.col("crps").mean())
        .group_by("method", "k")
        .agg(pl.col("crps").mean())
    )


def factor(logit_floor: float, log_curvature: float, availability: float) -> float:
    """Return the availability factor in percent for a floor and a curvature on their link scales."""
    floor, curvature = expit(logit_floor), np.exp(log_curvature)
    return 100 * (floor + (1 - floor) * np.expm1(-curvature * availability) / np.expm1(-curvature))


def endpoint(origin: int) -> pl.DataFrame:
    """Return the mean score over the context lengths of every method, lowest first."""
    primary = summary(origin, "config.json")["dynamics"][0]
    return (
        table(origin, "scores_series.parquet")
        .filter(
            pl.col("information") == "planned",
            pl.col("dynamics").is_in([primary, "none", "base prior"]),
            pl.col("k").is_in(CONTEXTS),
        )
        .group_by("method", "k", "seed")
        .agg(pl.col("crps").mean())
        .group_by("method", "k")
        .agg(pl.col("crps").mean())
        .group_by("method")
        .agg(pl.col("crps").mean(), pl.len().alias("contexts"))
        .filter(pl.col("contexts") == len(CONTEXTS))
        .sort("crps")
    )


def coverage(origin: int, *by: str) -> pl.DataFrame:
    """Return the coverage of the network's interval under the plan, by context length and more."""
    primary = summary(origin, "config.json")["dynamics"][0]
    return (
        table(origin, "scores_horizon.parquet")
        .filter(
            pl.col("information") == "planned",
            pl.col("method") == "amortized",
            pl.col("dynamics") == primary,
            pl.col("k").is_in(CONTEXTS),
        )
        .group_by("k", *by)
        .agg((pl.col("covered").sum() / pl.col("cells").sum()).alias("coverage"))
    )


timings = {o: summary(o, "timings.json") for o in ORIGINS}
training = {o: summary(o, "training.json")["base"] for o in ORIGINS}
config = {o: summary(o, "config.json") for o in ORIGINS}
panel = {o: summary(o, "panel.json") for o in ORIGINS}

# Introduction, Methods and The Dataset
check(
    "refit, one series (s)",
    span([timings[o]["1_series"]["svi"] for o in ORIGINS], 1),
    (2.3, 2.7),
    "takes between $2.3$ and $2.7$ seconds",
)
check(
    "the network against the refit, series resampled",
    verdicts_of(REFIT, "planned", "unique_id"),
    ["better", "better", "better", "better"],
    'With the series resampled, the verdict is "better" at every origin',
)
check(
    "series, warm, cold",
    {(panel[o]["series"], panel[o]["warm"], panel[o]["cold"]) for o in ORIGINS},
    {(1_000, 800, 200)},
    (
        "we keep the $1{,}000$ series with the highest sales before that date, as in",
        "The $800$ **warm** series keep their whole history, and the $200$ **cold** series",
    ),
)
check(
    "warm fit (steps)",
    {summary(o, "warm.json")["steps"] for o in ORIGINS},
    {60_000},
    "which takes $60{,}000$ steps",
)
check(
    "contexts, days ahead",
    {(tuple(config[o]["contexts"]), config[o]["horizon"]) for o in ORIGINS},
    {(CONTEXTS, 14)},
    ("average it over $k = 3$, $7$, $14$ and $28$", "on which we forecast the next $14$ days"),
)
check(
    "days below half availability (%)",
    span([100 * panel[o]["share_days_availability_below_half"] for o in ORIGINS], 0),
    (13, 19),
    r"below one half on $13\%$ to $19\%$ of the days",
)
check(
    "commit of the tables",
    {config[o]["commit"][:7] for o in ORIGINS},
    {"0c80db1"},
    "All the numbers come from commit `0c80db1`",
)
check(
    "median sales of a series per day, rounded",
    {round(panel[o]["scale_quantiles"]["median"]) for o in ORIGINS},
    {5},
    "A typical warm series sells about $5$ units per day",
)
check(
    "days with zero sales (%)",
    span([100 * panel[o]["share_zero_sales_days"] for o in ORIGINS], 1),
    (1.2, 1.4),
    r"only $1.2\%$ to $1.4\%$ of the days in the panel have zero sales",
)
check(
    "constant of the noise scale",
    float(found(r"BASAL_NOISE = ([0-9.]+)", Path("src/model.py").read_text())),
    0.02,
    r"\underbrace{0.02}_{\text{constant}}",
)
DATASET = (50_000, 898, 865, 90, "2024-03-28", "2024-06-25")
dataset_row = DATASET
try:
    from huggingface_hub import hf_hub_download

    parquet = hf_hub_download(
        "Dingdong-Inc/FreshRetailNet-50K",
        "data/train.parquet",
        repo_type="dataset",
        local_files_only=True,
    )
    dataset = pl.scan_parquet(parquet).select(
        pl.struct("store_id", "product_id").n_unique().alias("series"),
        pl.col("store_id").n_unique().alias("stores"),
        pl.col("product_id").n_unique().alias("products"),
        pl.col("dt").n_unique().alias("days"),
        pl.col("dt").min().alias("first"),
        pl.col("dt").max().alias("last"),
    )
    dataset_row = dataset.collect().row(0)
except OSError:  # the dataset is not in the local cache: only the text of the paper is checked
    SKIPPED.append("FreshRetailNet-50K is not in the local cache")
check(
    "the dataset",
    dataset_row,
    DATASET,
    (
        "contains $50{,}000$ daily sales series",
        "from $898$ stores. Each series covers $90$ days, from 2024-03-28 to 2024-06-25",
        "of the $865$ products in the dataset",
    ),
)

# Model Specification and Amortization
ratios = []
level_coverage = []
distances = []
simulated = []
for o in ORIGINS:
    reported = pl.col("dynamics") == config[o]["dynamics"][0]
    recovery = table(o, "recovery.parquet").filter(
        pl.col("truth") == "base", pl.col("parameter") == "drift_scale"
    )
    ratios.append(recovery.select((pl.col("fitted") / pl.col("true")).median()).item())
    calibration = table(o, "simulated_calibration.parquet").filter(
        reported, pl.col("method") == "amortized", pl.col("variable") == "demand_level"
    )
    level_coverage += (100 * calibration["coverage_90"]).to_list()
    distances += table(o, "summary_space.parquet").filter(reported)["distance"].to_list()
    simulated += table(o, "summary_space.parquet").filter(reported)["simulated_max"].to_list()
prior_76 = table(76, "prior.parquet").filter(pl.col("dynamics") == config[76]["dynamics"][0])
medians = {
    column: [
        prior_76.filter(pl.col("coordinate") == c)[column].item()
        for c in ("logit_floor", "log_availability_curvature")
    ]
    for column in ("loc", "base_loc")
}
check(
    "factor at origin 76, population prior: no stock and half availability (%)",
    [round(factor(*medians["loc"], a), 1) for a in (0.0, 0.5)],
    [4.9, 70.7],
    r"sells $4.9\%$ of the demand and a day with half availability sells $70.7\%$",
)
check(
    "factor at origin 76, base prior: no stock and half availability (%)",
    [round(factor(*medians["base_loc"], a), 1) for a in (0.0, 0.5)],
    [8.7, 81.3],
    r"under the base prior these numbers are $8.7\%$ and $81.3\%$",
)
check(
    "unknowns of a new series",
    {
        len(table(o, "prior.parquet").filter(pl.col("dynamics") == config[o]["dynamics"][0]))
        for o in ORIGINS
    },
    {20},
    "For a new series there are $20$ unknown quantities",
)
check(
    "fitted over true step scale",
    span(ratios, 2),
    (0.18, 0.31),
    "$0.18$ to $0.31$ times the true value",
)
check(
    "simulated series",
    {
        (config[o]["simulations_per_k"], config[o]["k_max"], training[o]["simulations"])
        for o in ORIGINS
    },
    {(4_096, 28, 114_688)},
    r"$28 \times 4{,}096 = 114{,}688$ series",
)
check(
    "training of one network (min)",
    span([training[o]["training_seconds_alone"] / 60 for o in ORIGINS], 0),
    (9, 9),
    "which takes about $9$ minutes on a laptop",
)
check(
    "coverage of the true demand level (%)",
    span(level_coverage, 1),
    (88.8, 91.0),
    r"in $88.8\%$ to $91.0\%$ of the series",
)
check(
    "distance of the real contexts",
    span(distances, 3),
    (0.116, 0.255),
    "at a distance of $0.116$ to $0.255$ from the simulated ones",
)
check(
    "largest distance of a simulated set",
    round(max(simulated), 3),
    0.073,
    "at most $0.073$ apart",
)

# Introduction: the findings in words
check(
    "population prior, three days, rounded (%)",
    span(percents(REFIT, BASE, "3"), 0),
    (-20, -17),
    (
        r"lowers the forecast error of the refit by $17\%$ to $20\%$",
        r"a forecast error $17\%$ to $20\%$ lower",
    ),
)
check(
    "origins where amortized is better than LightGBM",
    verdicts_of("LightGBM", "planned", "unique_id").count("better"),
    2,
    ("better than LightGBM at two of the four dates and undecided at the other two",),
)
check(
    "origins where amortized is better than both versions of Chronos-2",
    sum(
        a == b == "better"
        for a, b in zip(
            verdicts_of(AHEAD, "planned", "unique_id"),
            verdicts_of(REPEATED, "planned", "unique_id"),
            strict=True,
        )
    ),
    3,
    (
        "better than Chronos-2 at three dates but not at the earliest one",
        "better than both versions at origins $48$, $62$ and $76$",
    ),
)
check(
    "amortized against the two versions of Chronos-2, origins 48, 62 and 76 (%)",
    span([v for m in (AHEAD, REPEATED) for v in percents("amortized", m, "all")[1:]], 1),
    (-14.6, -6.0),
    r"by $6.0\%$ to $14.6\%$, and these verdicts do hold",
)
check(
    "amortized against the two versions of Chronos-2 at origin 34",
    [verdicts_of(m, "planned", "unique_id")[0] for m in (AHEAD, REPEATED)],
    ["worse", "undecided"],
    "it is not better than either version, and it is worse than the version with the inputs ahead",
)

# Results: the text
check(
    "the network against the refit, products resampled",
    verdicts_of(REFIT, "planned", "product_id"),
    ["not worse"] * 4,
    'With the products resampled it is "not worse" at all four origins',
)
check(
    "the network against the refit, realized: largest difference (%)",
    max(abs(v) for v in percents("amortized", REFIT, "all", "realized")),
    0.6,
    r"the two scores are at most $0.6\%$ apart",
)
check(
    "the network against the refit, realized, series resampled",
    verdicts_of(REFIT, "realized", "unique_id"),
    ["not worse"] * 4,
    'With the series resampled it is "not worse" at every origin',
)
check(
    "the network against the refit, realized, products resampled: undecided origins",
    verdicts_of(REFIT, "realized", "product_id").count("undecided"),
    2,
    "with the products resampled it is undecided at two origins",
)
check(
    "amortized against LightGBM, products resampled: better origins",
    verdicts_of("LightGBM", "planned", "product_id").count("better"),
    0,
    'the network is then not "better" than LightGBM at any origin',
)
check(
    "population prior, mean (%)",
    span(percents(REFIT, BASE, "all"), 1),
    (-10.1, -3.5),
    r"by $3.5\%$ to $10.1\%$ on the mean over the context lengths",
)
check(
    "population prior, three days (%)",
    span(percents(REFIT, BASE, "3"), 1),
    (-20.0, -16.8),
    r"lowers the score of the refit by $16.8\%$ to $20.0\%$",
)
check(
    "population prior, origin 34: it is worse with 14 and 28 days",
    min(comparison(34, REFIT, BASE, k, "planned", "unique_id")[0] for k in ("14", "28")) > 0,
    True,
    (
        "the population prior makes the forecast worse there with $14$ and $28$ days of context",
        "it made the forecast worse with $14$ and $28$ days of context",
    ),
)
check(
    "days after the step at origin 34",
    panel[34]["post_launch_days_before_origin"],
    4,
    ("which is only $4$ days later", "a fit that saw only $4$ days after it"),
)
no_history = {}
for o in ORIGINS:
    scores = table(o, "scores_series.parquet").filter(
        pl.col("information") == "planned",
        pl.col("k") == 0,
        pl.col("dynamics").is_in([config[o]["dynamics"][0], "none"]),
    )
    mean = dict(scores.group_by("method").agg(pl.col("crps").mean()).iter_rows())
    no_history[o] = (mean["prior"], mean["population"])
check(
    "no history: the population prior is behind the warm sales",
    [no_history[o][0] > no_history[o][1] for o in ORIGINS],
    [True] * 4,
    "Under planned availability it does not beat the empirical sales distribution of the warm series at any origin",
)
check(
    "lowest endpoint at origin 62",
    endpoint(62)["method"][0],
    "LightGBM",
    ("In fact, LightGBM has the lowest score of all methods at origin $62$",),
)
check(
    "amortized against LightGBM, three days, series resampled",
    [comparison(o, "amortized", "LightGBM", "3", "planned", "unique_id")[1] for o in ORIGINS],
    ["better", "worse", "worse", "better"],
    "the network is better at origins $34$ and $76$ and worse at origins $48$ and $62$",
)
check(
    "amortized against LightGBM, three days, products resampled",
    {comparison(o, "amortized", "LightGBM", "3", "planned", "product_id")[1] for o in ORIGINS},
    {"undecided"},
    "None of these verdicts holds once we resample the products",
)
verdicts = [v for o in ORIGINS for v in table(o, "comparisons.parquet")["verdict"]]
check(
    "verdicts, and worse verdicts",
    (len(verdicts), verdicts.count("worse")),
    (928, 21),
    'counts the $928$ verdicts of the study and lists every "worse" one: $21$ of them',
)
check(
    "worse verdicts where amortized is the method",
    sum(
        table(o, "comparisons.parquet")
        .filter(pl.col("verdict") == "worse", pl.col("method") == "amortized")
        .height
        for o in ORIGINS
    ),
    19,
    "The network is the worse method in $19$ of the $21$",
)
cold = {
    o: set(
        table(o, "scores_series.parquet")
        .filter(pl.col("method") == "amortized")["unique_id"]
        .unique()
    )
    for o in ORIGINS
}
check(
    "cold series per origin",
    {len(ids) for ids in cold.values()},
    {200},
    "the results are for the $200$ cold series of each origin",
)
shared = [len(cold[a] & cold[b]) for i, a in enumerate(ORIGINS) for b in ORIGINS[i + 1 :]]
check(
    "cold series shared by two origins",
    (min(shared), max(shared)),
    (36, 63),
    "two origins share only $36$ to $63$ of them",
)
check(
    "days of the plan",
    int(found(r"PLAN_WINDOW = (\d+)", Path("src/data.py").read_text())),
    7,
    "the mean availability over the last $7$ days of the context",
)
check(
    "quantile levels of the score",
    "QUANTILES: Final = tuple(round(0.05 * i, 2) for i in range(1, 20))"
    in Path("src/names.py").read_text(),
    True,
    r"from $19$ quantiles of each forecast, from the $5\%$ to the $95\%$ level",
)
check(
    "margin of the verdict",
    float(
        found(
            r"def comparison_verdict\(comparison: Comparison, margin: float = ([0-9.]+)\)",
            Path("src/evaluation.py").read_text(),
        )
    ),
    0.02,
    r"below $+2\%$ of the other method's score",
)
check(
    "worse verdicts at origin 34",
    table(34, "comparisons.parquet").filter(pl.col("verdict") == "worse").height,
    11,
    "$21$ of them, $11$ at origin $34$",
)
inside = 0
narrow = []
for o in ORIGINS:
    by_third = coverage(o, "tercile")
    inside += (
        by_third.group_by("k")
        .agg(pl.col("coverage").is_between(0.85, 0.95).all())
        .select(pl.col("coverage").sum())
        .item()
    )
    narrow += (
        100
        * coverage(o, "stratum").filter(pl.col("k") == 28, pl.col("stratum") == "below half")[
            "coverage"
        ]
    ).to_list()
check(
    "combinations with coverage inside 85% to 95%",
    (inside, len(ORIGINS) * len(CONTEXTS)),
    (6, 16),
    r"pass in only $6$ of the $4 \times 4 = 16$ cases",
)
check(
    "coverage below half availability, 28 days (%)",
    span(narrow, 1),
    (26.4, 56.5),
    r"they contain only $26.4\%$ to $56.5\%$ of the sales",
)
check(
    "network and refit, 200 series: median of the origins (s)",
    [
        round(float(np.median([timings[o]["200_series"][m] for o in ORIGINS])), digits)
        for m, digits in (("amortized", 1), ("svi", 0))
    ],
    [0.5, 35],
    "about half a second instead of about $35$ seconds",
    times=3,
)
check(
    "refit over network, 200 series: more than 60 times at every origin",
    min(timings[o]["200_series"]["svi"] / timings[o]["200_series"]["amortized"] for o in ORIGINS)
    > 60,
    True,
    "more than $60$ times faster than the refit",
)
once = {
    o: training[o]["simulation_seconds"] + training[o]["training_seconds_alone"] for o in ORIGINS
}
single = [
    once[o] / (timings[o]["1_series"]["svi"] - timings[o]["1_series"]["amortized"])
    for o in ORIGINS
]
batch = [
    200 * once[o] / (timings[o]["200_series"]["svi"] - timings[o]["200_series"]["amortized"])
    for o in ORIGINS
]
check(
    "networks per score",
    {config[o]["network_seeds"] for o in ORIGINS},
    {5},
    "is the mean over five networks",
)


# The offset of the intervals, the stockout days and the counterfactuals
def pooled(origin: int, information: str, method: str) -> tuple[float, float]:
    """Return the coverage of one method over all days and its nominal level, in percent."""
    primary = summary(origin, "config.json")["dynamics"][0]
    cells = table(origin, "scores_tails.parquet").filter(
        pl.col("information") == information,
        pl.col("dynamics").is_in([primary, "none"]),
        pl.col("method") == method,
        pl.col("k").is_in(CONTEXTS),
    )
    coverage = (
        cells.select(pl.col("covered").sum()).item() / cells.select(pl.col("cells").sum()).item()
    )
    clipped = (
        cells.filter(pl.col("lower_at_zero")).select(pl.col("cells").sum()).item()
        / cells.select(pl.col("cells").sum()).item()
    )
    return 100 * coverage, 100 * (0.9 + 0.05 * clipped)


check(
    "nominal coverage, planned (%)",
    span([pooled(o, "planned", "amortized")[1] for o in ORIGINS], 1),
    (91.0, 91.5),
    r"between $91.0\%$ and $91.5\%$ for the network",
)
check(
    "largest offset from the nominal coverage (points)",
    round(max(abs(c - n) for c, n in (pooled(o, "planned", "amortized") for o in ORIGINS)), 1),
    3.1,
    "off their nominal level by at most $3.1$ points",
)
below_share = []
for o in ORIGINS:
    cells = table(o, "scores_tails.parquet").filter(
        pl.col("information") == "planned",
        pl.col("method") == "amortized",
        pl.col("k").is_in(CONTEXTS),
    )
    below_share.append(
        100
        * cells.filter(pl.col("stratum") == "below half").select(pl.col("cells").sum()).item()
        / cells.select(pl.col("cells").sum()).item()
    )
check(
    "forecast days below half availability (%)",
    span(below_share, 0),
    (6, 9),
    r"which are $6\%$ to $9\%$ of the forecast days",
)


def lifts(origin: int) -> pl.DataFrame:
    """Return the lift at full availability of every cold series and method of one origin."""
    frame = pl.concat(
        [table(origin, "counterfactual.parquet"), table(origin, "counterfactual_chronos.parquet")]
    )
    totals = frame.group_by("method", "unique_id", "scenario").agg(
        pl.col("mean").sum(), pl.col("availability").first()
    )
    plan = totals.filter(pl.col("scenario") == "plan").select(
        "method",
        "unique_id",
        pl.col("availability").alias("plan"),
        pl.col("mean").alias("planned"),
    )
    full = totals.filter(pl.col("scenario") == "full availability").select(
        "method", "unique_id", pl.col("mean").alias("full")
    )
    return plan.join(full, on=["method", "unique_id"]).with_columns(
        (100 * (pl.col("full") / pl.col("planned") - 1)).alias("lift")
    )


lift = {o: lifts(o) for o in ORIGINS}


def per_origin(method: str, statistic: pl.Expr) -> list[float]:
    """Return a statistic of the lifts of one method, per origin."""
    return [lift[o].filter(pl.col("method") == method).select(statistic).item() for o in ORIGINS]


low = pl.col("lift").filter(pl.col("plan") < 0.8).median()
check(
    "context of the counterfactuals",
    {lift[o].group_by("method").len()["len"].unique().item() for o in ORIGINS},
    {200},
    "shows one series and the lift of every cold series",
)
check(
    "network, median lift below a plan of 80% (%)",
    span(per_origin("amortized", low), 1),
    (15.1, 21.6),
    (r"it rises by a median of $15.1\%$ to $21.6\%$", r"is $15.1\%$ to $21.6\%$ for the network"),
)
check(
    "LightGBM: median lift below a plan of 80%, and no negative lift there (%)",
    (
        span(per_origin("LightGBM", low), 1),
        max(per_origin("LightGBM", (pl.col("lift").filter(pl.col("plan") < 0.8) < -1e-9).sum())),
    ),
    ((12.2, 15.8), 0),
    (
        r"and $12.2\%$ to $15.8\%$ for LightGBM",
        r"the model and LightGBM agree on the direction of the effect, as neither lowers its forecast for any of them",
        r"it agrees with the model on the direction for every series with a planned availability below "
        r"$80\%$, but it lowers its forecast for some series with a higher plan",
        "so it agrees with the model on the direction for the series with a low plan but still lowers "
        "its forecast for some series with a high plan",
        "and still lowers its forecast for some series with a high planned availability",
    ),
)
check(
    "LightGBM: series with a negative lift (%), their lowest plan (%) and lowest lift (%)",
    (
        span([100 * v for v in per_origin("LightGBM", NEGATIVE.mean())], 1),
        min(per_origin("LightGBM", pl.col("plan").filter(NEGATIVE).min())) > 0.8,
        round(-min(per_origin("LightGBM", pl.col("lift").min())), 1),
    ),
    ((12.5, 45.0), True, 3.1),
    (
        r"lowers its forecast for $12.5\%$ to $45.0\%$ of the series, all of them with a plan above $80\%$",
        r"None of these forecasts falls by more than $3.1\%$",
    ),
)
examples = table(76, "example_series.parquet")["unique_id"].unique().to_list()
shown = (
    lift[76]
    .filter(pl.col("method") == "amortized", pl.col("unique_id").is_in(examples))
    .sort("plan")
    .row(0, named=True)
)
check(
    "the series of the figure, plan (%)",
    (shown["unique_id"], round(100 * shown["plan"])),
    ("119::117", 79),
    r"the cold series `119::117` of origin $76$, which has a planned availability of $79\%$",
)
# Second review: signed lifts of Chronos-2, the offsets under realized availability
one = pl.col("lift").filter(pl.col("plan") == 1)
check(
    "Chronos-2, lift with a plan of 1 (%)",
    (
        round(min(per_origin(REPEATED, one.min())), 1),
        round(max(per_origin(REPEATED, one.max())), 1),
    ),
    (-5.1, 1.5),
    r"get a lift between $-5.1\%$ and $1.5\%$",
)
realized = [
    pooled(o, "realized", "amortized")[0] - pooled(o, "realized", "amortized")[1] for o in ORIGINS
]
check(
    "offset from the nominal coverage, realized: origins 48, 62 and 76, and origin 34 (points)",
    (span(realized[1:], 1), round(realized[0], 1)),
    ((5.0, 6.8), 2.3),
    "They are $5.0$ to $6.8$ points above their nominal level at origins $48$, $62$ and $76$, "
    "and $2.3$ points at origin $34$",
)
effects = pl.concat([table(o, "simulated_calibration.parquet") for o in ORIGINS]).filter(
    pl.col("method") == "amortized",
    pl.col("variable").is_in(["effect_discount_magnitude", "effect_activity_flag"]),
)
check(
    "largest contraction of the discount and promotion effects",
    round(effects.select(pl.col("contraction").max()).item(), 2) < 0.2,
    True,
    "the posterior of these two effects is about as wide as the population prior",
)


# Second review of the paper: every table is built here and compared with the rows of the qmd
METHODS = ("amortized", REFIT, BASE, "LightGBM", AHEAD, REPEATED)
NAMES = {
    "amortized": "`amortized`",
    REFIT: f"`{REFIT}`",
    BASE: f"`{BASE}`",
    "LightGBM": "LightGBM",
    AHEAD: "Chronos-2, inputs ahead",
    REPEATED: "Chronos-2, last inputs repeated",
}
TABLES: dict[str, list[str]] = {}


def number(
    value: float, digits: int = 1, unit: str = "", *, bold: bool = False, sign: bool = False
) -> str:
    """Format a number for a table cell, in math mode and in bold on request."""
    text = (
        f"{round(value, digits) + 0.0:{'+' if sign else ''},.{digits}f}".replace(",", "{,}") + unit
    )
    return f"$\\mathbf{{{text}}}$" if bold else f"${text}$"


def ends(values: list[float]) -> str:
    """Print the smallest and the largest percentage of a list as a range."""
    return f"{number(min(values), 1, PERCENT)} to {number(max(values), 1, PERCENT)}"


def latex(text: str) -> str:
    """Turn the backticks of a label into typewriter text."""
    return re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)


def build(
    name: str,
    rows: Sequence[tuple[str, list[str] | None]],
    *,
    align: str = "r",
    corner: str = "",
) -> None:
    """Build a table of the paper as the lines of a LaTeX tabular, which Quarto puts into a float.

    The table has its natural width. The rows of a block are indented under its title.
    """
    indent = "\\quad " if any(cells is None for _, cells in rows) else ""
    width = len(ORIGINS) + 1
    lines = [
        # The cells with a verdict are wide, so their columns stand closer.
        "\\setlength{\\tabcolsep}{" + ("5pt" if align == "l" else "9pt") + "}",
        "\\begin{tabular}{@{}l" + align * len(ORIGINS) + "@{}}",
        "\\toprule",
        f" & \\multicolumn{{{len(ORIGINS)}}}{{c}}{{Origin}} \\\\",
        f"\\cmidrule(l){{2-{width}}}",
        latex(corner) + " & " + " & ".join(f"${o}$" for o in ORIGINS) + " \\\\",
        "\\midrule",
    ]
    for label, cells in rows:
        if cells is None:
            if lines[-1] != "\\midrule":
                lines.append("\\addlinespace")
            lines.append(f"\\multicolumn{{{width}}}{{@{{}}l}}{{\\textit{{{latex(label)}}}}} \\\\")
        else:
            lines.append(indent + latex(label) + " & " + " & ".join(cells) + " \\\\")
    TABLES[name] = [*lines, "\\bottomrule", "\\end{tabular}"]


def block(title: str) -> tuple[str, None]:
    """Return the row that opens a block of a table."""
    return title, None


def run_filter(origin: int, method: str) -> pl.Expr:
    """Return the filter for the rows of one method of the paper in a score table."""
    primary = summary(origin, "config.json")["dynamics"][0]
    return (pl.col("method") == method) & pl.col("dynamics").is_in([primary, "none", "base prior"])


def lowest(values: dict[str, list[float]]) -> list[str]:
    """Return the method with the lowest value, per origin."""
    return [min(values, key=lambda m: values[m][i]) for i in range(len(ORIGINS))]


def score_rows(values: dict[str, list[float]], digits: int) -> list[tuple[str, list[str]]]:
    """One row per method, with the lowest value of each origin in bold."""
    best = lowest(values)
    return [
        (NAMES[m], [number(v, digits, bold=best[i] == m) for i, v in enumerate(values[m])])
        for m in values
    ]


def verdict_cells(method: str, reference: str, k: str) -> list[str]:
    """Return the cells of a verdict row: bold when both ways of resampling decide the verdict."""
    cells = []
    for o in ORIGINS:
        percent, series = comparison(o, method, reference, k, "planned", "unique_id")
        products = comparison(o, method, reference, k, "planned", "product_id")[1]
        decided = series == products and series in ("better", "worse")
        cells.append(f"{number(percent, 1, r'\%', bold=decided, sign=True)} ({series})")
    return cells


# The panel
build(
    "tbl-panel",
    [
        ("Forecast date", [panel[o]["origin"] for o in ORIGINS]),
        (
            "Days since the jump of 2024-04-27",
            [number(panel[o]["post_launch_days_before_origin"], 0) for o in ORIGINS],
        ),
        ("Products in the panel", [number(panel[o]["products"], 0) for o in ORIGINS]),
        (
            "Series in the five largest products",
            [
                number(100 * panel[o]["share_of_series_in_top_five_products"], 0, r"\%")
                for o in ORIGINS
            ],
        ),
        (
            "Days with an availability below one half",
            [
                number(100 * panel[o]["share_days_availability_below_half"], 0, r"\%")
                for o in ORIGINS
            ],
        ),
        (
            "Days with zero sales",
            [number(100 * panel[o]["share_zero_sales_days"], 1, r"\%") for o in ORIGINS],
        ),
        (
            "Mean daily sales of the median warm series (units)",
            [number(panel[o]["scale_quantiles"]["median"], 1) for o in ORIGINS],
        ),
    ],
)


# The scores
def crps(origin: int, method: str, contexts: tuple[int, ...]) -> float:
    """Return the mean score of one method under the plan over some context lengths."""
    rows = table(origin, "scores_series.parquet").filter(
        pl.col("information") == "planned", run_filter(origin, method), pl.col("k").is_in(contexts)
    )
    return (
        rows.group_by("k", "seed")
        .agg(pl.col("crps").mean())
        .group_by("k")
        .agg(pl.col("crps").mean())
        .select(pl.col("crps").mean())
        .item()
    )


mean_score = {m: [crps(o, m, CONTEXTS) for o in ORIGINS] for m in METHODS}
short_score = {m: [crps(o, m, (3,)) for o in ORIGINS] for m in METHODS}
build("tbl-scores", score_rows(mean_score, 3))
build("tbl-scores-short", score_rows(short_score, 3))
build(
    "tbl-verdicts",
    [
        (NAMES[REFIT], verdict_cells("amortized", REFIT, "all")),
        ("LightGBM", verdict_cells("amortized", "LightGBM", "all")),
        ("LightGBM, $3$ days of context", verdict_cells("amortized", "LightGBM", "3")),
        (NAMES[AHEAD], verdict_cells("amortized", AHEAD, "all")),
        (NAMES[REPEATED], verdict_cells("amortized", REPEATED, "all")),
    ],
    align="l",
    corner="`amortized` against",
)
build(
    "tbl-prior",
    [(f"${k}$ days of context", verdict_cells(REFIT, BASE, str(k))) for k in CONTEXTS]
    + [("Mean over the four context lengths", verdict_cells(REFIT, BASE, "all"))],
    align="l",
)


# The coverage
def tails(origin: int, information: str, method: str) -> pl.DataFrame:
    """Return the interval counts of one method and information set."""
    return table(origin, "scores_tails.parquet").filter(
        pl.col("information") == information,
        run_filter(origin, method),
        pl.col("k").is_in(CONTEXTS),
    )


def share(cells: pl.DataFrame) -> float:
    """Return the share of the sales inside the interval, in percent."""
    return (
        100
        * cells.select(pl.col("covered").sum()).item()
        / cells.select(pl.col("cells").sum()).item()
    )


def above(cells: pl.DataFrame) -> float:
    """Return the share of the sales above the interval, in percent."""
    return (
        100
        * cells.select(pl.col("above").sum()).item()
        / cells.select(pl.col("cells").sum()).item()
    )


def nominal(cells: pl.DataFrame) -> float:
    """Return the nominal level of the interval, in percent."""
    return 100 * (
        0.9
        + 0.05
        * cells.filter(pl.col("lower_at_zero")).select(pl.col("cells").sum()).item()
        / cells.select(pl.col("cells").sum()).item()
    )


planned = {m: [tails(o, "planned", m) for o in ORIGINS] for m in METHODS}
offsets = {m: [share(cells) - nominal(cells) for cells in planned[m]] for m in METHODS}
closest = lowest({m: [abs(v) for v in offsets[m]] for m in METHODS})
network = planned["amortized"]
passes = {
    k: [
        coverage(o, "tercile").filter(pl.col("k") == k)["coverage"].is_between(0.85, 0.95).all()
        for o in ORIGINS
    ]
    for k in CONTEXTS
}
build(
    "tbl-coverage",
    [
        (
            NAMES[m],
            [
                f"{number(share(cells), 1, r'\%')} ({number(offsets[m][i], 1, bold=closest[i] == m, sign=True)})"
                for i, cells in enumerate(planned[m])
            ],
        )
        for m in METHODS
    ],
)
build(
    "tbl-coverage-context",
    [
        (
            f"${k}$ days of context",
            [
                number(share(cells.filter(pl.col("k") == k)), 1, r"\%", bold=passes[k][i])
                for i, cells in enumerate(network)
            ],
        )
        for k in CONTEXTS
    ],
)
build(
    "tbl-coverage-detail",
    [
        (
            "Days below half availability, $28$ days of context",
            [
                number(
                    share(cells.filter(pl.col("k") == 28, pl.col("stratum") == "below half")),
                    1,
                    r"\%",
                )
                for cells in network
            ],
        ),
        (
            "All days, recorded availability",
            [number(share(tails(o, "realized", "amortized")), 1, r"\%") for o in ORIGINS],
        ),
        (
            "Sales above the interval, all days",
            [number(above(cells), 1, r"\%") for cells in network],
        ),
    ],
)
check(
    "sales above the interval (%)",
    span([above(cells) for cells in network], 1),
    (1.0, 8.7),
    r"$1.0\%$ to $8.7\%$ of the sales are above that end",
)
check(
    "nominal level of the six methods (%)",
    span([nominal(cells) for m in METHODS for cells in planned[m]], 1),
    (90.0, 92.1),
    r"which gives $90.0\%$ to $92.1\%$",
)
stockout_misses = [
    cells.filter(pl.col("k") == 28, pl.col("stratum") == "below half") for cells in network
]
check(
    "stockout days, 28 days of context: most of the misses are sales below the interval",
    min(
        c.select(pl.col("below").sum()).item()
        / (c.select(pl.col("below").sum()).item() + c.select(pl.col("above").sum()).item())
        for c in stockout_misses
    )
    > 0.5,
    True,
    (
        "with most of the missed sales below them",
        "most of these misses are sales below the interval",
    ),
)
by_context = [
    [share(network[0].filter(pl.col("k") == k)) for k in CONTEXTS],
    [nominal(network[0].filter(pl.col("k") == k)) for k in CONTEXTS],
]
check(
    "origin 34: the coverage falls as the context grows, and ends below the nominal level",
    (
        by_context[0] == sorted(by_context[0], reverse=True),
        by_context[0][-1] < by_context[1][-1] - 5,
    ),
    (True, True),
    "its intervals get too narrow as the context grows",
)
check(
    "coverage with three days, at most (%)",
    round(max(share(cells.filter(pl.col("k") == 3)) for cells in network), 1),
    97.4,
    r"they contain up to $97.4\%$ of the sales",
)
check(
    "LightGBM: every offset is below -5 points",
    max(offsets["LightGBM"]) < -5,
    True,
    "the intervals of LightGBM are far too narrow at every origin",
)

# The lift
COUNTERFACTUAL = {"amortized": "`amortized`", "LightGBM": "LightGBM", REPEATED: "Chronos-2"}
negative = {m: [100 * v for v in per_origin(m, NEGATIVE.mean())] for m in COUNTERFACTUAL}
fewest = lowest(negative)
build(
    "tbl-lift",
    [
        block("Series with a negative lift"),
        *[
            (label, [number(v, 1, r"\%", bold=fewest[i] == m) for i, v in enumerate(negative[m])])
            for m, label in COUNTERFACTUAL.items()
        ],
        block("Median lift of the series with a plan below $80\\%$"),
        *[
            (label, [number(v, 1, r"\%", sign=True) for v in per_origin(m, low)])
            for m, label in COUNTERFACTUAL.items()
        ],
    ],
)
build(
    "tbl-lift-all",
    [
        (label, [number(v, 1, r"\%", sign=True) for v in per_origin(m, pl.col("lift").median())])
        for m, label in COUNTERFACTUAL.items()
    ],
)
check(
    "series with a negative lift: none for the network, some for the two benchmarks at every origin",
    (max(negative["amortized"]), min(negative["LightGBM"]) > 0, min(negative[REPEATED]) > 0),
    (0.0, True, True),
    ("The lift of the network is never negative", "The network has none at any origin"),
)
check(
    "Chronos-2: most lifts are positive at every origin",
    min(per_origin(REPEATED, (pl.col("lift") > 0).mean())) > 0.5,
    True,
    "its lifts are mostly positive",
)
check(
    "median absolute lift of Chronos-2: less than half that of the network at every origin",
    max(
        c / n
        for c, n in zip(
            per_origin(REPEATED, pl.col("lift").abs().median()),
            per_origin("amortized", pl.col("lift").abs().median()),
            strict=True,
        )
    )
    < 0.5,
    True,
    ("Chronos-2 moves much less", "but much smaller than those of the network"),
)
low_pairs = [
    lift[o].filter(pl.col("plan") < 0.8).pivot(on="method", index="unique_id", values="lift")
    for o in ORIGINS
]
check(
    "plan below 80%: rank correlation of the two lifts, and the share where LightGBM is smaller (%)",
    (
        span([spearmanr(f["amortized"], f["LightGBM"]).statistic for f in low_pairs], 2),
        span(
            [100 * float(np.mean((f["LightGBM"] < f["amortized"]).to_numpy())) for f in low_pairs],
            0,
        ),
    ),
    ((0.72, 0.88), (60, 97)),
    r"with a rank correlation of $0.72$ to $0.88$, and the lift of LightGBM is the smaller one for "
    r"$60\%$ to $97\%$ of them",
)
never_falls = [
    table(o, "counterfactual.parquet")
    .filter(pl.col("method") == "amortized", pl.col("scenario") != "recorded availability")
    .pivot(on="scenario", index=["unique_id", "ds"], values="mean")
    .filter(pl.col("full availability") < pl.col("plan"))
    .height
    for o in ORIGINS
]
check(
    "days on which the network forecasts less at full availability",
    never_falls,
    [0, 0, 0, 0],
    (
        "the forecast of the model never falls, by construction",
        "the forecast of the network never falls",
        "its forecast at full availability never falls",
    ),
)

# The cost
faster = all(
    timings[o][n]["amortized"] < timings[o][n]["svi"]
    for o in ORIGINS
    for n in ("1_series", "200_series")
)
check(
    "the network is the faster method",
    faster,
    True,
    "Bold marks the faster of the network and the refit",
)
build(
    "tbl-cost",
    [
        (
            "Network, $1$ new series (s)",
            [number(timings[o]["1_series"]["amortized"], 2, bold=True) for o in ORIGINS],
        ),
        ("Refit, $1$ new series (s)", [number(timings[o]["1_series"]["svi"], 1) for o in ORIGINS]),
        (
            "Network, $200$ new series (s)",
            [number(timings[o]["200_series"]["amortized"], 2, bold=True) for o in ORIGINS],
        ),
        (
            "Refit, $200$ new series (s)",
            [number(timings[o]["200_series"]["svi"], 1) for o in ORIGINS],
        ),
        (
            "Warm fit, once per origin (s)",
            [number(summary(o, "warm.json")["seconds"], 0) for o in ORIGINS],
        ),
        (
            "Simulation and training of one network, once per origin (s)",
            [number(once[o], 0) for o in ORIGINS],
        ),
        ("Break-even, new series one at a time", [number(v, 0) for v in single]),
        ("Break-even, new series in batches of $200$", [number(round(v, -2), 0) for v in batch]),
    ],
)

# The demand figure and the claims of the text on the tables
forecast_days = table(76, "cold_series.parquet").filter(
    pl.col("ds") >= pl.lit(panel[76]["origin"]).str.to_date()
)
spread = (
    forecast_days.group_by("unique_id")
    .agg(
        pl.col("availability").std().alias("spread"),
        (pl.col("availability") == 0).any().alias("empty"),
    )
    .sort("spread", "unique_id", descending=[True, False])
)
demand_ids = spread["unique_id"].head(6).to_list()
check(
    "cold series with a day without stock (%), and whether the six of the figure have one",
    (
        round(100 * spread.select(pl.col("empty").mean()).item(), 1),
        spread["empty"].head(6).all(),
    ),
    (18.5, True),
    r"each of them has at least one day without stock, as $18.5\%$ of the $200$ cold series do",
)
demand = (
    table(76, "counterfactual.parquet")
    .filter(pl.col("method") == "amortized", pl.col("unique_id").is_in(demand_ids))
    .pivot(on="scenario", index=["unique_id", "ds"], values="mean")
    .join(forecast_days, on=["unique_id", "ds"])
)
empty = demand.filter(pl.col("unique_id") == demand_ids[0], pl.col("availability") == 0).sort("ds")
check(
    "first series of the demand figure: days without stock, sales and the two forecasts",
    (
        demand_ids[0],
        [str(day) for day in empty["ds"]],
        empty["y"].sum(),
        span(empty["recorded availability"].to_list(), 1),
        span(empty["full availability"].to_list(), 1),
    ),
    (
        "63::117",
        ["2024-06-18", "2024-06-19", "2024-06-20", "2024-06-21"],
        0.0,
        (0.1, 0.1),
        (2.1, 2.4),
    ),
    (
        "the series `63::117` has no stock from 2024-06-18 to 2024-06-21. On these four days",
        "the mean of the sales forecast is about $0.1$ units per day",
        "the mean of the demand forecast is $2.1$ to $2.4$ units per day",
    ),
)
check(
    "days with a full shelf: largest gap between the two forecasts",
    demand.filter(pl.col("availability") == 1)
    .select((pl.col("full availability") - pl.col("recorded availability")).abs().max())
    .item(),
    0.0,
    "the two forecasts coincide on the days with a full shelf",
)
over = (
    demand.group_by("unique_id")
    .agg(
        (
            100 * (pl.col("full availability").sum() / pl.col("recorded availability").sum() - 1)
        ).alias("over")
    )["over"]
    .to_list()
)
check(
    "demand forecast over the sales forecast, six series (%)",
    span(over, 0),
    (27, 44),
    r"the demand forecast of the six series is $27\%$ to $44\%$ above their sales forecast",
)
over_all = (
    table(76, "counterfactual.parquet")
    .filter(pl.col("method") == "amortized")
    .pivot(on="scenario", index=["unique_id", "ds"], values="mean")
    .group_by("unique_id")
    .agg(
        (
            100 * (pl.col("full availability").sum() / pl.col("recorded availability").sum() - 1)
        ).alias("over")
    )
)
check(
    "demand forecast over the sales forecast, median of the cold series (%)",
    (over_all.height, round(over_all.select(pl.col("over").median()).item(), 1)),
    (200, 7.7),
    r"against a median of $7.7\%$ over the $200$ cold series",
)


def last_commits(stage: str) -> set[str]:
    """Return the commit of the last run of a stage at every origin."""
    commits = set()
    for o in ORIGINS:
        log = (Path("results") / f"origin_{o}" / "runs.jsonl").read_text().splitlines()
        runs = [line for line in map(json.loads, log) if line["stage"] == stage]
        commits.add(runs[-1]["commit"][:7])
    return commits


check(
    "commits of the last run of the counterfactual stages",
    {stage: last_commits(stage) for stage in ("counterfactual", "counterfactual_chronos")},
    {"counterfactual": {"0c80db1"}, "counterfactual_chronos": {"0c80db1"}},
    "All the numbers come from commit `0c80db1`",
)


def scenario_pairs(origin: int) -> pl.DataFrame:
    """Return the mean forecast under the recorded and at full availability, per method and day."""
    return (
        pl.concat(
            [
                table(origin, "counterfactual.parquet"),
                table(origin, "counterfactual_chronos.parquet"),
            ]
        )
        .filter(pl.col("scenario").is_in(["recorded availability", "full availability"]))
        .pivot(on="scenario", index=["method", "unique_id", "ds"], values="mean")
        .rename({"recorded availability": "recorded", "full availability": "full"})
        .join(
            table(origin, "cold_series.parquet").select("unique_id", "ds", "y", "availability"),
            on=["unique_id", "ds"],
        )
    )


def by_method(frame: pl.DataFrame, statistic: pl.Expr, digits: int) -> list[float]:
    """Return a statistic of the network, LightGBM and Chronos-2, in this order."""
    values = dict(frame.group_by("method").agg(statistic.alias("value")).iter_rows())
    return [round(values[m], digits) for m in ("amortized", "LightGBM", REPEATED)]


# The figure of the three methods under the recorded and at full availability
six = scenario_pairs(76).filter(pl.col("unique_id").is_in(demand_ids))
without = six.filter(pl.col("availability") == 0)
shelf = six.filter(pl.col("availability") == 1)
check(
    "six series: days without stock, their sales per day, and days with a full shelf",
    (
        without.filter(pl.col("method") == "amortized").height,
        round(
            without.filter(pl.col("method") == "amortized").select(pl.col("y").mean()).item(), 2
        ),
        shelf.filter(pl.col("method") == "amortized").height,
    ),
    (13, 0.07, 28),
    (
        "Over the $13$ such days of the six series",
        "the stores sold $0.07$ units per day on these days",
    ),
)
STOCKLESS = (
    "the mean forecast of LightGBM goes from $0.3$ units per day under the recorded availability "
    "to $4.8$ at an availability of $1$, close to the network's $0.2$ and $4.7$. "
    "The forecast of Chronos-2 stays near $4.6$ units per day in both scenarios"
)
check(
    "days without stock: mean forecast under the recorded availability (units per day)",
    by_method(without, pl.col("recorded").mean(), 1),
    [0.2, 0.3, 4.6],
    STOCKLESS,
)
check(
    "days without stock: mean forecast at an availability of 1 (units per day)",
    by_method(without, pl.col("full").mean(), 1),
    [4.7, 4.8, 4.6],
    STOCKLESS,
)
check(
    "days with a full shelf, all cold series and origins: days where the two forecasts differ",
    sum(
        by_method(
            scenario_pairs(o).filter(pl.col("availability") == 1),
            (pl.col("full") != pl.col("recorded")).sum(),
            0,
        )[1]
        for o in ORIGINS
    ),
    0,
    "On the days with a full shelf the two forecasts of LightGBM coincide",
)
lower = {
    o: by_method(
        scenario_pairs(o).group_by("method", "unique_id").agg(pl.col("full", "recorded").sum()),
        100 * (pl.col("full") < pl.col("recorded")).mean(),
        1,
    )
    for o in ORIGINS
}
check(
    "series with a lower 14-day forecast at an availability of 1 than under the recorded one (%)",
    [span([lower[o][i] for o in ORIGINS], 1) for i in range(3)],
    [(0.0, 0.0), (1.0, 17.0), (22.5, 43.5)],
    r"LightGBM lowers the $14$-day forecast of $1.0\%$ to $17.0\%$ of the series, depending on "
    r"the origin, and Chronos-2 that of $22.5\%$ to $43.5\%$. The network lowers none",
)

# The scores with three days of context, and how far apart the six methods are
context_scores = {o: score_by_context(o) for o in ORIGINS}


def scores_at(origin: int, k: int) -> dict[str, float]:
    """Return the score of the six methods of the scores figure at one context length."""
    rows = context_scores[origin].filter(pl.col("k") == k)
    return dict(rows.select("method", "crps").iter_rows())


short = {o: scores_at(o, 3) for o in ORIGINS}
ranks = {
    m: [sorted(short[o], key=short[o].__getitem__).index(m) + 1 for o in ORIGINS] for m in FIGURE
}
check(
    "three days: methods among the two lowest scores at every origin",
    [m for m in FIGURE if max(ranks[m]) <= 2],
    ["amortized"],
    (
        "the network is the only method whose score is among the two lowest at every date",
        "the network is the only method whose score is among the two lowest at every origin",
        "it is the only one whose score is among the two lowest at every origin",
    ),
)
check(
    "three days: largest gap to the lowest score of an origin (%)",
    [
        round(100 * max(short[o][m] / min(short[o].values()) - 1 for o in ORIGINS), 1)
        for m in ("amortized", REFIT, "LightGBM")
    ],
    [7.2, 12.8, 23.1],
    r"at most $7.2\%$ above the lowest score, against $12.8\%$ for the refit and $23.1\%$ for LightGBM",
)
mean_short = {m: sum(short[o][m] for o in ORIGINS) / len(ORIGINS) for m in FIGURE}
check(
    "three days: mean score over the origins, and the method with the lowest one",
    (
        [round(mean_short[m], 2) for m in ("amortized", REFIT, "LightGBM")],
        min(mean_short, key=mean_short.__getitem__),
    ),
    ([1.46, 1.48, 1.55], "amortized"),
    "it has the lowest mean over the four origins ($1.46$, against $1.48$ and $1.55$)",
)
check(
    "three days: the method with the lowest score at each origin",
    [min(short[o], key=short[o].__getitem__) for o in ORIGINS],
    [REFIT, "LightGBM", "LightGBM", "amortized"],
    "The network has the lowest score with $3$ days only at origin $76$, though: "
    "the refit is lower at origin $34$, and LightGBM at origins $48$ and $62$",
)
gaps = {
    k: [max(scores_at(o, k).values()) - min(scores_at(o, k).values()) for o in ORIGINS]
    for k in CONTEXTS
}
check(
    "gap between the highest and the lowest score at origins 48, 62 and 76: 3 and 28 days",
    (span(gaps[3][1:], 2), span(gaps[28][1:], 2)),
    ((0.35, 0.55), (0.12, 0.16)),
    "is $0.35$ to $0.55$ units with $3$ days and $0.12$ to $0.16$ units with $28$ days",
)
check(
    "the same gap at origin 34: 3 and 28 days",
    (round(gaps[3][0], 2), round(gaps[28][0], 2)),
    (0.33, 0.42),
    "from $0.33$ units with $3$ days to $0.42$ units with $28$ days",
)
check(
    "origins 48, 62 and 76: more than half of the fall of the gap is between 3 and 7 days",
    all(gaps[3][i] - gaps[7][i] > 0.5 * (gaps[3][i] - gaps[28][i]) for i in (1, 2, 3)),
    True,
    "most of this fall happens between $3$ and $7$ days",
)
check(
    "origin 34: the score of LightGBM is higher with 28 days than with 3",
    scores_at(34, 28)["LightGBM"] > scores_at(34, 3)["LightGBM"],
    True,
    "as the score of LightGBM is higher with $28$ days of context than with $3$ there",
)

# What is paid once per forecast date, and the refit on the whole history
check(
    "warm fit, simulation and training (min)",
    span([(summary(o, "warm.json")["seconds"] + once[o]) / 60 for o in ORIGINS], 0),
    (11, 12),
    (
        "After $11$ to $12$ minutes of work per forecast date",
        "which takes $11$ to $12$ minutes on a laptop",
    ),
)
check(
    "refit: origins where the whole history has a higher score than the last 28 days",
    [o for o in ORIGINS if crps(o, REFIT, (o,)) > crps(o, REFIT, (28,))],
    [34, 48, 76],
    "At origins $34$, $48$ and $76$ a refit on the whole history has a higher score",
)
check(
    "refit at origin 76: the whole history and the last 28 days",
    (round(crps(76, REFIT, (76,)), 3), round(crps(76, REFIT, (28,)), 3)),
    (1.444, 1.407),
    "($1.444$ against $1.407$ at origin $76$)",
)
check(
    "population prior against the inference method: largest difference of the network (%)",
    max(abs(v) for v in percents("amortized", REFIT, "all")),
    1.9,
    r"the network and the refit differ by $1.9\%$ at most",
)
check(
    "origin 34 passes only with 7 days of context",
    [k for k in CONTEXTS if passes[k][0]],
    [7],
    "Origin $34$ passes only with $7$ days of context",
)
check(
    "origins where Chronos-2 is closer to its nominal level than the network",
    sum(
        max(abs(offsets[m][i]) for m in (AHEAD, REPEATED)) < abs(offsets["amortized"][i])
        for i in range(4)
    ),
    3,
    "Chronos-2 is somewhat closer to its own level at three of the four origins",
)
check(
    "highest and lowest mean score: LightGBM at origins 34 and 62",
    (
        max(mean_score, key=lambda m: mean_score[m][0]),
        min(mean_score, key=lambda m: mean_score[m][2]),
    ),
    ("LightGBM", "LightGBM"),
    "LightGBM has the highest score at origin $34$ and the lowest at origin $62$",
)
check(
    "warm fit (min)",
    span([summary(o, "warm.json")["seconds"] / 60 for o in ORIGINS], 0),
    (2, 3),
    "$2$ to $3$ minutes on a laptop",
)
check(
    "simulation and training: between 9 and 10 minutes at every origin",
    all(9 < once[o] / 60 < 10 for o in ORIGINS),
    True,
    "take between $9$ and $10$ minutes per origin",
)
check(
    "break-even: a few hundred and a few thousand series",
    (span(single, -2), span(batch, -3)),
    ((200, 300), (3_000, 3_000)),
    "after a few hundred new series when they arrive one at a time, and after a few thousand in "
    "batches of $200$",
)
check(
    "products of the panel, about 30",
    span([panel[o]["products"] for o in ORIGINS], -1),
    (30, 30),
    "The panel covers about $30$ of the",
)
check(
    "series in five products, more than three quarters",
    min(panel[o]["share_of_series_in_top_five_products"] for o in ORIGINS) > 0.75,
    True,
    "five of them hold more than three quarters of its series",
)

# The sixth review: what the warm fit learns, the methods not shown, the jump, the simulations


def prior_of(origin: int, coordinate: str, column: str) -> float:
    """Return one number of the reported population prior of an origin."""
    reported = pl.col("dynamics") == config[origin]["dynamics"][0]
    rows = table(origin, "prior.parquet").filter(reported, pl.col("coordinate") == coordinate)
    return rows[column].item()


def seed_scores(origin: int, method: str) -> list[float]:
    """Return the score of each seed of a method under the plan, on the mean over the contexts."""
    rows = table(origin, "scores_series.parquet").filter(
        pl.col("information") == "planned", run_filter(origin, method), pl.col("k").is_in(CONTEXTS)
    )
    by_context = rows.group_by("seed", "k").agg(pl.col("crps").mean())
    return by_context.group_by("seed").agg(pl.col("crps").mean())["crps"].to_list()


TWO_EFFECTS = ("effect_discount_magnitude", "effect_activity_flag")
check(
    "holiday effect of the population prior",
    span([prior_of(o, "effect_holiday_flag", "loc") for o in ORIGINS], 2),
    (0.29, 0.3),
    r"a holiday adds $0.29$ to $0.30$ times the sales of an average day",
)
check(
    "discount and promotion effects of the population prior: mean, standard deviation, base prior",
    (
        span([prior_of(o, c, "loc") for o in ORIGINS for c in TWO_EFFECTS], 2),
        span([prior_of(o, c, "scale") for o in ORIGINS for c in TWO_EFFECTS], 2),
        {
            (prior_of(o, c, "base_loc"), prior_of(o, c, "base_scale"))
            for o in ORIGINS
            for c in TWO_EFFECTS
        },
    ),
    ((-0.02, 0.06), (0.44, 0.48), {(0.0, 0.5)}),
    r"a mean between $-0.02$ and $+0.06$ and a standard deviation of $0.44$ to $0.48$, against $0$ and $0.5$",
)
check(
    "warm series without a promotion day and without a change of discount (%)",
    (
        span(
            [100 * panel[o]["share_of_warm_series_with_a_constant_promotion"] for o in ORIGINS], 1
        ),
        span(
            [100 * panel[o]["share_of_warm_series_with_a_constant_discount"] for o in ORIGINS], 1
        ),
    ),
    ((70.5, 76.5), (41.5, 63.6)),
    (
        r"$70.5\%$ to $76.5\%$ of the warm series have no promotion day before the forecast date",
        r"and $41.5\%$ to $63.6\%$ no change of discount",
    ),
)
check(
    "Chronos-2: series in a batch (sales and five covariates per series), share of warm series",
    (-(-summary(76, "chronos.json")["batch_size"] // 6), panel[76]["warm"] / panel[76]["series"]),
    (17, 0.8),
    r"a cold series is forecast in a batch of $17$ series, about four in five of which are warm",
)
check(
    "scored methods that the paper does not show",
    {
        table(o, "scores_series.parquet").filter(pl.col("k").is_in(CONTEXTS))["method"].n_unique()
        - len(FIGURE)
        for o in ORIGINS
    },
    {7},
    "The study scores seven more methods that we do not show here",
)
JUMP = date(2024, 4, 27)
first_figure = table(76, "example_series.parquet")
first_figure = first_figure.filter(pl.col("unique_id") == first_figure["unique_id"][0])
three_weeks = first_figure.filter(pl.col("ds") >= JUMP - timedelta(days=21), pl.col("ds") < JUMP)
fortnight = first_figure.filter(pl.col("ds") >= JUMP, pl.col("ds") < JUMP + timedelta(days=14))
check(
    "the series of the first figure: three weeks before the jump and two weeks from it on",
    (
        set(three_weeks["y"]),
        round(three_weeks.select(pl.col("availability").mean()).item(), 1),
        round(fortnight.select(pl.col("y").mean()).item()),
        round(fortnight.select(pl.col("availability").mean()).item(), 2),
    ),
    ({3.0}, 0.2, 19, 0.85),
    (
        r"it sells exactly $3$ units a day at an availability of about $20\%$",
        r"and afterwards about $19$ units a day at an availability of $85\%$",
    ),
)
around = (
    table(34, "cold_series.parquet")
    .filter(pl.col("ds") >= JUMP - timedelta(days=14), pl.col("ds") < JUMP + timedelta(days=14))
    .with_columns(
        pl.when(pl.col("ds") < JUMP)
        .then(pl.lit("before"))
        .otherwise(pl.lit("after"))
        .alias("side")
    )
)
sides = {
    side: (sales, availability)
    for side, sales, availability in around.group_by("side")
    .agg(pl.col("y").mean(), pl.col("availability").mean())
    .iter_rows()
}
per_series = around.group_by("unique_id", "side").agg(pl.col("y").mean())
check(
    "cold series of origin 34, two weeks on each side of the jump: mean and median series (%)",
    (
        round(100 * (sides["after"][0] / sides["before"][0] - 1)),
        round(
            100
            * per_series.pivot("side", index="unique_id", values="y")
            .select((pl.col("after") / pl.col("before") - 1).median())
            .item(),
            1,
        ),
    ),
    (27, -0.2),
    r"are $27\%$ above those of the two weeks before, whereas the sales of the median series do not move ($-0.2\%$)",
)
check(
    "cold series of origin 34: mean availability before and after the jump (%)",
    (round(100 * sides["before"][1]), round(100 * sides["after"][1])),
    (75, 83),
    r"Their mean availability rises from $75\%$ to $83\%$ over the same weeks",
)
check(
    "products of the cold series",
    span([panel[o]["cold_products"] for o in ORIGINS], 0),
    (19, 21),
    r"of which the cold series have only $19$ to $21$",
)
check(
    "refit at origin 62: the whole history and the last 28 days",
    (round(crps(62, REFIT, (62,)), 3), round(crps(62, REFIT, (28,)), 3)),
    (1.356, 1.371),
    r"at origin $62$ a slightly lower one ($1.356$ against $1.371$)",
)
simulations = pl.concat(
    table(o, "simulated_calibration.parquet")
    .filter(pl.col("dynamics") == config[o]["dynamics"][0])
    .with_columns(pl.lit(o).alias("origin"), (100 * pl.col("coverage_90")).alias("coverage"))
    for o in ORIGINS
)
of_network = simulations.filter(pl.col("method") == "amortized")
of_refit = simulations.filter(pl.col("method") == REFIT)
check(
    "simulations: quantities checked, and the coverage of the network over all of them (%)",
    (of_network["variable"].n_unique(), span(of_network["coverage"].to_list(), 1)),
    (21, (86.5, 91.1)),
    r"each of the $21$ quantities we check ($86.5\%$ to $91.1\%$)",
)
check(
    "simulations: coverage of the true demand level by the refit at origin 76 (%)",
    span(
        of_refit.filter(pl.col("origin") == 76, pl.col("variable") == "demand_level")[
            "coverage"
        ].to_list(),
        1,
    ),
    (82.4, 84.2),
    r"and too narrow at origin $76$ ($82.4\%$ to $84.2\%$)",
)
check(
    "simulations: coverage of the true demand level by the refit at origins 34, 48 and 62 (%)",
    span(
        of_refit.filter(pl.col("origin") != 76, pl.col("variable") == "demand_level")[
            "coverage"
        ].to_list(),
        1,
    ),
    (87.4, 93.0),
    r"close to calibrated at origins $34$, $48$ and $62$ ($87.4\%$ to $93.0\%$)",
)
check(
    "simulations: coverage of the true slope scale by the refit with 28 days, below 20% everywhere",
    of_refit.filter(pl.col("variable") == "log_slope_scale", pl.col("k") == 28)
    .select(pl.col("coverage").max() < 20)
    .item(),
    True,
    r"in less than $20\%$ of the series with $28$ days of context",
)
check(
    "the network against the refit with the base prior: planned, recorded (%), verdicts",
    (
        span([-v for v in percents("amortized", BASE, "all")], 1),
        span([-v for v in percents("amortized", BASE, "all", "realized")], 1),
        {
            verdict
            for information in ("planned", "realized")
            for cluster in ("unique_id", "product_id")
            for verdict in verdicts_of(BASE, information, cluster)
        },
    ),
    ((4.5, 11.8), (10.8, 17.1), {"better"}),
    (
        r"is $4.5\%$ to $11.8\%$ lower under planned availability",
        r"and $10.8\%$ to $17.1\%$ lower under recorded availability",
    ),
)
network_seeds = {o: seed_scores(o, "amortized") for o in ORIGINS}
check(
    "the five networks of an origin: largest spread of their scores, in units and in percent",
    (
        {len(scores) for scores in network_seeds.values()},
        round(max(max(scores) - min(scores) for scores in network_seeds.values()), 3),
        max(100 * (max(scores) / min(scores) - 1) for scores in network_seeds.values()) < 1,
    ),
    ({5}, 0.011, True),
    r"differ by $0.011$ units at most, less than $1\%$",
)
check(
    "three days of context against none, the network against the forecast from the prior (%)",
    span([100 * (1 - crps(o, "amortized", (3,)) / no_history[o][0]) for o in ORIGINS], 0),
    (51, 61),
    r"the score of the network is $51\%$ to $61\%$ lower than with none",
)
average = [crps(o, "HistoricAverage", (3,)) for o in ORIGINS]
check(
    "three days: the average of the context, and the refit with the base prior",
    ([round(v, 2) for v in average], span(short_score[BASE], 2)),
    ([1.61, 1.84, 1.6, 1.61], (1.71, 1.98)),
    (
        r"scores $1.61$, $1.84$, $1.60$ and $1.61$ at the four origins",
        r"is above this average at every origin ($1.71$ to $1.98$)",
    ),
)
check(
    "three days: the network and the refit below the average of the context (%)",
    tuple(
        span([100 * (1 - s / a) for s, a in zip(short_score[m], average, strict=True)], 1)
        for m in ("amortized", REFIT)
    ),
    ((7.5, 16.9), (7.2, 12.5)),
    r"the network is $7.5\%$ to $16.9\%$ below the average, and the refit $7.2\%$ to $12.5\%$",
)
check(
    "recorded availability: the network against both versions of Chronos-2 (%), verdicts",
    (
        span(
            [-v for m in (AHEAD, REPEATED) for v in percents("amortized", m, "all", "realized")], 1
        ),
        {
            verdict
            for m in (AHEAD, REPEATED)
            for cluster in ("unique_id", "product_id")
            for verdict in verdicts_of(m, "realized", cluster)
        },
    ),
    ((15.0, 29.0), {"better"}),
    r"by $15.0\%$ to $29.0\%$, with both ways of resampling",
)

forecast_days = pl.concat(
    table(o, "cold_series.parquet")
    .filter(pl.col("ds") >= date.fromisoformat(panel[o]["origin"]))
    .with_columns(pl.lit(o).alias("origin"))
    for o in ORIGINS
).with_columns((pl.col("y") / pl.col("y").mean().over("origin", "unique_id")).alias("relative"))
FULL_SHELF = pl.col("availability") == 1
ALMOST_FULL = (pl.col("availability") >= 0.9) & (pl.col("availability") < 1)
check(
    "forecast days of the cold series: mean sales at 90% to 99% availability and with a full shelf",
    tuple(
        round(forecast_days.filter(days).select(pl.col("y").mean()).item(), 1)
        for days in (ALMOST_FULL, FULL_SHELF)
    ),
    (8.9, 6.9),
    r"sells $8.9$ units on average against $6.9$ for a day with a full shelf",
)
check(
    "the same gap within a series: sales of a day over the mean of its series (%)",
    round(
        100
        * (
            forecast_days.filter(ALMOST_FULL).select(pl.col("relative").mean()).item()
            / forecast_days.filter(FULL_SHELF).select(pl.col("relative").mean()).item()
            - 1
        )
    ),
    2,
    r"as within a series it is $2\%$",
)

# The four series of the figure with the most negative lift of LightGBM
four = (
    lift[76].filter(pl.col("method") == "LightGBM").sort("lift", "unique_id")["unique_id"].head(4)
)
four_lifts = lift[76].filter(pl.col("unique_id").is_in(four.to_list()))
check(
    "the four series: products, plan (%), lift of the network and of LightGBM (%)",
    (
        {unique_id.split("::")[1] for unique_id in four},
        span([100 * v for v in four_lifts.filter(pl.col("method") == "LightGBM")["plan"]], 0),
        span(four_lifts.filter(pl.col("method") == "amortized")["lift"].to_list(), 1),
        span([-v for v in four_lifts.filter(pl.col("method") == "LightGBM")["lift"]], 1),
    ),
    ({"4"}, (93, 97), (0.5, 1.5), (2.9, 3.1)),
    (
        r"All four series belong to one product and have a plan of $93\%$ to $97\%$",
        r"whose forecast rises by $0.5\%$ to $1.5\%$",
        r"LightGBM lowers their forecast by $2.9\%$ to $3.1\%$ instead",
    ),
)

# The scores on stockout days and the conditions of the cost
check(
    "break-even one at a time: a few hundred series at every origin",
    all(100 <= v < 1_000 for v in single),
    True,
    "as it is fast once a forecast date brings a few hundred new series",
)
stockout_crps = {}
for o in ORIGINS:
    primary = config[o]["dynamics"][0]
    cells = table(o, "scores_horizon.parquet").filter(
        pl.col("k") == 28,
        pl.col("stratum") == "below half",
        pl.col("dynamics").is_in([primary, "none"]),
        pl.col("method").is_in(["amortized", "LightGBM"]),
    )
    by = (
        cells.group_by("method", "information", "seed")
        .agg((pl.col("crps_sum").sum() / pl.col("cells").sum()).alias("crps"))
        .group_by("method", "information")
        .agg(pl.col("crps").mean())
    )
    for method, information, value in by.iter_rows():
        stockout_crps[o, method, information] = value
fall = {
    m: [
        100 * (1 - stockout_crps[o, m, "realized"] / stockout_crps[o, m, "planned"])
        for o in ORIGINS
    ]
    for m in ("amortized", "LightGBM")
}
check(
    "days below half availability, 28 days: fall of the network's score with the recorded one (%)",
    span(fall["amortized"], 0),
    (38, 77),
    r"falls by $38\%$ to $77\%$ when it reads the recorded availability instead of the plan",
)
recorded_days = pl.concat(
    table(o, "counterfactual.parquet")
    .filter(pl.col("scenario") == "recorded availability")
    .join(table(o, "cold_series.parquet").select("unique_id", "ds", "y"), on=["unique_id", "ds"])
    .with_columns(pl.lit(o).alias("origin"))
    for o in ORIGINS
).filter(pl.col("availability") > 0)
BANDS = (
    pl.when(pl.col("availability") < 0.5)
    .then(pl.lit("below half"))
    .when(pl.col("availability") < 0.9)
    .then(pl.lit("half to 90%"))
    .when(pl.col("availability") < 1)
    .then(pl.lit("90% to 99%"))
    .otherwise(pl.lit("full"))
    .alias("band")
)
bias = (
    recorded_days.with_columns(BANDS)
    .group_by("method", "band")
    .agg((100 * (pl.col("mean").mean() / pl.col("y").mean() - 1)).alias("bias"))
)
by_origin = (
    recorded_days.filter(pl.col("method") == "amortized", pl.col("availability") < 0.5)
    .group_by("origin")
    .agg((100 * (pl.col("mean").mean() / pl.col("y").mean() - 1)).alias("bias"))
)
largest_bias = dict(bias.group_by("method").agg(pl.col("bias").abs().max()).iter_rows())
check(
    "mean forecast under the recorded availability against the sales, bands above zero (%)",
    (
        round(largest_bias["amortized"], 1),
        span(by_origin["bias"].to_list(), 0),
        largest_bias["LightGBM"] < 10,
        span(fall["LightGBM"], 0),
    ),
    (5.8, (-18, 51), True, (32, 76)),
    (
        r"is within $5.8\%$ of the mean sales in every band of availability above zero",
        r"it is off by $-18\%$ to $+51\%$",
        r"The score of LightGBM falls by $32\%$ to $76\%$ on the same days",
    ),
)
check(
    "first call of the network, and the part of a refit that does not depend on the steps (s)",
    (
        span([timings[o]["1_series"]["amortized_first"] for o in ORIGINS], 1),
        {round(timings[o]["1_series"]["svi_fixed"], 1) for o in ORIGINS},
    ),
    ((2.0, 2.1), {1.2}),
    (
        r"The first call of the network takes $2.0$ to $2.1$ seconds",
        r"every call of the refit spends about $1.2$ seconds",
    ),
)
without_fixed = [
    once[o]
    / (
        timings[o]["1_series"]["svi"]
        - timings[o]["1_series"]["svi_fixed"]
        - timings[o]["1_series"]["amortized"]
    )
    for o in ORIGINS
]
check(
    "break-even one at a time without that part, and the refit about twice as fast",
    (
        span(without_fixed, 0),
        all(
            1.5
            < timings[o]["1_series"]["svi"]
            / (timings[o]["1_series"]["svi"] - timings[o]["1_series"]["svi_fixed"])
            < 2.5
            for o in ORIGINS
        ),
    ),
    ((431, 631), True),
    (
        "the refit of one series would be about twice as fast",
        r"would rise to at most $431$ to $631$ series",
    ),
)
refit_by_context = {
    k: [
        table(o, "refits.parquet")
        .filter(pl.col("prior") == config[o]["dynamics"][0], pl.col("k") == k)
        .select(pl.col("seconds").median())
        .item()
        for o in ORIGINS
    ]
    for k in (3, 28)
}
check(
    "refits behind the scores: median seconds of 200 series with 3 and with 28 days",
    (span(refit_by_context[3], 0), span(refit_by_context[28], 0)),
    ((34, 37), (55, 62)),
    r"its $200$ series take $34$ to $37$ seconds with $3$ days of context and $55$ to $62$ seconds",
)

if "--tables" in sys.argv:
    for name, lines in TABLES.items():
        print(f"\n{name}\n" + "\n".join(lines))
else:
    for name, lines in TABLES.items():
        # The first tabular after the opening of the div: a row of another table fails here.
        tabular = found(rf"(?s)::: \{{#{name} .*?(\\setlength.*?\\end\{{tabular\}})", TEXT)
        check(
            f"{name}: lines of the tabular (in the paper, built here) that differ",
            [pair for pair in zip_longest(tabular.splitlines(), lines) if pair[0] != pair[1]],
            [],
            f"::: {{#{name} ",
        )
    check(
        "tabulars of the paper",
        TEXT.count("\\begin{tabular}"),
        len(TABLES),
        "\\begin{tabular}",
        times=len(TABLES),
    )

    # The one-pager: the rows of its table and its sentences, built here from the results.
    one_pager = ONE_PAGER.read_text()
    labels = {
        "Network": "amortized",
        "Refit": REFIT,
        "LightGBM": "LightGBM",
        "Chronos-2": REPEATED,
    }
    shares = {m: [share(cells) for cells in planned[m]] for m in labels.values()}
    best = lowest({m: mean_score[m] for m in labels.values()})
    for label, m in labels.items():
        scores = [number(v, 3, bold=best[i] == m) for i, v in enumerate(mean_score[m])]
        # The shaded intervals hold less than 85% of the sales at every origin.
        shade = r"\cellcolor{C1!30}" if max(shares[m]) < 85 else ""
        row = " & ".join([label, *scores, shade + ends(shares[m])]) + r" \\"
        check(f"one-pager: row of {label}", True, True, row, text=one_pager)
    half, empty = (number(factor(*medians["loc"], a), 1, PERCENT) for a in (0.5, 0.0))
    refit_time, network_time = (
        float(np.median([timings[o]["200_series"][m] for o in ORIGINS]))
        for m in ("svi", "amortized")
    )
    days = [date.fromisoformat(panel[o]["origin"]) for o in ORIGINS]
    largest_drop = -min(per_origin("LightGBM", pl.col("lift").min()))
    for claim in (
        f"the model to {number(panel[34]['warm'], 0)} **warm** series",
        f"each with {number(panel[34]['cold'], 0)} cold series",
        " & ".join(f"{day:%B} {day.day}" for day in days),
        f"sells {half} of its demand at half availability and only {empty} on a day without",
        f"LightGBM does so for {ends(negative['LightGBM'])} of the series, all with a plan above "
        f"$80\\%$ and by at most {number(largest_drop, 1, PERCENT)}",
        f"Chronos-2 does so for {ends(negative[REPEATED])}",
        f"for a plan below $80\\%$ its median lift is {ends(per_origin(REPEATED, low))}, "
        f"against {ends(per_origin('amortized', low))} for the network",
        f"its intervals contain only {ends(shares['LightGBM'])}. "
        f"Those of the network contain {ends(shares['amortized'])}",
        f"the refit takes about {number(refit_time, 0)} seconds",
    ):
        check(f"one-pager: {claim}", True, True, claim, text=one_pager)
    three_days = [cells.filter(pl.col("k") == 3) for cells in planned["amortized"]]
    check(
        "one-pager: the claims in words",
        (
            verdicts_of(REFIT, "planned", "product_id"),
            [m for m in FIGURE if max(ranks[m]) <= 2],
            sum(short[o]["LightGBM"] < short[o]["amortized"] for o in ORIGINS),
            (best.count("LightGBM"), best.count(REPEATED)),
            all(share(cells) > nominal(cells) for cells in three_days),
            round(network_time, 1),
            all(9 < once[o] / 60 < 10 for o in ORIGINS),
        ),
        (["not worse"] * 4, ["amortized"], 2, (1, 1), True, 0.5, True),
        (
            "the network is as accurate as the refit",
            "the network is the only method whose score is among the two lowest at every date, "
            "although LightGBM is lower at two of them",
            "LightGBM and Chronos-2 each have the lowest score at one date",
            "They are too wide with $3$ days of sales",
            "and the network about half a second",
            "Its training ($9$ to $10$ minutes per date)",
        ),
        text=one_pager,
    )
if FAILED:
    raise AssertionError(f"{len(FAILED)} of {CHECKS} checks failed:\n" + "\n".join(FAILED))
print(
    f"{CHECKS} checks passed"
    + (f", {len(SKIPPED)} skipped ({'; '.join(SKIPPED)})" if SKIPPED else "")
)
