"""Recompute every number and every table of the white paper of version 2, and check the one-pager.

Run from the repository root:

    uv run python docs/white_paper/v2/check_numbers.py            # compare with the paper
    uv run python docs/white_paper/v2/check_numbers.py --tables   # print the lines of every table
    uv run python docs/white_paper/v2/check_numbers.py --pages    # blank gap of every page of the PDF

The tables of version 2 are read from `RESULTS` and those of version 1 from `V1`, so the comparison
of the two versions is computed on both sides and no number of version 1 is typed.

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
import warnings
from collections.abc import Sequence
from datetime import date, timedelta
from functools import cache
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from PIL import Image
from scipy.special import expit
from scipy.stats import DegenerateDataWarning, bootstrap, norm, spearmanr

from src.evaluation import comparison_verdict, paired_bootstrap
from src.types import Comparison

PAPER = Path("docs/white_paper/v2/amortized-stockout-numpyro-forecast-v2.qmd")
TEXT = PAPER.read_text()
ONE_PAGER = Path("docs/one_pager/v2/one-pager-amortized-stockout-numpyro-forecast-v2.qmd")
# The tables of version 2.
RESULTS = Path("results/v2")
V1 = Path("results")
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
# A full shelf. Origin 34 of version 2 stores it one float step below 1, so `== 1` finds no day.
FULL = 1 - 1e-9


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


def ink_past_block(
    pdf: Path, margin_cm: float, resolution: int = 100
) -> list[tuple[float, float]]:
    """Return how far the ink of every page runs past the text block, in points.

    The two numbers are for the right and for the bottom edge of the block, and a negative one is
    ink that ends inside it. The bottom 7% of a page is left out of the right edge, as the page
    number of the paper sits there (the bottom edge itself is read for the one-pager only).
    """
    margin = margin_cm / 2.54 * resolution
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(  # noqa: S603
            ["pdftoppm", "-r", str(resolution), "-png", str(pdf), f"{directory}/page"],  # noqa: S607
            check=True,
        )
        past = []
        for path in sorted(Path(directory).glob("page-*.png")):
            page = np.asarray(Image.open(path).convert("L")) < 128
            height, width = page.shape
            columns = np.flatnonzero(page[: int(0.93 * height)].any(axis=0))
            rows = np.flatnonzero(page.any(axis=1))
            past.append(
                (
                    (columns[-1] + 1 - (width - margin)) * 72 / resolution,
                    (rows[-1] + 1 - (height - margin)) * 72 / resolution,
                )
            )
    return past


if "--pages" in sys.argv:
    page_gaps = blank_gaps(PAPER.with_suffix(".pdf"))
    for page_number, gap in enumerate(page_gaps, 1):
        print(f"page {page_number}: largest blank gap {100 * gap:.0f}%")
    if max(page_gaps[:-1]) > 0.25:
        msg = "a page before the last one is more than a quarter empty"
        raise AssertionError(msg)
    # A table wider than the text block runs into the margin, or off the page. The tolerance of
    # 1.5 pt is the rounding of the render.
    wide = {
        page_number: round(right, 1)
        for page_number, (right, _) in enumerate(ink_past_block(PAPER.with_suffix(".pdf"), 1.7), 1)
        if right > 1.5
    }
    print(f"pages with ink right of the text block (points): {wide or 'none'}")
    if wide:
        msg = "a table or a figure runs into the right margin"
        raise AssertionError(msg)
    one_pager_past = ink_past_block(ONE_PAGER.with_suffix(".pdf"), 1.05)
    print(f"one-pager: {len(one_pager_past)} page(s)")
    if len(one_pager_past) != 1:
        msg = "the one-pager does not fit on one page"
        raise AssertionError(msg)
    right, bottom = one_pager_past[0]
    print(f"one-pager: ink past its text block, right {right:.1f} pt, bottom {bottom:.1f} pt")
    if max(right, bottom) > 1.5:
        msg = "the one-pager runs past its text block"
        raise AssertionError(msg)
    sys.exit()


def found(pattern: str, text: str) -> str:
    """Return the first group of a pattern that the text must hold."""
    match = re.search(pattern, text)
    if match is None:
        msg = f"the pattern {pattern} is not in the text"
        raise AssertionError(msg)
    return match[1]


@cache
def table(origin: int, name: str, root: Path = RESULTS) -> pl.DataFrame:
    """Read a result table of one origin."""
    return pl.read_parquet(root / f"origin_{origin}" / name)


def summary(origin: int, name: str, root: Path = RESULTS) -> dict:
    """Read a JSON summary of one origin."""
    return json.loads((root / f"origin_{origin}" / name).read_text())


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


def span(values: Sequence[float | None], digits: int) -> tuple[float, float]:
    """Return the smallest and the largest value, rounded. A list without a value gives NaN."""
    known = [v for v in values if v is not None]
    if not known:
        return float("nan"), float("nan")
    return round(min(known), digits), round(max(known), digits)


def estimate(
    origin: int,
    method: str,
    reference: str,
    k: str,
    information: str,
    cluster: str,
    root: Path = RESULTS,
) -> tuple[float, float, float, str]:
    """Return the difference of two methods, its interval (percent of the reference) and verdict.

    A comparison that the origin does not hold gives NaN and the verdict "missing".
    """
    rows = table(origin, "comparisons.parquet", root).filter(
        pl.col("method") == method,
        pl.col("reference") == reference,
        pl.col("k") == k,
        pl.col("information") == information,
        pl.col("cluster") == cluster,
    )
    if rows.is_empty():
        return float("nan"), float("nan"), float("nan"), "missing"
    row = rows.row(0, named=True)
    scale = 100 / row["reference_score"]
    return scale * row["difference"], scale * row["low"], scale * row["high"], row["verdict"]


def comparison(
    origin: int,
    method: str,
    reference: str,
    k: str,
    information: str,
    cluster: str,
    root: Path = RESULTS,
) -> tuple[float, str]:
    """Return the difference of two methods in percent of the reference score, and its verdict."""
    percent, _, _, verdict = estimate(origin, method, reference, k, information, cluster, root)
    return percent, verdict


def percents(
    method: str, reference: str, k: str, information: str = "planned", root: Path = RESULTS
) -> list[float]:
    """Return the difference of two methods in percent, per origin."""
    return [
        round(comparison(o, method, reference, k, information, "unique_id", root)[0], 1)
        for o in ORIGINS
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


def coverage(
    origin: int, *by: str, root: Path = RESULTS, information: str = "planned"
) -> pl.DataFrame:
    """Return the coverage of the network's interval, by context length and more."""
    primary = summary(origin, "config.json", root)["dynamics"][0]
    return (
        table(origin, "scores_horizon.parquet", root)
        .filter(
            pl.col("information") == information,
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
panel_v1 = {o: summary(o, "panel.json", V1) for o in ORIGINS}
# The sizes that the text prints are those of the last origin, and a check compares the four.
SERIES, WARM, COLD = (panel[ORIGINS[-1]][size] for size in ("series", "warm", "cold"))
COLD_V1 = panel_v1[ORIGINS[-1]]["cold"]


def count(value: float) -> str:
    """Print a count as the text does, in math mode and with its thousands grouped."""
    return f"${value:,.0f}$".replace(",", "{,}")


def batch_key(origin: int, root: Path = RESULTS) -> str:
    """Return the key of the timings of a batch, which holds as many series as the cold set."""
    return f"{summary(origin, 'panel.json', root)['cold']}_series"


# Introduction, Methods and The Dataset
check(
    "refit, one series (s)",
    span([timings[o]["1_series"]["svi"] for o in ORIGINS], 1),
    (28.2, 30.6),
    "takes between $28.2$ and $30.6$ seconds on a GPU",
)
check(
    "the network against the refit, series resampled",
    verdicts_of(REFIT, "planned", "unique_id"),
    ["better", "better", "not worse", "better"],
    'With the series resampled, the verdict is "better" at origins $34$, $48$ and $76$ and '
    '"not worse" at origin $62$',
)
check(
    "series, warm, cold: the panel against the configuration",
    {(panel[o]["series"], panel[o]["warm"], panel[o]["cold"]) for o in ORIGINS},
    {
        (config[o]["n_series"], config[o]["n_series"] - config[o]["n_cold"], config[o]["n_cold"])
        for o in ORIGINS
    },
    (
        f"we keep the {count(SERIES)} series with the highest sales before that date, five times",
        f"The {count(WARM)} **warm** series keep their whole history, and the {count(COLD)} "
        "**cold** series",
        f"we keep the {count(SERIES)} series with the highest sales before that date.^[",
        f"We draw {count(COLD)} of these series at random",
        f"The other {count(WARM)} series keep their whole history",
        f"each with its own {count(SERIES)} series and its own {count(COLD)} cold series",
        f"each with {count(COLD)} new series",
        f"\\node[data] (warm) {{{count(WARM)} warm series}};",
        f"we fit the model to the {count(WARM)} warm series, which takes",
        f"We fit the model to the {count(WARM)} warm series with SVI",
        f"At each origin we use the {count(SERIES)} series with the highest sales",
        f"on panels of {count(SERIES)} series from one dataset",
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
    (11, 14),
    r"below one half on $11\%$ to $14\%$ of the days",
)
check(
    "commit of the tables",
    {config[o]["commit"][:7] for o in ORIGINS},
    {"430bb35"},
    "All the numbers of version $2$ come from commit `430bb35`",
)
check(
    "median sales of a series per day, version 2 and version 1",
    tuple(
        span([summary(o, "panel.json", root)["scale_quantiles"]["median"] for o in ORIGINS], 1)
        for root in (RESULTS, V1)
    ),
    ((2.4, 2.6), (4.6, 5.0)),
    "A typical warm series sells $2.4$ to $2.6$ units per day, about half of the $4.6$ to $5.0$ "
    "units of version $1$",
)
check(
    "days with zero sales (%)",
    span([100 * panel[o]["share_zero_sales_days"] for o in ORIGINS], 1),
    (2.0, 2.3),
    r"only $2.0\%$ to $2.3\%$ of the days in the panel have zero sales",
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
    [5.0, 73.7],
    r"sells $5.0\%$ of the demand and a day with half availability sells $73.7\%$",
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
    (0.19, 0.33),
    "$0.19$ to $0.33$ times the true value",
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
    (2, 3),
    "which takes $2$ to $3$ minutes on the GPU",
)
check(
    "distance of the real contexts",
    span(distances, 3),
    (0.054, 0.127),
    "at a distance of $0.054$ to $0.127$ from the simulated ones",
)
check(
    "largest distance of a simulated set",
    round(max(simulated), 3),
    0.036,
    "at most $0.036$ apart",
)

# Introduction: the findings in words
check(
    "population prior, three days, rounded (%)",
    span([comparison(o, REFIT, BASE, "3", "planned", "unique_id")[0] for o in ORIGINS], 0),
    (-15, -10),
    (
        r"lowers the forecast error of the refit by $10\%$ to $15\%$",
        r"a forecast error $10\%$ to $15\%$ lower",
    ),
)
check(
    "the network against LightGBM: the verdicts of the four origins, sorted",
    sorted(verdicts_of("LightGBM", "planned", "unique_id")),
    ["better", "better", "undecided", "worse"],
    (
        "better than LightGBM at two of the four dates, undecided at one and worse at one",
        "against LightGBM it is better at two of them and worse at one",
    ),
)
against_chronos = {
    o: [comparison(o, "amortized", m, "all", "planned", "unique_id") for m in (AHEAD, REPEATED)]
    for o in ORIGINS
}
better_than_both = [
    o for o in ORIGINS if all(verdict == "better" for _, verdict in against_chronos[o])
]
check(
    "origins where amortized is better than both versions of Chronos-2",
    better_than_both,
    [34, 48, 62, 76],
    (
        "although the network is better than Chronos-2 at all four (@tbl-verdicts)",
        "the network is better than Chronos-2 at all four dates, and against",
        "on the mean over the context lengths, the network is better than both versions at every "
        "origin, by",
        "as the network is now better there than both versions",
    ),
)
check(
    "amortized against the version of Chronos-2 with the inputs ahead, 28 days of context at "
    "origin 34: the difference (%) and the verdict, and that of the other version",
    (
        round(comparison(34, "amortized", AHEAD, "28", "planned", "unique_id")[0], 1),
        comparison(34, "amortized", AHEAD, "28", "planned", "unique_id")[1],
        comparison(34, "amortized", REPEATED, "28", "planned", "unique_id")[1],
    ),
    (1.7, "worse", "better"),
    r"With $28$ days of context at origin $34$ the score of the network is $1.7\%$ higher than "
    "that of the version with the inputs ahead",
)
check(
    "amortized against the two versions of Chronos-2 (%), and the verdicts with the products "
    "resampled",
    (
        span([percent for o in ORIGINS for percent, _ in against_chronos[o]], 1),
        {
            comparison(o, "amortized", m, "all", "planned", "product_id")[1]
            for o in ORIGINS
            for m in (AHEAD, REPEATED)
        },
    ),
    ((-13.9, -3.8), {"better"}),
    r"by $3.8\%$ to $13.9\%$, and these verdicts hold with the products resampled",
)

# Results: the text
check(
    "the network against the refit, products resampled",
    verdicts_of(REFIT, "planned", "product_id"),
    ["not worse", "better", "not worse", "not worse"],
    'With the products resampled it is "better" at origin $48$ and "not worse" at the other three',
)
check(
    "the network against the refit, realized: the difference at origin 34, and the largest "
    "absolute one at the other origins (%)",
    (
        percents("amortized", REFIT, "all", "realized")[0],
        max(abs(v) for v in percents("amortized", REFIT, "all", "realized")[1:]),
    ),
    (2.1, 0.7),
    (
        r"At origin $34$ the score of the network is then $2.1\%$ higher than that of the refit",
        r"At the other three origins the two scores are at most $0.7\%$ apart",
    ),
)
check(
    "the network against the refit, realized, series resampled",
    verdicts_of(REFIT, "realized", "unique_id"),
    ["worse", "not worse", "not worse", "not worse"],
    'and the verdict is "not worse" with the series resampled',
)
check(
    "the network against the refit, realized, products resampled",
    verdicts_of(REFIT, "realized", "product_id"),
    ["worse", "not worse", "undecided", "not worse"],
    'and the verdict is "worse" with both ways of resampling',
)
check(
    "amortized against LightGBM, products resampled",
    verdicts_of("LightGBM", "planned", "product_id"),
    ["not worse", "undecided", "worse", "undecided"],
    (
        "With the products resampled the network is still worse at origin $62$",
        'and it is not "better" than LightGBM at any origin',
        "at origin $62$ LightGBM is now more accurate than the network with both ways of "
        "resampling",
        "With the products resampled, it is better than LightGBM at none, and still worse at that "
        "one",
    ),
)
check(
    "amortized against LightGBM under recorded availability, series resampled: the verdicts, "
    "and the differences where it is worse (%)",
    (
        verdicts_of("LightGBM", "realized", "unique_id"),
        [
            v
            for v, verdict in zip(
                percents("amortized", "LightGBM", "all", "realized"),
                verdicts_of("LightGBM", "realized", "unique_id"),
                strict=True,
            )
            if verdict == "worse"
        ],
    ),
    (["better", "worse", "worse", "better"], [2.8, 10.1]),
    "Under recorded availability the network is better than LightGBM at origins $34$ and $76$ "
    r"and worse at origins $48$ and $62$, where its score is $2.8\%$ and $10.1\%$ higher",
)
check(
    "population prior, mean (%)",
    span(percents(REFIT, BASE, "all"), 1),
    (-8.1, -3.5),
    r"by $3.5\%$ to $8.1\%$ on the mean over the context lengths",
)
check(
    "population prior, three days (%), version 2 and version 1",
    (span(percents(REFIT, BASE, "3"), 1), span(percents(REFIT, BASE, "3", root=V1), 1)),
    ((-15.0, -9.8), (-20.0, -16.8)),
    (
        r"lowers the score of the refit by $9.8\%$ to $15.0\%$",
        r"is smaller at every origin, $9.8\%$ to $15.0\%$ against $16.8\%$ to $20.0\%$",
    ),
)
prior_verdicts = {
    (o, k): comparison(o, REFIT, BASE, str(k), "planned", "unique_id")[1]
    for o in ORIGINS
    for k in CONTEXTS
}
check(
    "population prior against the base prior: the verdicts, and the origins and context lengths "
    'that are not "better"',
    (
        set(prior_verdicts.values()),
        [cell for cell, verdict in prior_verdicts.items() if verdict != "better"],
    ),
    ({"better", "not worse"}, [(34, 14), (34, 28), (76, 28)]),
    'The verdict is never "worse": it is "not worse" in three cells, with $14$ and $28$ days of '
    'context at origin $34$ and with $28$ days at origin $76$, and "better" in the others',
)
check(
    "population prior against the base prior under recorded availability, 3 and 7 days: the "
    "verdicts of version 2, and of version 1",
    tuple(
        {
            comparison(o, REFIT, BASE, k, "realized", "unique_id", root)[1]
            for o in ORIGINS
            for k in ("3", "7")
        }
        for root in (RESULTS, V1)
    ),
    ({"better"}, {"better"}),
    'Under recorded availability it is "better" with $3$ and with $7$ days of context at every '
    "origin",
)
check(
    "days after the step at origin 34",
    panel[34]["post_launch_days_before_origin"],
    4,
    "which is only $4$ days later",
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
no_history_recorded = []
for o in ORIGINS:
    scores = table(o, "scores_series.parquet").filter(
        pl.col("information") == "realized",
        pl.col("k") == 0,
        pl.col("dynamics").is_in([config[o]["dynamics"][0], "none"]),
    )
    mean = dict(scores.group_by("method").agg(pl.col("crps").mean()).iter_rows())
    no_history_recorded.append(mean["prior"] < mean["population"])
check(
    "no history: the population prior is behind the warm sales",
    [no_history[o][0] > no_history[o][1] for o in ORIGINS],
    [True, True, True, False],
    (
        "Under planned availability its score is higher than that of the empirical sales "
        "distribution of the warm series at origins $34$, $48$ and $62$",
        "its score under planned availability is higher than that of the sales distribution of "
        "the warm series at origins $34$, $48$ and $62$",
    ),
)
check(
    "no history, recorded availability: the forecast from the prior has the lower score",
    no_history_recorded,
    [True] * 4,
    "Under recorded availability it has the lower score at all four origins",
)
check(
    "origins where LightGBM has the lowest endpoint of all methods",
    [o for o in ORIGINS if endpoint(o)["method"][0] == "LightGBM"],
    [48, 62],
    "and LightGBM has the lowest score of all methods, as it does at origin $48$",
)
check(
    "amortized against LightGBM, all the cold series, series resampled, and the difference at "
    "origin 62 (%)",
    (verdicts_of("LightGBM", "planned", "unique_id"), percents("amortized", "LightGBM", "all")[2]),
    (["better", "undecided", "worse", "better"], 8.1),
    (
        "The network is better at origins $34$ and $76$, the comparison is undecided at origin "
        r"$48$, and the network is worse at origin $62$, where its score is $8.1\%$ higher",
        r"undecided at one and worse at one, where its score is $8.1\%$ higher",
    ),
)
check(
    "amortized against LightGBM, three days, series resampled",
    [comparison(o, "amortized", "LightGBM", "3", "planned", "unique_id")[1] for o in ORIGINS],
    ["better", "worse", "worse", "not worse"],
    "With only $3$ days of context the network is better at origin $34$, worse at origins $48$ "
    "and $62$ and not worse at origin $76$",
)
verdicts = [v for o in ORIGINS for v in table(o, "comparisons.parquet")["verdict"]]
check(
    "verdicts, and worse verdicts",
    (len(verdicts), verdicts.count("worse")),
    (928, 41),
    (
        'counts the $928$ verdicts of the study and lists every "worse" one: $41$ of them',
        "The study has $928$ verdicts and no correction for multiple comparisons",
    ),
)
worse_of_network = pl.concat(
    [
        table(o, "comparisons.parquet").filter(
            pl.col("verdict") == "worse", pl.col("method") == "amortized"
        )
        for o in ORIGINS
    ]
)
check(
    "worse verdicts where amortized is the method: all, against LightGBM, and against the refit "
    "under recorded availability",
    (
        worse_of_network.height,
        worse_of_network.filter(pl.col("reference") == "LightGBM").height,
        worse_of_network.filter(
            pl.col("reference") == REFIT, pl.col("information") == "realized"
        ).height,
    ),
    (41, 27, 11),
    "The network is the worse method in all of them, $27$ times against LightGBM and $11$ times "
    "against the refit under recorded availability",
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
    "cold series per origin: the scored series against the panel",
    {o: len(ids) for o, ids in cold.items()},
    {o: panel[o]["cold"] for o in ORIGINS},
    f"the results are for the {count(COLD)} cold series of each origin",
)
shared = [len(cold[a] & cold[b]) for i, a in enumerate(ORIGINS) for b in ORIGINS[i + 1 :]]
check(
    "cold series shared by two origins",
    (min(shared), max(shared)),
    (182, 250),
    "two origins share $182$ to $250$ of them",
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
worse = {
    o: table(o, "comparisons.parquet").filter(pl.col("verdict") == "worse").height for o in ORIGINS
}
check(
    "the origin with the most worse verdicts, their number, and the origins without one",
    (max(worse.items(), key=lambda item: item[1]), [o for o in ORIGINS if not worse[o]]),
    ((62, 19), [76]),
    "$41$ of them, $19$ at origin $62$ and none at origin $76$",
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
    "combinations with coverage inside 85% to 95%, recorded availability",
    sum(
        coverage(o, "tercile", information="realized")
        .group_by("k")
        .agg(pl.col("coverage").is_between(0.85, 0.95).all())
        .select(pl.col("coverage").sum())
        .item()
        for o in ORIGINS
    ),
    2,
    "and they pass in $2$ of the $16$ cases",
)
check(
    "coverage below half availability, 28 days (%)",
    span(narrow, 1),
    (48.4, 60.9),
    r"they contain only $48.4\%$ to $60.9\%$ of the sales",
)
check(
    "network and refit, a batch of the size of the cold set: median of the origins (s)",
    [
        round(float(np.median([timings[o][batch_key(o)][m] for o in ORIGINS])), digits)
        for m, digits in (("amortized", 1), ("svi", 0))
    ],
    [2.4, 29],
    "about $2.4$ seconds instead of about $29$ seconds",
    times=3,
)
check(
    "refit over network: ratio of the times per origin, for a batch of the size of the cold set "
    "and for one series",
    tuple(
        span([timings[o][key(o)]["svi"] / timings[o][key(o)]["amortized"] for o in ORIGINS], 1)
        for key in (batch_key, lambda _: "1_series")
    ),
    ((11.8, 13.9), (25.0, 27.3)),
    "the network is $11.8$ to $13.9$ times faster than the refit, and for one series $25.0$ to "
    "$27.3$ times",
)


def paid_once(origin: int, root: Path = RESULTS) -> float:
    """Return the seconds of the simulation and the training of one network."""
    base = summary(origin, "training.json", root)["base"]
    return base["simulation_seconds"] + base["training_seconds_alone"]


def break_even(origin: int, size: int, root: Path = RESULTS) -> float:
    """Return the number of new series, in batches of one size, that pays back a network."""
    times = summary(origin, "timings.json", root)[f"{size}_series"]
    return size * paid_once(origin, root) / (times["svi"] - times["amortized"])


def refit_parts(origin: int, size: int, root: Path = RESULTS) -> tuple[float, float]:
    """Return the two parts of the time of one refit of a batch of one size.

    The first part does not depend on the number of steps (the compilation, the draws and the
    forecast), in seconds. The second is the time of one step of the optimization, in milliseconds.
    """
    times = summary(origin, "timings.json", root)[f"{size}_series"]
    steps = summary(origin, "config.json", root)["refit_steps"]
    return times["svi_fixed"], 1_000 * (times["svi"] - times["svi_fixed"]) / steps


once = {o: paid_once(o) for o in ORIGINS}
single = [break_even(o, 1) for o in ORIGINS]
batch = [break_even(o, panel[o]["cold"]) for o in ORIGINS]
check(
    "networks per score",
    {config[o]["network_seeds"] for o in ORIGINS},
    {5},
    (
        "is the mean over five networks",
        "We train five networks from five random seeds, and a score of `amortized` is the mean "
        "over the five",
    ),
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
    (91.2, 91.5),
    r"between $91.2\%$ and $91.5\%$ for the network",
)
check(
    "largest offset from the nominal coverage (points)",
    round(max(abs(c - n) for c, n in (pooled(o, "planned", "amortized") for o in ORIGINS)), 1),
    3.6,
    "off their nominal level by at most $3.6$ points",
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
    (6, 11),
    r"which are $6\%$ to $11\%$ of the forecast days",
)


def lifts(origin: int, root: Path = RESULTS) -> pl.DataFrame:
    """Return the lift at full availability of every cold series and method of one origin."""
    frame = pl.concat(
        [
            table(origin, "counterfactual.parquet", root),
            table(origin, "counterfactual_chronos.parquet", root),
        ]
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


LIFT = {root: {o: lifts(o, root) for o in ORIGINS} for root in (RESULTS, V1)}
lift = LIFT[RESULTS]


def per_origin(method: str, statistic: pl.Expr, root: Path = RESULTS) -> list[float]:
    """Return a statistic of the lifts of one method, per origin."""
    return [
        LIFT[root][o].filter(pl.col("method") == method).select(statistic).item() for o in ORIGINS
    ]


low = pl.col("lift").filter(pl.col("plan") < 0.8).median()
check(
    "series with a lift, per method: every cold series",
    {o: set(lift[o].group_by("method").len()["len"]) for o in ORIGINS},
    {o: {panel[o]["cold"]} for o in ORIGINS},
    "shows one series and the lift of every cold series",
)
check(
    "network, median lift below a plan of 80% (%)",
    span(per_origin("amortized", low), 1),
    (13.2, 14.5),
    (r"it rises by a median of $13.2\%$ to $14.5\%$", r"is $13.2\%$ to $14.5\%$ for the network"),
)
check(
    "LightGBM, plan below 80%: median lift, and series with a negative lift (%)",
    (
        span(per_origin("LightGBM", low), 1),
        span(
            per_origin(
                "LightGBM", 100 * (pl.col("lift").filter(pl.col("plan") < 0.8) < -1e-9).mean()
            ),
            1,
        ),
    ),
    ((7.9, 9.3), (4.9, 10.7)),
    r"and $7.9\%$ to $9.3\%$ for LightGBM, and LightGBM lowers its forecast for $4.9\%$ to "
    r"$10.7\%$ of these series",
)
check(
    "LightGBM: series with a negative lift (%), version 2 and version 1, the median negative "
    "lift (%) and the lowest lift (%)",
    (
        span([100 * v for v in per_origin("LightGBM", NEGATIVE.mean())], 1),
        span([100 * v for v in per_origin("LightGBM", NEGATIVE.mean(), V1)], 1),
        span([-v for v in per_origin("LightGBM", pl.col("lift").filter(NEGATIVE).median())], 1),
        round(-min(per_origin("LightGBM", pl.col("lift").min())), 1),
    ),
    ((47.5, 68.0), (12.5, 45.0), (2.8, 3.5), 16.3),
    (
        r"and lowers its forecast for $47.5\%$ to $68.0\%$ of the series. No method",
        r"LightGBM for $47.5\%$ to $68.0\%$ of them",
        r"LightGBM lowers the forecast of $47.5\%$ to $68.0\%$ of the series, against $12.5\%$ to "
        r"$45.0\%$ in version $1$",
        r"a negative lift of LightGBM has a median of $2.8\%$ to $3.5\%$, and the largest one is "
        r"$16.3\%$",
    ),
)
check(
    "LightGBM: series with a negative lift (%), in the findings and in the conclusions",
    span([100 * v for v in per_origin("LightGBM", NEGATIVE.mean())], 1),
    (47.5, 68.0),
    r"and it lowers its forecast for $47.5\%$ to $68.0\%$ of the series when we add stock",
    times=2,
)
check(
    "Chronos-2: series with a negative lift (%)",
    span([100 * v for v in per_origin(REPEATED, NEGATIVE.mean())], 1),
    (22.0, 35.3),
    r"and Chronos-2 for $22.0\%$ to $35.3\%$ (@tbl-lift)",
)
examples = table(76, "example_series.parquet")["unique_id"].unique().to_list()
shown = (
    lift[76]
    .filter(pl.col("method") == "amortized", pl.col("unique_id").is_in(examples))
    .sort("plan")
    .head(1)
)
check(
    "the series of the figure, plan (%)",
    (shown["unique_id"].to_list(), [round(100 * plan) for plan in shown["plan"]]),
    (["103::4"], [88]),
    r"the cold series `103::4` of origin $76$, which has a planned availability of $88\%$",
)
# The figure of the lifts ends its axis at 100% and notes the series above it, over the origins.
off_axis = pl.concat(lift.values()).filter(pl.col("lift") > 100)
above_axis = tuple(
    off_axis.filter(pl.col("method") == m).height for m in ("amortized", "LightGBM", REPEATED)
)
check(
    "lifts above 100%, over the four origins: the network, LightGBM and Chronos-2",
    above_axis,
    (9, 4, 1),
    rf"The axis of the lift ends at $100\%$, and ${above_axis[0]}$ series of the network, "
    f"${above_axis[1]}$ of LightGBM and ${above_axis[2]}$ of Chronos-2 are above it",
)
# Second review: signed lifts of Chronos-2, the offsets under realized availability
one = pl.col("lift").filter(pl.col("plan") > FULL)
check(
    "Chronos-2, lift with a plan of 1 (%)",
    (
        span(per_origin(REPEATED, one.min()), 1)[0],
        span(per_origin(REPEATED, one.max()), 1)[1],
    ),
    (-4.0, 10.5),
    r"get a lift between $-4.0\%$ and $10.5\%$",
)
realized = [
    pooled(o, "realized", "amortized")[0] - pooled(o, "realized", "amortized")[1] for o in ORIGINS
]
check(
    "offset from the nominal coverage, realized (points), and the origin with the smallest one",
    (span(realized, 1), ORIGINS[int(np.argmin(realized))]),
    ((2.2, 6.1), 34),
    "They are $2.2$ to $6.1$ points above their nominal level, the least at origin $34$",
)
effects = pl.concat([table(o, "simulated_calibration.parquet") for o in ORIGINS]).filter(
    pl.col("method") == "amortized",
    pl.col("variable").is_in(["effect_discount_magnitude", "effect_activity_flag"]),
)
check(
    "contraction of the promotion and of the discount effect with 28 days of context (%)",
    tuple(
        span(
            (
                100
                * effects.filter(pl.col("k") == 28, pl.col("variable") == variable)["contraction"]
            ).to_list(),
            0,
        )
        for variable in ("effect_activity_flag", "effect_discount_magnitude")
    ),
    ((22, 35), (2, 9)),
    r"the posterior variance of the promotion effect is $22\%$ to $35\%$ below that of the "
    r"population prior, and that of the discount effect $2\%$ to $9\%$",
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
    value: float | None, digits: int = 1, unit: str = "", *, bold: bool = False, sign: bool = False
) -> str:
    """Format a number for a table cell, in math mode and in bold on request.

    A statistic of no series (None or NaN) is printed as a dash.
    """
    if value is None or value != value:
        return "--"
    text = (
        f"{round(value, digits) + 0.0:{'+' if sign else ''},.{digits}f}".replace(",", "{,}") + unit
    )
    return f"$\\mathbf{{{text}}}$" if bold else f"${text}$"


def ends(values: Sequence[float | None]) -> str:
    """Print the smallest and the largest percentage of a list as a range."""
    low_end, high_end = span(values, 1)
    return f"{number(low_end, 1, PERCENT)} to {number(high_end, 1, PERCENT)}"


def latex(text: str) -> str:
    """Turn the backticks of a label into typewriter text."""
    return re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)


def build(
    name: str,
    rows: Sequence[tuple[str, list[str] | None]],
    *,
    align: str = "r",
    corner: str = "",
    small: bool = False,
) -> None:
    """Build a table of the paper as the lines of a LaTeX tabular, which Quarto puts into a float.

    The table has its natural width. The rows of a block are indented under its title. A table
    whose cells hold an estimate and its interval is set in a smaller size, to stay inside the
    text block (`--pages` checks it).
    """
    indent = "\\quad " if any(cells is None for _, cells in rows) else ""
    width = len(ORIGINS) + 1
    lines = [
        # The cells with a verdict are wide, so their columns stand closer.
        "\\setlength{\\tabcolsep}{" + ("4pt" if align == "l" else "9pt") + "}",
        *(["\\small"] if small else []),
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


def run_filter(origin: int, method: str, root: Path = RESULTS) -> pl.Expr:
    """Return the filter for the rows of one method of the paper in a score table."""
    primary = summary(origin, "config.json", root)["dynamics"][0]
    return (pl.col("method") == method) & pl.col("dynamics").is_in([primary, "none", "base prior"])


def lowest(values: dict[str, list[float]]) -> list[str]:
    """Return the method with the lowest value, per origin."""
    return [min(values, key=lambda m: values[m][i]) for i in range(len(ORIGINS))]


def interval_cell(center: float, low_end: float, high_end: float, *, bold: bool = False) -> str:
    """Print an estimate with its interval in brackets, all signed and with one decimal.

    An estimate of no series (NaN) is one dash.
    """
    if center != center:
        return number(center)
    return (
        f"{number(center, 1, bold=bold, sign=True)} "
        f"[{number(low_end, 1, sign=True)}, {number(high_end, 1, sign=True)}]"
    )


def excludes(low_end: float, high_end: float, value: float = 0.0) -> bool:
    """Return whether an interval leaves a value out. An interval of NaN leaves nothing out."""
    return bool(value < low_end or value > high_end)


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
def crps(origin: int, method: str, contexts: tuple[int, ...], root: Path = RESULTS) -> float:
    """Return the mean score of one method under the plan over some context lengths."""
    rows = table(origin, "scores_series.parquet", root).filter(
        pl.col("information") == "planned",
        run_filter(origin, method, root),
        pl.col("k").is_in(contexts),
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
def tails(origin: int, information: str, method: str, root: Path = RESULTS) -> pl.DataFrame:
    """Return the interval counts of one method and information set."""
    return table(origin, "scores_tails.parquet", root).filter(
        pl.col("information") == information,
        run_filter(origin, method, root),
        pl.col("k").is_in(CONTEXTS),
    )


def share(cells: pl.DataFrame) -> float:
    """Return the share of the sales inside the interval, in percent. No cell gives NaN."""
    return 100 * cells.select(pl.col("covered").sum() / pl.col("cells").sum()).item()


def above(cells: pl.DataFrame) -> float:
    """Return the share of the sales above the interval, in percent."""
    return 100 * cells.select(pl.col("above").sum() / pl.col("cells").sum()).item()


def nominal(cells: pl.DataFrame) -> float:
    """Return the nominal level of the interval, in percent."""
    clipped = pl.col("cells").filter(pl.col("lower_at_zero")).sum() / pl.col("cells").sum()
    return 100 * (0.9 + 0.05 * cells.select(clipped).item())


planned = {m: [tails(o, "planned", m) for o in ORIGINS] for m in METHODS}
offsets = {m: [share(cells) - nominal(cells) for cells in planned[m]] for m in METHODS}
closest = lowest({m: [abs(v) for v in offsets[m]] for m in METHODS})
network = planned["amortized"]
above_short = [above(cells.filter(pl.col("k") == 3)) for cells in network]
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
        (
            "Sales above the interval, $3$ days of context",
            [number(v, 1, r"\%") for v in above_short],
        ),
    ],
)
check(
    "sales above the interval (%): all the context lengths and 3 days, and the two origins with "
    "the lowest share in each case",
    (
        span([above(cells) for cells in network], 1),
        span(above_short, 1),
        sorted(np.array(ORIGINS)[np.argsort([above(cells) for cells in network])[:2]].tolist()),
        sorted(np.array(ORIGINS)[np.argsort(above_short)[:2]].tolist()),
    ),
    ((2.4, 5.3), (1.2, 5.4), [48, 62], [48, 62]),
    (
        r"$2.4\%$ to $5.3\%$ of the sales are above that end, where we expect $5\%$, and with $3$ "
        r"days of context $1.2\%$ to $5.4\%$ are",
        "In both cases the share is lowest at origins $48$ and $62$",
    ),
)
check(
    "nominal level of the six methods (%)",
    span([nominal(cells) for m in METHODS for cells in planned[m]], 1),
    (90.0, 92.2),
    r"which gives $90.0\%$ to $92.2\%$",
)
stockout_misses = [
    cells.filter(pl.col("k") == 28, pl.col("stratum") == "below half") for cells in network
]
check(
    "stockout days, 28 days of context: most of the misses are sales below the interval",
    all(c.select(pl.col("below").sum() > pl.col("above").sum()).item() for c in stockout_misses),
    True,
    (
        "with most of the missed sales below them",
        "most of these misses are sales below the interval",
    ),
)
by_context = {
    o: [share(cells.filter(pl.col("k") == k)) for k in CONTEXTS]
    for o, cells in zip(ORIGINS, network, strict=True)
}
check(
    "coverage with three days, at most (%)",
    round(max(share(cells.filter(pl.col("k") == 3)) for cells in network), 1),
    97.3,
    r"they contain up to $97.3\%$ of the sales",
)
check(
    "LightGBM: every offset is negative, and their size (points)",
    (max(offsets["LightGBM"]) < 0, span([-v for v in offsets["LightGBM"]], 1)),
    (True, (3.6, 13.3)),
    "the intervals of LightGBM are too narrow at every origin, by $3.6$ to $13.3$ points",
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
    ((0.78, 0.87), (81, 90)),
    r"with a rank correlation of $0.78$ to $0.87$, and the lift of LightGBM is the smaller one for "
    r"$81\%$ to $90\%$ of them",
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
    for n in ("1_series", batch_key(o))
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
            f"Network, {count(COLD)} new series (s)",
            [number(timings[o][batch_key(o)]["amortized"], 2, bold=True) for o in ORIGINS],
        ),
        (
            f"Refit, {count(COLD)} new series (s)",
            [number(timings[o][batch_key(o)]["svi"], 1) for o in ORIGINS],
        ),
        (
            "Warm fit, once per origin (s)",
            [number(summary(o, "warm.json")["seconds"], 0) for o in ORIGINS],
        ),
        (
            "Simulation and training of one network, once per origin (s)",
            [number(once[o], 0) for o in ORIGINS],
        ),
        (
            f"Break-even, new series in batches of {count(COLD)}",
            [number(round(v, -2), 0) for v in batch],
        ),
        (
            "All stages of the origin (min)",
            [number(sum(config[o]["stage_seconds"].values()) / 60, 0) for o in ORIGINS],
        ),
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
    (23.2, True),
    r"each of them has at least one day without stock, as $23.2\%$ of the "
    + f"{count(COLD)} cold series do",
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
        "79::1",
        ["2024-06-13", "2024-06-14", "2024-06-16", "2024-06-17", "2024-06-21"],
        0.0,
        (0.1, 0.2),
        (2.4, 4.0),
    ),
    (
        "the series `79::1` has no stock on five of the forecast days (2024-06-13, 2024-06-14, "
        "2024-06-16, 2024-06-17 and 2024-06-21)",
        "the mean of the sales forecast is $0.1$ to $0.2$ units per day",
        "the mean of the demand forecast is $2.4$ to $4.0$ units per day",
    ),
)
check(
    "days with a full shelf: largest gap between the two forecasts",
    demand.filter(pl.col("availability") > FULL)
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
    (33, 157),
    r"the demand forecast of the six series is $33\%$ to $157\%$ above their sales forecast",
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
    (panel[76]["cold"], 7.1),
    r"against a median of $7.1\%$ over the " + f"{count(COLD)} cold series",
)


def last_commits(stage: str, root: Path = RESULTS) -> set[str]:
    """Return the commit of the last run of a stage at every origin."""
    commits = set()
    for o in ORIGINS:
        log = (root / f"origin_{o}" / "runs.jsonl").read_text().splitlines()
        runs = [line for line in map(json.loads, log) if line["stage"] == stage]
        commits.add(runs[-1]["commit"][:7])
    return commits


check(
    "commits of the last run of the counterfactual stages: those of the tables",
    {stage: last_commits(stage) for stage in ("counterfactual", "counterfactual_chronos")},
    {
        stage: {config[o]["commit"][:7] for o in ORIGINS}
        for stage in ("counterfactual", "counterfactual_chronos")
    },
    "All the numbers of version $2$ come from commit `430bb35`",
)
check(
    "commit of the tables of version 1",
    ({summary(o, "config.json", V1)["commit"][:7] for o in ORIGINS}, last_commits("score", V1)),
    ({"0c80db1"}, {"0c80db1"}),
    "and those of version $1$ from commit `0c80db1`",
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
    values = dict(frame.group_by("method").agg(statistic.round(digits).alias("value")).iter_rows())
    return [values[m] for m in ("amortized", "LightGBM", REPEATED)]


# The figure of the three methods under the recorded and at full availability
six = scenario_pairs(76).filter(pl.col("unique_id").is_in(demand_ids))
without = six.filter(pl.col("availability") == 0)
shelf = six.filter(pl.col("availability") > FULL)
check(
    "six series: days without stock, their sales per day, and days with a full shelf",
    (
        without.filter(pl.col("method") == "amortized").height,
        without.filter(pl.col("method") == "amortized").select(pl.col("y").mean().round(2)).item(),
        shelf.filter(pl.col("method") == "amortized").height,
    ),
    (34, 0.02, 14),
    (
        "Over the $34$ such days of the six series",
        "the stores sold $0.02$ units per day on these days",
    ),
)
STOCKLESS = (
    "the mean forecast of LightGBM goes from $0.2$ units per day under the recorded availability "
    "to $2.5$ at an availability of $1$, close to the network's $0.1$ and $2.3$. "
    "The forecast of Chronos-2 stays near $2.1$ units per day in both scenarios ($2.1$ and $2.2$)"
)
check(
    "days without stock: mean forecast under the recorded availability (units per day)",
    by_method(without, pl.col("recorded").mean(), 1),
    [0.1, 0.2, 2.1],
    STOCKLESS,
)
check(
    "days without stock: mean forecast at an availability of 1 (units per day)",
    by_method(without, pl.col("full").mean(), 1),
    [2.3, 2.5, 2.2],
    STOCKLESS,
)
check(
    "days with a full shelf, all cold series and origins: days where the two forecasts differ",
    sum(
        by_method(
            scenario_pairs(o).filter(pl.col("availability") > FULL),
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
    [(0.0, 0.0), (14.7, 26.1), (32.6, 44.0)],
    r"LightGBM lowers the $14$-day forecast of $14.7\%$ to $26.1\%$ of the series, depending on "
    r"the origin, and Chronos-2 that of $32.6\%$ to $44.0\%$. The network lowers none",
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
        "the network is the only method whose score is among the two lowest at every origin "
        "(@tbl-scores-short",
        "the network is the only method whose score is among the two lowest at every origin. "
        "Without any sales",
    ),
)
check(
    "three days: largest gap to the lowest score of an origin (%)",
    [
        round(100 * max(short[o][m] / min(short[o].values()) - 1 for o in ORIGINS), 1)
        for m in ("amortized", REFIT, "LightGBM")
    ],
    [12.0, 13.2, 7.0],
    r"LightGBM is also at most $7.0\%$ above the lowest score of an origin, against $12.0\%$ for "
    r"the network and $13.2\%$ for the refit",
)
mean_short = {m: sum(short[o][m] for o in ORIGINS) / len(ORIGINS) for m in FIGURE}
check(
    "three days: mean score over the origins, and the method with the lowest one",
    (
        [round(mean_short[m], 2) for m in ("amortized", REFIT, "LightGBM")],
        min(mean_short, key=mean_short.__getitem__),
    ),
    ([0.87, 0.89, 0.85], "LightGBM"),
    "LightGBM has the lowest mean over the four origins ($0.85$, against $0.87$ for the network "
    "and $0.89$ for the refit)",
)
check(
    "three days: the method with the lowest score at each origin",
    [min(short[o], key=short[o].__getitem__) for o in ORIGINS],
    [REFIT, "LightGBM", "LightGBM", "amortized"],
    (
        "The network has the lowest score with $3$ days only at origin $76$, though: "
        "the refit is lower at origin $34$, and LightGBM at origins $48$ and $62$",
        "although LightGBM has the lowest score at two of them",
    ),
)
gaps = {
    k: [max(scores_at(o, k).values()) - min(scores_at(o, k).values()) for o in ORIGINS]
    for k in CONTEXTS
}
closing = [i for i in range(len(ORIGINS)) if gaps[28][i] < gaps[3][i]]
check(
    "origins where the gap between the highest and the lowest score is smaller with 28 days than with 3",
    [ORIGINS[i] for i in closing],
    [48, 62, 76],
    "With a longer context the six methods are closer together at origins $48$, $62$ and $76$, "
    "where the gap",
)
check(
    "the gap at these origins: 3 and 28 days",
    (span([gaps[3][i] for i in closing], 2), span([gaps[28][i] for i in closing], 2)),
    ((0.14, 0.28), (0.07, 0.08)),
    "is $0.14$ to $0.28$ units with $3$ days and $0.07$ to $0.08$ units with $28$ days",
)
check(
    "the gap at the other origins: 3 and 28 days",
    {
        o: (round(gaps[3][i], 2), round(gaps[28][i], 2))
        for i, o in enumerate(ORIGINS)
        if i not in closing
    },
    {34: (0.1, 0.1)},
    "At origin $34$ the gap is $0.10$ units with $3$ days and with $28$ days",
)
check(
    "origins where the gap closes: more than half of its fall is between 3 and 7 days",
    all(gaps[3][i] - gaps[7][i] > 0.5 * (gaps[3][i] - gaps[28][i]) for i in closing),
    True,
    "most of this fall happens between $3$ and $7$ days",
)

# What is paid once per forecast date, and the refit on the whole history
check(
    "warm fit, simulation and training (min)",
    span([(summary(o, "warm.json")["seconds"] + once[o]) / 60 for o in ORIGINS], 0),
    (6, 7),
    (
        "After $6$ to $7$ minutes of work per forecast date",
        "which takes $6$ to $7$ minutes on the GPU",
    ),
)
check(
    "refit: origins where the whole history has a higher score than the last 28 days",
    [o for o in ORIGINS if crps(o, REFIT, (o,)) > crps(o, REFIT, (28,))],
    [34, 48, 62, 76],
    "At every origin a refit on the whole history has a higher score",
)
check(
    "refit at origin 76: the whole history and the last 28 days",
    (round(crps(76, REFIT, (76,)), 3), round(crps(76, REFIT, (28,)), 3)),
    (0.874, 0.833),
    "($0.874$ against $0.833$ at origin $76$",
)
check(
    "the network against the refit (%): the gain of the network, and the largest difference",
    (
        span([-v for v in percents("amortized", REFIT, "all")], 1),
        max(abs(v) for v in percents("amortized", REFIT, "all")),
    ),
    ((0.5, 0.9), 0.9),
    (
        r"the score of the network is $0.5\%$ to $0.9\%$ lower than the score of the refit",
        r"the network and the refit differ by $0.9\%$ at most",
    ),
)
check(
    "origins whose interval passes, per context length",
    {k: [o for i, o in enumerate(ORIGINS) if passes[k][i]] for k in CONTEXTS},
    {3: [], 7: [], 14: [34, 62, 76], 28: [48, 62, 76]},
    (
        "No origin passes with $3$ or with $7$ days of context. With $14$ days the origins $34$, "
        "$62$ and $76$ pass, and with $28$ days the origins $48$, $62$ and $76$",
        "The forecast intervals pass our check only with $14$ or $28$ days of sales, and not at "
        "every date",
        "**pass our check only with $14$ or $28$ days of context**, and not at every date",
    ),
)
check(
    "origins where both versions of Chronos-2 are closer to their nominal level than the network",
    [
        o
        for i, o in enumerate(ORIGINS)
        if max(abs(offsets[m][i]) for m in (AHEAD, REPEATED)) < abs(offsets["amortized"][i])
    ],
    [48, 62],
    "Both versions of Chronos-2 are closer to their own level at origins $48$ and $62$",
)
check(
    "origins where LightGBM has the highest, and the lowest, mean score of the six methods",
    tuple(
        [
            o
            for i, o in enumerate(ORIGINS)
            if pick(mean_score, key=lambda m, i=i: mean_score[m][i]) == "LightGBM"
        ]
        for pick in (max, min)
    ),
    ([34], [48, 62]),
    "LightGBM has the highest score at origin $34$ and the lowest at origins $48$ and $62$",
)
check(
    "warm fit (s)",
    span([summary(o, "warm.json")["seconds"] for o in ORIGINS], 0),
    (70, 115),
    "$70$ to $115$ seconds on the GPU",
)
check(
    "simulation and training of one network (s), and their median over the origins (min)",
    (span([once[o] for o in ORIGINS], 0), round(float(np.median(list(once.values()))) / 60)),
    ((273, 330), 5),
    "take $273$ to $330$ seconds per origin, about $5$ minutes",
)
batch_v1 = [break_even(o, panel_v1[o]["cold"], V1) for o in ORIGINS]
check(
    f"break-even in batches of the size of the cold set ({COLD} series, and {COLD_V1} in version "
    "1): the series rounded to hundreds, whether they are more than one batch at every origin, "
    "and the batches, in both versions",
    (
        span(batch, -2),
        all(v > COLD for v in batch),
        span([v / COLD for v in batch], 0),
        span(batch_v1, -2),
        span([v / COLD_V1 for v in batch_v1], 0),
    ),
    ((10_600, 12_000), True, (11, 12), (3_100, 3_300), (16, 17)),
    (
        "The network pays this back after $10{,}600$ to $12{,}000$ new series in batches of "
        f"{count(COLD)}",
        "which is more than the one batch per origin of this study",
        "and the simulations and the training pay off after $10{,}600$ to $12{,}000$ new series",
        "it needs $10{,}600$ to $12{,}000$ series, against $3{,}100$ to $3{,}300$ in version $1$, "
        f"which is later in series and earlier in batches ($11$ to $12$ batches of {count(COLD)} "
        f"against $16$ to $17$ batches of {count(COLD_V1)})",
        f"and in batches after $11$ to $12$ batches of {count(COLD)}",
    ),
)
check(
    "products of the panel",
    span([panel[o]["products"] for o in ORIGINS], 0),
    (128, 135),
    "The panel covers $128$ to $135$ of the",
)
check(
    "series in the five largest products (%)",
    span([100 * panel[o]["share_of_series_in_top_five_products"] for o in ORIGINS], 0),
    (39, 46),
    r"five of them hold $39\%$ to $46\%$ of its series",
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
    (0.24, 0.29),
    r"a holiday adds $0.24$ to $0.29$ times the sales of an average day",
)
check(
    "discount and promotion effects of the population prior: the mean of each, the standard "
    "deviation of both, and the base prior",
    (
        *(span([prior_of(o, c, "loc") for o in ORIGINS], 2) for c in TWO_EFFECTS),
        span([prior_of(o, c, "scale") for o in ORIGINS for c in TWO_EFFECTS], 2),
        {
            (prior_of(o, c, "base_loc"), prior_of(o, c, "base_scale"))
            for o in ORIGINS
            for c in TWO_EFFECTS
        },
    ),
    ((0.07, 0.21), (0.09, 0.11), (0.36, 0.47), {(0.0, 0.5)}),
    r"Their means are $0.07$ to $0.21$ for the discount and $0.09$ to $0.11$ for the promotion, "
    r"with a standard deviation of $0.36$ to $0.47$, against $0$ and $0.5$ in the base prior",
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
    ((36.5, 52.0), (15.8, 28.7)),
    (
        r"$36.5\%$ to $52.0\%$ of the warm series have no promotion day before the forecast date",
        r"and $15.8\%$ to $28.7\%$ no change of discount",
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
    tuple(
        (
            round(weeks.select(pl.col("y").mean()).item(), 1),
            round(100 * weeks.select(pl.col("availability").mean()).item()),
        )
        for weeks in (three_weeks, fortnight)
    ),
    ((2.0, 85), (2.8, 82)),
    r"it sells $2.0$ units a day on average, and in the two weeks from that day on $2.8$ units a "
    r"day, at a mean availability of $85\%$ and $82\%$",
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
    (11, -1.5),
    r"are $11\%$ above those of the two weeks before, whereas the sales of the median series fall "
    r"slightly ($-1.5\%$)",
)
check(
    "cold series of origin 34: mean availability before and after the jump (%)",
    (round(100 * sides["before"][1]), round(100 * sides["after"][1])),
    (80, 83),
    r"Their mean availability rises from $80\%$ to $83\%$ over the same weeks",
)
check(
    "products of the cold series",
    span([panel[o]["cold_products"] for o in ORIGINS], 0),
    (76, 86),
    r"of which the cold series have $76$ to $86$",
)
check(
    "refit at origin 62: the whole history and the last 28 days, and the origin where the two "
    "are closest",
    (
        (round(crps(62, REFIT, (62,)), 3), round(crps(62, REFIT, (28,)), 3)),
        min(ORIGINS, key=lambda o: crps(o, REFIT, (o,)) - crps(o, REFIT, (28,))),
    ),
    ((0.777, 0.775), 62),
    r"and $0.777$ against $0.775$ at origin $62$, where the two are closest)",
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
    (21, (87.2, 91.2)),
    r"contains the true value in $87.2\%$ to $91.2\%$ of the series for each of the $21$ "
    "quantities",
)
check(
    "simulations: coverage of the true demand level by the refit (%), below 90% everywhere",
    (
        span(of_refit.filter(pl.col("variable") == "demand_level")["coverage"].to_list(), 1),
        of_refit.filter(pl.col("variable") == "demand_level")
        .select(pl.col("coverage").max() < 90)
        .item(),
    ),
    ((78.3, 88.1), True),
    r"and for the demand level that of the refit contains it in $78.3\%$ to $88.1\%$",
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
    ((4.3, 8.8), (4.9, 10.7), {"better"}),
    (
        r"is $4.3\%$ to $8.8\%$ lower under planned availability",
        r"and $4.9\%$ to $10.7\%$ lower under recorded availability",
    ),
)
network_seeds = {o: seed_scores(o, "amortized") for o in ORIGINS}
check(
    "the five networks of an origin: largest spread of their scores, in units and in percent",
    (
        {len(scores) for scores in network_seeds.values()},
        round(max(max(scores) - min(scores) for scores in network_seeds.values()), 3),
        round(max(100 * (max(scores) / min(scores) - 1) for scores in network_seeds.values()), 1),
    ),
    ({5}, 0.01, 1.2),
    r"differ by $0.010$ units at most, which is $1.2\%$ of the score",
)
check(
    "three days of context against none, the network against the forecast from the prior (%)",
    span([100 * (1 - crps(o, "amortized", (3,)) / no_history[o][0]) for o in ORIGINS], 0),
    (40, 49),
    r"the score of the network is $40\%$ to $49\%$ lower than with none",
)
average = [crps(o, "HistoricAverage", (3,)) for o in ORIGINS]
check(
    "three days: the average of the context, the refit with the base prior, and whether the "
    "refit is above the average at every origin",
    (
        [round(v, 2) for v in average],
        span(short_score[BASE], 2),
        all(b > a for b, a in zip(short_score[BASE], average, strict=True)),
    ),
    ([1.02, 1.01, 0.92, 0.97], (0.95, 1.05), True),
    (
        r"scores $1.02$, $1.01$, $0.92$ and $0.97$ at the four origins",
        r"is above this average at every origin ($0.95$ to $1.05$)",
    ),
)
check(
    "three days: the network and the refit below the average of the context (%)",
    tuple(
        span([100 * (1 - s / a) for s, a in zip(short_score[m], average, strict=True)], 1)
        for m in ("amortized", REFIT)
    ),
    ((7.6, 16.1), (8.1, 12.2)),
    r"the network is $7.6\%$ to $16.1\%$ below the average, and the refit $8.1\%$ to $12.2\%$",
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
    ((14.5, 23.7), {"better"}),
    r"by $14.5\%$ to $23.7\%$, with both ways of resampling",
)

forecast_days = pl.concat(
    table(o, "cold_series.parquet")
    .filter(pl.col("ds") >= date.fromisoformat(panel[o]["origin"]))
    .with_columns(pl.lit(o).alias("origin"))
    for o in ORIGINS
).with_columns((pl.col("y") / pl.col("y").mean().over("origin", "unique_id")).alias("relative"))
FULL_SHELF = pl.col("availability") > FULL
ALMOST_FULL = (pl.col("availability") >= 0.9) & (pl.col("availability") <= FULL)
check(
    "forecast days of the cold series: mean sales at 90% to 99% availability and with a full shelf",
    tuple(
        round(forecast_days.filter(days).select(pl.col("y").mean()).item(), 1)
        for days in (ALMOST_FULL, FULL_SHELF)
    ),
    (4.3, 3.4),
    r"sells $4.3$ units on average against $3.4$ for a day with a full shelf",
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
    5,
    r"as within a series it is $5\%$",
)

# The four series of the figure with the most negative lift of LightGBM
four = (
    lift[76].filter(pl.col("method") == "LightGBM").sort("lift", "unique_id")["unique_id"].head(4)
)
four_lifts = lift[76].filter(pl.col("unique_id").is_in(four.to_list()))
check(
    "the four series: products, plan (%), lift of the network and of LightGBM (%)",
    (
        len({unique_id.split("::")[1] for unique_id in four}),
        span([100 * v for v in four_lifts.filter(pl.col("method") == "LightGBM")["plan"]], 0),
        span(four_lifts.filter(pl.col("method") == "amortized")["lift"].to_list(), 1),
        span([-v for v in four_lifts.filter(pl.col("method") == "LightGBM")["lift"]], 1),
    ),
    (4, (96, 97), (0.8, 1.3), (14.5, 16.0)),
    (
        r"The four series belong to four products and have a plan of $96\%$ to $97\%$",
        r"whose forecast rises by $0.8\%$ to $1.3\%$",
        r"LightGBM lowers their forecast by $14.5\%$ to $16.0\%$ instead",
    ),
)

# The scores on stockout days and the conditions of the cost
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
    (50, 70),
    r"falls by $50\%$ to $70\%$ when it reads the recorded availability instead of the plan",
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
    .when(pl.col("availability") <= FULL)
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
    (4.6, (-13, 21), True, (46, 71)),
    (
        r"is within $4.6\%$ of the mean sales in every band of availability above zero",
        r"it is off by $-13\%$ to $+21\%$",
        r"The score of LightGBM falls by $46\%$ to $71\%$ on the same days",
    ),
)
check(
    "first call of the network (s)",
    span([timings[o]["1_series"]["amortized_first"] for o in ORIGINS], 1),
    (11.0, 12.1),
    r"The first call of the network takes $11.0$ to $12.1$ seconds",
)
# The median over the seeds: the first refit of a context length also compiles, so it is slower.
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
    "refits behind the scores: median seconds of the cold series with 3 and with 28 days",
    (span(refit_by_context[3], 0), span(refit_by_context[28], 0)),
    ((15, 16), (39, 40)),
    f"its {count(COLD)} series take "
    r"$15$ to $16$ seconds with $3$ days of context and $39$ to $40$ seconds",
)

# Version 2. The checks of the amortized Bayesian workflow (Li et al., 2024) on simulations
TRAINING_PRIOR, WIDE_PRIOR = "training prior", "prior twice as wide"
CHECKED = {"amortized": NAMES["amortized"], REFIT: NAMES[REFIT]}
development = [o for o in ORIGINS if config[o]["development"]]


def checks_table(origin: int, name: str) -> pl.DataFrame:
    """Read a table of the checks, for the reported treatment of the dynamics."""
    return table(origin, name).filter(pl.col("dynamics") == config[origin]["dynamics"][0])


@cache
def rank_band(simulations: int, bins: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return the simultaneous 95% band of the ECDF of uniform ranks, at the inner bin edges.

    The band is that of BayesFlow (Säilynoja et al., 2022), which simulates it with the global
    generator of NumPy: the seed makes the number of histograms outside the band repeatable.
    With 10,000 simulated samples that number still moves by one with the seed, which a check
    below measures, and with the default of 1,000 it moves by more.
    """
    from bayesflow.utils.ecdf import simultaneous_ecdf_bands  # after src sets the Keras backend

    np.random.seed(seed)
    _, _, lower, upper = simultaneous_ecdf_bands(
        num_estimates=simulations, num_points=bins + 1, num_simulations=10_000
    )
    return lower[1:-1], upper[1:-1]


def rank_histograms_outside(origin: int, method: str, seed: int = 0) -> tuple[int, int]:
    """Return how many rank histograms of a method leave their band, and how many there are."""
    ranks = checks_table(origin, "simulated_ranks.parquet").filter(pl.col("method") == method)
    histograms = (
        ranks.sort("bin").group_by("k", "variable", maintain_order=True).agg("simulations")
    )
    outside = 0
    for counts in histograms["simulations"].to_list():
        lower, upper = rank_band(sum(counts), len(counts), seed)
        ecdf = np.cumsum(counts)[:-1] / sum(counts)
        outside += bool(((ecdf < lower) | (ecdf > upper)).any())
    return outside, histograms.height


def recovery_correlation(origin: int, method: str, k: int) -> pl.DataFrame:
    """Return the correlation of the posterior median with the true value, per quantity."""
    return checks_table(origin, "simulated_calibration.parquet").filter(
        pl.col("method") == method, pl.col("k") == k
    )


def stored_recovery(origin: int, method: str, k: int) -> dict[str, float]:
    """Return the same correlation over the simulated series that the tables keep, per quantity.

    The stored correlation is over every simulated series, and a few series with a large error
    can drive it. The kept series are the first ones, so the two are read next to each other.
    """
    kept = checks_table(origin, "simulated_recovery.parquet").filter(
        pl.col("method") == method, pl.col("k") == k
    )
    return {
        variable: float(np.corrcoef(rows["true"].to_numpy(), rows["median"].to_numpy())[0, 1])
        for (variable,), rows in kept.group_by("variable")
    }


def level_recovery(origin: int, method: str, k: int) -> tuple[float, float]:
    """Return both correlations for the demand level: over all the series, and over the kept."""
    rows = recovery_correlation(origin, method, k).filter(pl.col("variable") == "demand_level")
    return (
        rows.select(pl.col("recovery_correlation").mean()).item(),
        stored_recovery(origin, method, k)["demand_level"],
    )


def median_recovery(origin: int, method: str, k: int) -> tuple[float, float]:
    """Return the median of both correlations over the quantities."""
    stored = recovery_correlation(origin, method, k)
    return (
        stored.select(pl.col("recovery_correlation").median()).item(),
        float(np.median(list(stored_recovery(origin, method, k).values()))),
    )


def simulated_flags(
    origin: int, simulations: str, method: str = "amortized", k: int | None = None
) -> pl.DataFrame:
    """Return the simulated series and those whose interval holds the true level, by flag."""
    return (
        checks_table(origin, "simulated_flags.parquet")
        .filter(
            pl.col("simulations") == simulations,
            pl.col("method") == method,
            pl.lit(k is None) | (pl.col("k") == k),
        )
        .group_by("flagged")
        .agg(pl.col("series", "covered").sum())
    )


def flagged_share(origin: int, simulations: str, k: int | None = None) -> float:
    """Return the share of a simulated set that the test flags, in percent."""
    flags = simulated_flags(origin, simulations, k=k)
    return (
        100
        * flags.select(
            pl.col("series").filter(pl.col("flagged")).sum() / pl.col("series").sum()
        ).item()
    )


def level_coverage_by_flag(origin: int, simulations: str, method: str, *, flagged: bool) -> float:
    """Return how often the 90% interval of the demand level holds the true one, in percent."""
    flags = simulated_flags(origin, simulations, method).filter(pl.col("flagged") == flagged)
    return 100 * flags.select(pl.col("covered").sum() / pl.col("series").sum()).item()


def cold_flags(origin: int) -> pl.DataFrame:
    """Return the flag of every cold series for every network and context length."""
    return checks_table(origin, "summary_distances.parquet").with_columns(
        (pl.col("distance") > pl.col("threshold")).alias("flagged")
    )


def median_distance(origin: int, simulations: str | None = None) -> float:
    """Return the median distance of a simulated set, or of the cold series (first network)."""
    if simulations is None:
        distances = cold_flags(origin).filter(pl.col("seed") == 0)
    else:
        distances = checks_table(origin, "simulated_distances.parquet").filter(
            pl.col("simulations") == simulations
        )
    return distances.select(pl.col("distance").median()).item()


outside = {m: [rank_histograms_outside(o, m) for o in ORIGINS] for m in CHECKED}
simulated_share = {s: [flagged_share(o, s) for o in ORIGINS] for s in (TRAINING_PRIOR, WIDE_PRIOR)}
cold_share = [100 * cold_flags(o).select(pl.col("flagged").mean()).item() for o in ORIGINS]
histograms = {total for m in CHECKED for _, total in outside[m]}
build(
    "tbl-checks",
    [
        block(
            "Rank histograms outside their $95\\%$ band, of "
            + " or ".join(count(total) for total in sorted(histograms))
        ),
        *[(label, [number(n, 0) for n, _ in outside[m]]) for m, label in CHECKED.items()],
        block("Recovery of the demand level: correlation"),
        *[
            (
                f"{label}, ${k}$ days of context",
                [number(level_recovery(o, m, k)[0], 2) for o in ORIGINS],
            )
            for m, label in CHECKED.items()
            for k in (CONTEXTS[0], CONTEXTS[-1])
        ],
        block("Series flagged by the out-of-distribution test"),
        (
            "Simulated series, prior of the training",
            [number(v, 1, PERCENT) for v in simulated_share[TRAINING_PRIOR]],
        ),
        (
            "Simulated series, prior twice as wide",
            [number(v, 1, PERCENT) for v in simulated_share[WIDE_PRIOR]],
        ),
        ("Cold series", [number(v, 1, PERCENT) for v in cold_share]),
    ],
)
build(
    "tbl-flags-simulated",
    [
        row
        for simulations, title in (
            (TRAINING_PRIOR, "Simulated series from the prior of the training"),
            (WIDE_PRIOR, "Simulated series from a prior twice as wide"),
        )
        for row in (
            block(title),
            *[
                (
                    f"{label}, {group} series",
                    [
                        number(
                            level_coverage_by_flag(o, simulations, m, flagged=flagged), 1, PERCENT
                        )
                        for o in ORIGINS
                    ],
                )
                for m, label in CHECKED.items()
                for flagged, group in ((True, "flagged"), (False, "other"))
            ],
        )
    ],
)
check(
    "simulations of the checks, draws of a rank, bins of a histogram",
    {
        (
            config[o]["check_simulations"],
            config[o]["posterior_draws"] - 1,
            checks_table(o, "simulated_ranks.parquet")["bin"].n_unique(),
        )
        for o in ORIGINS
    },
    {(2_000, 199, 20)},
    (
        "on $2{,}000$ series simulated from the population prior",
        "the rank of the true value among $199$ posterior draws",
        "in $20$ bins",
    ),
)
check(
    "rank histograms of a method at an origin (quantities, context lengths), and 5% of them",
    (
        {
            (
                checks_table(o, "simulated_ranks.parquet")["variable"].n_unique(),
                checks_table(o, "simulated_ranks.parquet")["k"].n_unique(),
            )
            for o in ORIGINS
        },
        histograms,
        {round(0.05 * total) for total in histograms},
    ),
    ({(21, 4)}, {84}, {4}),
    r"$21 \times 4 = 84$ histograms for each method at an origin, of which about $4$ leave their "
    "band by chance",
)
check(
    "rank histograms outside their band, per origin: the network and the refit, and the origin "
    "with the most for the network",
    (
        *([n for n, _ in outside[m]] for m in CHECKED),
        ORIGINS[int(np.argmax([n for n, _ in outside["amortized"]]))],
    ),
    ([14, 8, 7, 6], [64, 65, 70, 72], 34),
    (
        "$6$ to $14$ of the network leave their band, with the most at origin $34$",
        "while $64$ to $72$ of the refit leave theirs",
        "$6$ to $14$ of the $84$ rank histograms of the network leave their band, where we "
        "expect about $4$, against $64$ to $72$ for the refit",
        "($6$ to $14$ of its $84$ rank histograms leave their band, where we expect about $4$), "
        "and the mean-field refit is not ($64$ to $72$)",
    ),
)
check(
    "rank histograms outside their band: largest change of a count over eight seeds of the "
    "simulated band",
    max(
        abs(rank_histograms_outside(o, m, seed)[0] - count_of_first_seed)
        for m in CHECKED
        for o, (count_of_first_seed, _) in zip(ORIGINS, outside[m], strict=True)
        for seed in range(1, 8)
    ),
    1,
    "The band is simulated, and with another seed a count moves by at most one",
)
check(
    "recovery of the demand level, network and refit, with 3 and with 28 days: the correlation "
    "over all the simulated series",
    {
        (m, k): span([level_recovery(o, m, k)[0] for o in ORIGINS], 2)
        for m in CHECKED
        for k in (CONTEXTS[0], CONTEXTS[-1])
    },
    {
        ("amortized", 3): (0.87, 0.92),
        ("amortized", 28): (0.98, 0.99),
        (REFIT, 3): (0.86, 0.91),
        (REFIT, 28): (0.54, 0.94),
    },
    (
        "Its correlation for the network is $0.87$ to $0.92$ with $3$ days of context and $0.98$ "
        "to $0.99$ with $28$ days",
        "For the refit it is $0.86$ to $0.91$ with $3$ days and $0.54$ to $0.94$ with $28$ days",
    ),
)
lowest_recovery = min(ORIGINS, key=lambda o: level_recovery(o, REFIT, CONTEXTS[-1])[1])
kept_level = (
    checks_table(lowest_recovery, "simulated_recovery.parquet")
    .filter(
        pl.col("method") == REFIT,
        pl.col("k") == CONTEXTS[-1],
        pl.col("variable") == "demand_level",
    )
    .sort((pl.col("median") - pl.col("true")).abs())
)
check(
    "recovery of the demand level by the refit with 28 days, over the simulated series that the "
    "tables keep: their number, the origin with the lowest correlation, the correlation there, "
    "and the correlation without the two series with the largest error",
    (
        {checks_table(o, "simulated_recovery.parquet")["simulation"].n_unique() for o in ORIGINS},
        lowest_recovery,
        round(float(np.corrcoef(kept_level["true"], kept_level["median"])[0, 1]), 2),
        round(float(np.corrcoef(kept_level["true"][:-2], kept_level["median"][:-2])[0, 1]), 2),
    ),
    ({200}, 76, 0.3, 0.98),
    "among the first $200$ simulated series of origin $76$ the correlation is $0.30$, and $0.98$ "
    "without the two series with the largest error",
)
check(
    "recovery with 28 days: median correlation over the quantities, network and refit, over all "
    "the simulated series and over those that the tables keep",
    {
        m: tuple(
            span([median_recovery(o, m, CONTEXTS[-1])[i] for o in ORIGINS], 2) for i in range(2)
        )
        for m in CHECKED
    },
    {"amortized": ((0.51, 0.56), (0.51, 0.6)), REFIT: ((0.53, 0.6), (0.43, 0.63))},
    "the median correlation over the $21$ quantities is $0.51$ to $0.56$ for the network and "
    "$0.53$ to $0.60$ for the refit",
)
check(
    "out-of-distribution test: summaries per context length, their size, the level of the flag",
    (
        {config[o]["simulations_per_k"] for o in ORIGINS},
        int(found(r"summary_dim: int = (\d+)", Path("src/amortizer.py").read_text())),
        100 * float(found(r"OOD_LEVEL = ([0-9.]+)", Path("scripts/run.py").read_text())),
    ),
    ({4_096}, 32, 5.0),
    (
        r"the $4{,}096$ training simulations of that length",
        "a vector of $32$ numbers",
        r"above the $95\%$ quantile of the distances of the training simulations",
    ),
)
check(
    "flagged simulated series from the prior of the training (%)",
    span(simulated_share[TRAINING_PRIOR], 1),
    (5.2, 5.6),
    r"The test flags $5.2\%$ to $5.6\%$ of the first set",
)
check(
    "flagged simulated series from the prior twice as wide (%)",
    span(simulated_share[WIDE_PRIOR], 1),
    (34.8, 37.2),
    r"and $34.8\%$ to $37.2\%$ of the second (@tbl-checks)",
)
check(
    "flagged cold series (%): all networks, and the range over the networks of an origin",
    (
        span(cold_share, 1),
        span(
            [
                100 * share
                for o in ORIGINS
                for share in cold_flags(o)
                .group_by("seed")
                .agg(pl.col("flagged").mean())["flagged"]
            ],
            1,
        ),
    ),
    ((3.1, 6.5), (2.8, 7.2)),
    r"The test flags $3.1\%$ to $6.5\%$ of the forecasts of the cold series ($2.8\%$ to $7.2\%$ "
    "for a single network)",
)
check(
    "flagged cold series: the origins above the level of the test, and the share there with 3 "
    "and with 7 days of context (%)",
    (
        [o for o, flagged in zip(ORIGINS, cold_share, strict=True) if flagged > 5],
        [
            round(
                100
                * cold_flags(48).filter(pl.col("k") == k).select(pl.col("flagged").mean()).item(),
                1,
            )
            for k in (3, 7)
        ],
    ),
    ([48], [12.2, 9.0]),
    (
        r"below its level of $5\%$ at three origins and above it at origin $48$",
        r"At that origin it flags $12.2\%$ of the forecasts with $3$ days of context and $9.0\%$ "
        "with $7$ days",
    ),
)
check(
    "flagged cold series (%), in the findings and in the conclusions",
    span(cold_share, 1),
    (3.1, 6.5),
    r"The out-of-distribution test flags $3.1\%$ to $6.5\%$ of the forecasts of the cold series",
    times=2,
)
check(
    "coverage of the true demand level on the set twice as wide: network and refit, by flag (%)",
    {
        (m, group): span(
            [level_coverage_by_flag(o, WIDE_PRIOR, m, flagged=flagged) for o in ORIGINS], 1
        )
        for m in CHECKED
        for flagged, group in ((True, "flagged"), (False, "other"))
    },
    {
        ("amortized", "flagged"): (77.9, 80.5),
        ("amortized", "other"): (81.1, 83.4),
        (REFIT, "flagged"): (62.1, 67.5),
        (REFIT, "other"): (70.3, 77.4),
    },
    (
        r"the interval of the network contains the true demand level for $77.9\%$ to $80.5\%$ of "
        r"the flagged series and for $81.1\%$ to $83.4\%$ of the others",
        r"For the refit these shares are $62.1\%$ to $67.5\%$ and $70.3\%$ to $77.4\%$",
    ),
)
check(
    "the set twice as wide, at every origin: both methods cover less among the flagged series, "
    "and the network covers more than the refit in both groups",
    all(
        level_coverage_by_flag(o, WIDE_PRIOR, m, flagged=True)
        < level_coverage_by_flag(o, WIDE_PRIOR, m, flagged=False)
        for o in ORIGINS
        for m in CHECKED
    )
    and all(
        level_coverage_by_flag(o, WIDE_PRIOR, "amortized", flagged=flagged)
        > level_coverage_by_flag(o, WIDE_PRIOR, REFIT, flagged=flagged)
        for o in ORIGINS
        for flagged in (True, False)
    ),
    True,
    "on this set a flag marks series on which both methods cover less, and the network covers "
    "more than the refit in both groups",
)


# The limits of the gates 1, 3, 4, 5 and 6 (two ends), as fractions and as the study plan prints them.
GATE_LIMITS = (0.005, 0.02, 0.05, 0.02, 0.03, 0.07)
PLAN = Path("docs/plan_v2.md").read_text()
check(
    "the limits of the gates in the study plan: the change of the loss (%), the gap of the "
    "losses (%), the calibration error, the score against the refit (%), and the flags (%)",
    (
        float(found(r"1\. The loss of the warm fit changes by less than \$([0-9.]+)\\%\$", PLAN)),
        float(found(r"3\. The validation loss of every network is within \$([0-9.]+)\\%\$", PLAN)),
        float(found(r"4\. The calibration error .*? is below \$([0-9.]+)\$", PLAN)),
        float(found(r"5\. The score .*? is at most \$([0-9.]+)\\%\$ above", PLAN)),
        float(found(r"6\. The out-of-distribution test flags between \$([0-9.]+)\\%\$", PLAN)),
        float(
            found(r"6\. The out-of-distribution test flags between .*? and \$([0-9.]+)\\%\$", PLAN)
        ),
    ),
    tuple(round(limit * (1 if i == 2 else 100), 4) for i, limit in enumerate(GATE_LIMITS)),
    (
        r"the loss changes by less than $0.5\%$ (gate $1$)",
        r"the gap is below $2\%$ (gate $3$)",
        "the calibration error is below $0.05$ (gate $4$)",
        r"the score is at most $2\%$ above that of the refit (gate $5$)",
        r"the test flags between $3\%$ and $7\%$ of the simulated series from the prior of the "
        "training (gate $6$)",
    ),
)


def gates(origin: int) -> dict[str, list[tuple[str, float, bool]]]:
    """Return the values of the six gates of the plan at one origin, in its order.

    A gate has one value, or one per context length, each with its label, the value in the unit
    of the table and whether it passes. A verdict is decided on the value before any rounding.
    """
    warm_fit = summary(origin, "warm.json")
    change = abs(warm_fit["loss_change_over_last_5_percent"])
    naive = warm_fit["crps"]["panel model"] / warm_fit["crps"]["SeasonalNaive"] - 1
    losses = checks_table(origin, "training.parquet")
    gap = (
        losses.filter(pl.col("epoch") == pl.col("epoch").max())
        .select(((pl.col("val_loss") - pl.col("loss")) / pl.col("loss").abs()).abs().max())
        .item()
    )
    errors = dict(
        checks_table(origin, "simulated_calibration.parquet")
        .filter(pl.col("method") == "amortized")
        .group_by("k")
        .agg(pl.col("calibration_error").max())
        .iter_rows()
    )
    futures = dict(
        checks_table(origin, "simulated_predictive.parquet")
        .group_by("method", "k")
        .agg((pl.col("crps_sum").sum() / pl.col("cells").sum()).alias("crps"))
        .pivot(on="method", index="k", values="crps")
        .select("k", pl.col("amortized") / pl.col(REFIT) - 1)
        .iter_rows()
    )
    flagged = {k: flagged_share(origin, TRAINING_PRIOR, k) for k in CONTEXTS}
    # Decided on the counts: 100 * 0.07 is not exactly 7 in floating point.
    counts = {
        k: simulated_flags(origin, TRAINING_PRIOR, k=k)
        .select(
            pl.col("series").filter(pl.col("flagged")).sum().alias("flagged"),
            pl.col("series").sum(),
        )
        .row(0)
        for k in CONTEXTS
    }
    change_limit, gap_limit, error_limit, futures_limit, low_flags, high_flags = GATE_LIMITS
    inside = {
        k: round(100 * low_flags) * series <= 100 * flags <= round(100 * high_flags) * series
        for k, (flags, series) in counts.items()
    }
    return {
        "Gate 1: change of the warm fit's loss over its last $5\\%$ of steps (percent)": [
            ("All warm series", 100 * change, change < change_limit)
        ],
        "Gate 2: score of the warm fit against a seasonal naive forecast (percent)": [
            ("Forecast days of the warm series", 100 * naive, naive < 0)
        ],
        "Gate 3: largest gap of the validation to the training loss (percent)": [
            ("All networks", 100 * gap, gap < gap_limit)
        ],
        "Gate 4: largest calibration error of `amortized` over the quantities": [
            (f"${k}$ days of context", errors[k], errors[k] < error_limit) for k in CONTEXTS
        ],
        f"Gate 5: score of `amortized` against `{REFIT}` on simulated futures (percent)": [
            (f"${k}$ days of context", 100 * futures[k], futures[k] <= futures_limit)
            for k in CONTEXTS
        ],
        "Gate 6: simulated series that the test flags (percent)": [
            (f"${k}$ days of context", flagged[k], inside[k]) for k in CONTEXTS
        ],
    }


GATES = {o: gates(o) for o in ORIGINS}
GATE_FORMAT = ((2, False), (1, True), (2, False), (3, False), (1, True), (1, False))
build(
    "tbl-gates",
    [
        row
        for (title, first), (digits, sign) in zip(
            GATES[ORIGINS[0]].items(), GATE_FORMAT, strict=True
        )
        for row in (
            block(title),
            *[
                (
                    label,
                    [
                        number(value, digits, sign=sign)
                        for _, value, _ in (GATES[o][title][i] for o in ORIGINS)
                    ],
                )
                for i, (label, _, _) in enumerate(first)
            ],
        )
    ],
)
check(
    "the development origin, and the gates that pass there (every value of a gate passes)",
    (
        development,
        [
            number_of_gate
            for o in development
            for number_of_gate, values in enumerate(GATES[o].values(), 1)
            if all(passes for _, _, passes in values)
        ],
    ),
    ([62], [1, 2, 3, 4, 5, 6]),
    "and all six pass at origin $62$",
)
check(
    "the gates at every origin: the values of the table that do not pass",
    [
        (o, title)
        for o in ORIGINS
        for title, values in GATES[o].items()
        if not all(passes for _, _, passes in values)
    ],
    [],
    "Every value of the table passes",
)


# Version 2. The sales level of a cold series, and whether version 1 holds the series
cold_v1 = {
    o: set(
        table(o, "scores_series.parquet", V1)
        .filter(pl.col("method") == "amortized")["unique_id"]
        .unique()
    )
    for o in ORIGINS
}
QUARTERS = {
    1: "Lowest sales quarter",
    2: "Second sales quarter",
    3: "Third sales quarter",
    4: "Highest sales quarter",
}


def with_quarter(sales: pl.DataFrame) -> pl.DataFrame:
    """Add the quarter of every series of a frame by its sales: 4 holds the highest sales.

    The series are sorted by their sales and, for equal sales, by their id, and the quarter of the
    series at position `i` of `n` (from zero) is `1 + 4 * i // n`.
    """
    return sales.sort("sales", "unique_id").with_columns(
        (1 + 4 * pl.int_range(pl.len()) // pl.len()).alias("quarter")
    )


@cache
def sales_level(origin: int) -> pl.DataFrame:
    """Return the sales level of every cold series of version 2 at one origin.

    The level is the mean daily sales of the series over its context days, the days of
    `cold_series.parquet` before the origin. The frame also holds its quarter among the cold
    series of the origin, and whether the series is a cold series of version 1 there.
    """
    context_days = table(origin, "cold_series.parquet").filter(
        pl.col("ds") < date.fromisoformat(panel[origin]["origin"])
    )
    sales = context_days.group_by("unique_id").agg(pl.col("y").mean().alias("sales"))
    return with_quarter(sales).with_columns(
        pl.col("unique_id").is_in(sorted(cold_v1[origin])).alias("shared")
    )


def top_shared(origin: int) -> set[str]:
    """Return the shared cold series in the highest sales quarter of the shared series."""
    shared = with_quarter(sales_level(origin).filter(pl.col("shared")).drop("quarter"))
    return set(shared.filter(pl.col("quarter") == max(QUARTERS))["unique_id"])


# Version 2. The flagged cold series: an exploratory comparison with the other cold series
@cache
def flag_cells(origin: int) -> pl.DataFrame:
    """Return one row per network, context length and cold series, under the plan.

    A row holds the flag of the series for that network, the coverage and the score of the
    forecast of that network, and the scores of LightGBM and of the refit (mean over its seeds).
    The nominal coverage of a series depends on how often the lower end of its interval is at
    zero, which the tables do not hold per series, so the coverage is read against that of the
    refit on the same series and context length: the column `gap`.
    """
    scores = table(origin, "scores_series.parquet").filter(
        pl.col("information") == "planned", pl.col("k").is_in(CONTEXTS)
    )
    keys = ["seed", "k", "unique_id"]
    cells = (
        cold_flags(origin)
        .select(*keys, "flagged")
        .join(
            scores.filter(run_filter(origin, "amortized")).select(*keys, "crps", "coverage"),
            on=keys,
        )
        .with_columns(pl.lit(1.0).alias("cells"))
    )
    for method in ("LightGBM", REFIT):
        reference = (
            scores.filter(run_filter(origin, method))
            .group_by("k", "unique_id")
            .agg(
                pl.col("crps").mean().alias(method),
                pl.col("coverage").mean().alias(f"coverage of {method}"),
            )
        )
        cells = cells.join(reference, on=["k", "unique_id"]).with_columns(
            (pl.col("crps") - pl.col(method)).alias(f"against {method}")
        )
    return cells.with_columns(
        (pl.col("coverage") - pl.col(f"coverage of {REFIT}")).alias("gap")
    ).join(sales_level(origin), on="unique_id")


def flagged_in(origin: int, k: int | None, group: pl.Expr) -> float | None:
    """Return the share of flagged cells in a group of cold series, in percent."""
    cells = flag_cells(origin).filter(pl.lit(k is None) | (pl.col("k") == k), group)
    return cells.select(100 * pl.col("flagged").mean()).item()


def sales_by_flag(origin: int, k: int | None = None) -> tuple[float | None, float | None]:
    """Return the mean daily sales in the context of the flagged cells, and of the others."""
    cells = flag_cells(origin).filter(pl.lit(k is None) | (pl.col("k") == k))
    return cells.select(
        pl.col("sales").filter(pl.col("flagged")).mean().alias("flagged"),
        pl.col("sales").filter(~pl.col("flagged")).mean().alias("other"),
    ).row(0)


def difference_of_ratios(*sums: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return the ratio of the first two sums minus the ratio of the last two."""
    top, bottom, other_top, other_bottom = (values.sum(axis=axis) for values in sums)
    return top / bottom - other_top / other_bottom


class FlagReading(NamedTuple):
    """A ratio of two sums among the flagged cells and among the others, times 100."""

    flagged: float
    other: float
    difference: float
    low: float
    high: float
    flagged_volume: float  # mean of the denominator per flagged cell
    other_volume: float


def flag_difference(origin: int, top: str, bottom: str, k: int | None = None) -> FlagReading:
    """Compare the flagged cells of an origin with the other cells on a ratio of two sums.

    The cells are those of one context length, or of the four. The interval of the difference is
    the percentile bootstrap with the cold series resampled, so the cells of a series (its
    networks and context lengths) stay together. A resample without a flagged cell has no
    difference and is left out.
    """
    flagged = pl.col("flagged")
    series = (
        flag_cells(origin)
        .filter(pl.lit(k is None) | (pl.col("k") == k))
        .group_by("unique_id")
        .agg(
            pl.col(top).filter(flagged).sum().alias("top"),
            pl.col(bottom).filter(flagged).sum().alias("bottom"),
            pl.col(top).filter(~flagged).sum().alias("other_top"),
            pl.col(bottom).filter(~flagged).sum().alias("other_bottom"),
            flagged.sum().alias("flagged"),
            (~flagged).sum().alias("others"),
        )
        .sort("unique_id")
    )
    sums = tuple(series[name].to_numpy() for name in series.columns[1:5])
    cells = series["flagged"].sum(), series["others"].sum()
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateDataWarning)
        resampled = bootstrap(
            sums,
            difference_of_ratios,
            paired=True,
            vectorized=True,
            n_resamples=config[origin]["bootstrap_resamples"],
            method="percentile",
            rng=0,
        ).bootstrap_distribution
        ratios = sums[0].sum() / sums[1].sum(), sums[2].sum() / sums[3].sum()
        volumes = sums[1].sum() / cells[0], sums[3].sum() / cells[1]
    known = resampled[~np.isnan(resampled)]
    interval = np.percentile(known, [2.5, 97.5]) if known.size else (np.nan, np.nan)
    scaled = (100 * float(v) for v in (*ratios, ratios[0] - ratios[1], *interval))
    return FlagReading(*scaled, *(float(v) for v in volumes))


# The raw coverage is descriptive. The other three are read: numerator and denominator of a ratio.
RAW_COVERAGE = ("coverage", "cells")
FLAG_READINGS = {
    "coverage against the refit": ("gap", "cells"),
    "score against LightGBM": ("against LightGBM", "LightGBM"),
    "score against the refit": (f"against {REFIT}", REFIT),
}
FLAG_TITLES = {
    "coverage against the refit": (
        f"Coverage of `amortized` minus coverage of `{REFIT}` (points)"
    ),
    "score against LightGBM": (
        "Score of `amortized` against LightGBM (percent), and the score of the latter"
    ),
    "score against the refit": (
        f"Score of `amortized` against `{REFIT}` (percent), and the score of the latter"
    ),
}
raw_coverage = [flag_difference(o, *RAW_COVERAGE) for o in ORIGINS]
flag_readings = {
    reading: {k: [flag_difference(o, *ratio, k) for o in ORIGINS] for k in (None, *CONTEXTS)}
    for reading, ratio in FLAG_READINGS.items()
}


def group_cell(value: float, volume: float, reading: str) -> str:
    """Print the value of a group, with the mean reference score per cell for a relative score."""
    if reading.startswith("score"):
        return f"{number(value, 1, sign=True)} ({number(volume, 2)})"
    return number(value, 1, sign=True)


SALES_GROUPS = {label: pl.col("quarter") == quarter for quarter, label in QUARTERS.items()} | {
    "Shared cold series": pl.col("shared"),
    "New cold series": ~pl.col("shared"),
}
build(
    "tbl-flags-sales",
    [
        row
        for k in (CONTEXTS[0], CONTEXTS[-1])
        for row in (
            block(f"Flagged forecasts with ${k}$ days of context (percent)"),
            *[
                (label, [number(flagged_in(o, k, group), 1) for o in ORIGINS])
                for label, group in SALES_GROUPS.items()
            ],
        )
    ],
)
build(
    "tbl-flagged",
    [
        block("Mean daily sales in the context (units)"),
        ("Flagged series", [number(sales_by_flag(o)[0], 1) for o in ORIGINS]),
        ("Other series", [number(sales_by_flag(o)[1], 1) for o in ORIGINS]),
        block("Sales inside the $90\\%$ interval of `amortized` (percent)"),
        ("Flagged series", [number(r.flagged, 1) for r in raw_coverage]),
        ("Other series", [number(r.other, 1) for r in raw_coverage]),
        *[
            row
            for reading, by_context in flag_readings.items()
            for row in (
                block(FLAG_TITLES[reading]),
                (
                    "Flagged series",
                    [group_cell(r.flagged, r.flagged_volume, reading) for r in by_context[None]],
                ),
                (
                    "Other series",
                    [group_cell(r.other, r.other_volume, reading) for r in by_context[None]],
                ),
                (
                    "Difference",
                    [
                        interval_cell(r.difference, r.low, r.high, bold=excludes(r.low, r.high))
                        for r in by_context[None]
                    ],
                ),
            )
        ],
    ],
    align="l",
)
build(
    "tbl-flagged-context",
    [
        block("Flagged forecasts of the five networks (percent)"),
        *[
            (
                f"${k}$ days of context",
                [
                    number(
                        100
                        * cold_flags(o)
                        .filter(pl.col("k") == k)
                        .select(pl.col("flagged").mean())
                        .item(),
                        1,
                    )
                    for o in ORIGINS
                ],
            )
            for k in CONTEXTS
        ],
        block("Mean daily sales in the context of the flagged series (of the other series)"),
        *[
            (
                f"${k}$ days of context",
                [
                    f"{number(flagged, 1)} ({number(other, 1)})"
                    for flagged, other in (sales_by_flag(o, k) for o in ORIGINS)
                ],
            )
            for k in CONTEXTS
        ],
        *[
            row
            for reading, by_context in flag_readings.items()
            for row in (
                block(FLAG_TITLES[reading].split(", and")[0] + ": flagged minus other series"),
                *[
                    (
                        f"${k}$ days of context",
                        [
                            interval_cell(
                                r.difference, r.low, r.high, bold=excludes(r.low, r.high)
                            )
                            for r in by_context[k]
                        ],
                    )
                    for k in CONTEXTS
                ],
            )
        ],
    ],
    align="l",
)
check(
    "flagged against other cold series, context lengths pooled: origins where the interval of "
    "the difference excludes zero",
    {
        reading: [
            o for o, r in zip(ORIGINS, by_context[None], strict=True) if excludes(r.low, r.high)
        ]
        for reading, by_context in flag_readings.items()
    },
    {
        "coverage against the refit": [34, 62, 76],
        "score against LightGBM": [34, 76],
        "score against the refit": [48, 62],
    },
    (
        "and its interval excludes zero at origins $34$, $62$ and $76$ (@tbl-flagged)",
        "and the interval contains zero at origins $48$ and $62$",
        "with an interval that excludes zero at origins $48$ and $62$, again with both signs",
    ),
)
check(
    "flagged against other cold series, context lengths pooled: the three differences over the "
    "origins (points)",
    {
        reading: span([r.difference for r in by_context[None]], 1)
        for reading, by_context in flag_readings.items()
    },
    {
        "coverage against the refit": (1.3, 2.7),
        "score against LightGBM": (-30.9, 20.0),
        "score against the refit": (-4.4, 7.0),
    },
    (
        "The difference between the two groups is $1.3$ to $2.7$ points",
        "Against the refit the difference is $-4.4$ to $+7.0$ points",
    ),
)
check(
    "flagged against other cold series, context lengths pooled: the coverage of the network "
    "minus that of the refit on the flagged series and on the others (points)",
    tuple(
        span([getattr(r, group) for r in flag_readings["coverage against the refit"][None]], 1)
        for group in ("flagged", "other")
    ),
    ((2.3, 4.6), (0.9, 2.6)),
    (
        "the coverage of the network is $2.3$ to $4.6$ points higher on the flagged series and "
        "$0.9$ to $2.6$ points higher on the others",
        "and the refit's even less",
    ),
)
check(
    "flagged against other cold series, context lengths pooled: the difference of the score "
    "against LightGBM at the first and at the last origin (points)",
    [
        round(flag_readings["score against LightGBM"][None][i].difference, 1)
        for i in (0, len(ORIGINS) - 1)
    ],
    [-30.9, 20.0],
    "Against LightGBM the flagged series are $30.9$ points better than the others at origin "
    "$34$ and $20.0$ points worse at origin $76$",
)
check(
    "flagged against other cold series, per context length: the signs of the differences of the "
    "two scores whose interval excludes zero, per origin",
    {
        reading: {
            o: sorted(
                {
                    int(np.sign(by_context[k][i].difference))
                    for k in CONTEXTS
                    if excludes(by_context[k][i].low, by_context[k][i].high)
                }
            )
            for i, o in enumerate(ORIGINS)
        }
        for reading, by_context in flag_readings.items()
        if reading.startswith("score")
    },
    {
        "score against LightGBM": {34: [-1], 48: [-1], 62: [1], 76: [1]},
        "score against the refit": {34: [-1], 48: [-1, 1], 62: [1], 76: [-1, 1]},
    },
    "By context length, the decided differences against LightGBM are negative at origins $34$ "
    "and $48$ and positive at origins $62$ and $76$, and those against the refit have both signs "
    "at origins $48$ and $76$",
)
check(
    "share of the flags that fall on the highest sales quarter of the cold series (%)",
    span(
        [
            flag_cells(o)
            .select(100 * (pl.col("quarter") == max(QUARTERS)).filter(pl.col("flagged")).mean())
            .item()
            for o in ORIGINS
        ],
        0,
    ),
    (50, 67),
    r"$50\%$ to $67\%$ of the flags fall on the quarter of the series that sells most",
    times=3,
)
check(
    "share of the flags that fall on the highest sales quarter of the cold series (%), in the "
    "abstract",
    span(
        [
            flag_cells(o)
            .select(100 * (pl.col("quarter") == max(QUARTERS)).filter(pl.col("flagged")).mean())
            .item()
            for o in ORIGINS
        ],
        0,
    ),
    (50, 67),
    r"Of the flags of the out-of-distribution test, $50\%$ to $67\%$ fall on the quarter of the "
    "series that sells most",
)
check(
    "the coverage of the network's own interval on the flagged series and on the others (%), at "
    "the origins where it is lower on the flagged series",
    (
        [o for o, r in zip(ORIGINS, raw_coverage, strict=True) if r.flagged < r.other],
        span([r.flagged for r in raw_coverage if r.flagged < r.other], 1),
        span([r.other for r in raw_coverage if r.flagged < r.other], 1),
    ),
    ([34, 48, 62], (87.7, 92.9), (91.1, 95.1)),
    "The network's own intervals contain less of the sales of the flagged series than of the "
    r"others at origins $34$, $48$ and $62$ ($87.7\%$ to $92.9\%$ against $91.1\%$ to $95.1\%$)",
)
check(
    "mean daily sales in the context: flagged series, and the others (units)",
    tuple(span([sales_by_flag(o)[i] for o in ORIGINS], 1) for i in range(2)),
    ((4.4, 11.9), (2.9, 3.4)),
    "The flagged series sell $4.4$ to $11.9$ units a day in their context, against $2.9$ to $3.4$ "
    "for the others",
)
check(
    "flagged forecasts (%), highest and lowest sales quarter, per context length over the origins",
    {
        k: tuple(
            span([flagged_in(o, k, pl.col("quarter") == quarter) for o in ORIGINS], 1)
            for quarter in (max(QUARTERS), min(QUARTERS))
        )
        for k in CONTEXTS
    },
    {
        3: ((9.6, 27.0), (1.5, 4.9)),
        7: ((8.9, 18.2), (1.2, 3.8)),
        14: ((2.3, 8.7), (0.9, 2.6)),
        28: ((1.8, 5.0), (1.0, 2.8)),
    },
    (
        r"the test flags $9.6\%$ to $27.0\%$ of the forecasts in the highest sales quarter and "
        r"$1.5\%$ to $4.9\%$ in the lowest one",
        r"With $28$ days these shares are $1.8\%$ to $5.0\%$ and $1.0\%$ to $2.8\%$",
    ),
)
check(
    "nominal level of the network minus that of the refit, over all the cold series (points)",
    span(
        [
            nominal(ours) - nominal(theirs)
            for ours, theirs in zip(planned["amortized"], planned[REFIT], strict=True)
        ],
        1,
    ),
    (0.4, 0.6),
    "the nominal level of the network is $0.4$ to $0.6$ points above that of the refit",
)
check(
    "mean score of the reference per cell: flagged over other series, LightGBM and the refit",
    {
        reading: span([r.flagged_volume / r.other_volume for r in by_context[None]], 1)
        for reading, by_context in flag_readings.items()
        if reading.startswith("score")
    },
    {"score against LightGBM": (1.9, 3.7), "score against the refit": (2.3, 2.5)},
    "the score of LightGBM on them is $1.9$ to $3.7$ times its score on the others",
)


# Version 2. The two versions: the cold series they share, the new ones, the claims and the rest
@cache
def series_scores(origin: int, root: Path = RESULTS, information: str = "planned") -> pl.DataFrame:
    """Return the score of every method per cold series and context length.

    The score of a method with several seeds is their mean, as in the comparisons of the study.
    """
    primary = summary(origin, "config.json", root)["dynamics"][0]
    return (
        table(origin, "scores_series.parquet", root)
        .filter(
            pl.col("information") == information,
            pl.col("dynamics").is_in([primary, "none", "base prior"]),
            pl.col("k").is_in(CONTEXTS),
        )
        .group_by("method", "unique_id", "k")
        .agg(pl.col("crps").mean())
    )


def compared(scores: pl.DataFrame, method: str, reference: str, origin: int) -> Comparison | None:
    """Compare two labels of a score frame on the cells that both have, with the series resampled.

    This is `src.evaluation.paired_bootstrap` with the resamples of the origin. Fewer than two
    series give no comparison.
    """
    try:
        return paired_bootstrap(
            scores,
            method,
            reference,
            keys=("unique_id", "k"),
            n_resamples=config[origin]["bootstrap_resamples"],
        )
    except ValueError:
        return None


def bootstrapped(
    scores: pl.DataFrame, method: str, reference: str, origin: int
) -> tuple[float, float, float]:
    """Return the difference of two labels of a score frame and its 95% interval.

    All three are in percent of the reference score. No comparison gives NaN.
    """
    result = compared(scores, method, reference, origin)
    if result is None:
        return float("nan"), float("nan"), float("nan")
    scale = 100 / result.reference
    return scale * result.difference, scale * result.low, scale * result.high


def between_versions(
    origin: int,
    method: str,
    ids: set[str] | None = None,
    contexts: tuple[int, ...] = CONTEXTS,
) -> tuple[float, float, float]:
    """Return the score of version 2 minus that of version 1 on the shared cold series.

    The series can be a part of the shared ones, and the context lengths a part of the four.
    """
    both = pl.concat(
        [
            series_scores(origin, root)
            .filter(pl.col("method") == method)
            .with_columns(pl.lit(label).alias("method"))
            for label, root in (("version 2", RESULTS), ("version 1", V1))
        ]
    ).filter(
        pl.col("k").is_in(contexts),
        pl.lit(ids is None) | pl.col("unique_id").is_in(sorted(ids or ())),
    )
    return bootstrapped(both, "version 2", "version 1", origin)


def within_version(origin: int, reference: str, ids: set[str]) -> tuple[float, float, float]:
    """Return the score of the network minus that of a reference on some cold series."""
    scores = series_scores(origin).filter(pl.col("unique_id").is_in(sorted(ids)))
    return bootstrapped(scores, "amortized", reference, origin)


def without_history(origin: int, information: str) -> int:
    """Return the sign of the score of the prior run minus that of the sales of the warm series.

    The sign is that of the 95% interval with the cold series resampled, and 0 when it contains
    zero.
    """
    scores = table(origin, "scores_series.parquet").filter(
        pl.col("information") == information,
        pl.col("k") == 0,
        pl.col("dynamics").is_in([config[origin]["dynamics"][0], "none"]),
        pl.col("method").is_in(["prior", "population"]),
    )
    result = compared(
        scores.select("method", "unique_id", "k", "crps"), "prior", "population", origin
    )
    if result is None:
        msg = f"origin {origin} has no forecast without history"
        raise AssertionError(msg)
    return int(result.low > 0) - int(result.high < 0)


check(
    "no history: the sign of the interval of the score of the prior run minus that of the sales "
    "of the warm series (0 when it contains zero), planned and recorded, and the two scores "
    "under planned availability at the last origin",
    (
        {o: without_history(o, "planned") for o in ORIGINS},
        {o: without_history(o, "realized") for o in ORIGINS},
        tuple(round(v, 3) for v in no_history[ORIGINS[-1]]),
    ),
    ({34: 1, 48: 1, 62: 1, 76: 0}, {34: 0, 48: 0, 62: -1, 76: -1}, (1.726, 1.733)),
    (
        "and the two tie at origin $76$. Under recorded availability",
        "and the two tie at origin $76$. The comparison",
        "with an interval that excludes zero at origins $62$ and $76$",
    ),
)


def verdict_of(result: Comparison | None) -> str:
    """Return the verdict of the rule of the study for a comparison."""
    return "missing" if result is None else comparison_verdict(result)


def verdict_cell(result: Comparison | None) -> str:
    """Print a comparison in percent of the reference score, with its interval and its verdict."""
    if result is None:
        return number(None)
    scale = 100 / result.reference
    cell = interval_cell(scale * result.difference, scale * result.low, scale * result.high)
    return f"{cell} ({verdict_of(result)})"


def order_of_methods(origin: int, ids: set[str]) -> list[str]:
    """Return the six methods of the paper by their score on some cold series, lowest first."""
    means = (
        series_scores(origin)
        .filter(pl.col("unique_id").is_in(sorted(ids)), pl.col("method").is_in(METHODS))
        .group_by("method")
        .agg(pl.col("crps").mean())
    )
    return means.sort("crps", "method")["method"].to_list()


shared_ids = {o: cold[o] & cold_v1[o] for o in ORIGINS}
new_ids = {o: cold[o] - cold_v1[o] for o in ORIGINS}
check(
    "cold series of version 1 that are cold in version 2, and the new cold series",
    {o: (len(shared_ids[o]), len(new_ids[o])) for o in ORIGINS},
    {o: (panel_v1[o]["cold"], panel[o]["cold"] - panel_v1[o]["cold"]) for o in ORIGINS},
    (
        f"the {count(COLD_V1)} cold series of version $1$ are cold in version $2$",
        f"We call these {count(COLD_V1)} the **shared** cold series, and the other "
        f"{count(COLD - COLD_V1)} the **new** ones",
        f"The {count(COLD - COLD_V1)} new cold series have",
    ),
)
WARM_V1, SERIES_V1 = panel_v1[ORIGINS[-1]]["warm"], panel_v1[ORIGINS[-1]]["series"]
stratum = int(found(r"SPLIT_STRATUM = ([0-9_]+)", Path("src/data.py").read_text()))
check(
    "the nested split: ranks of a stratum, strata, cold series in one, and the panel of version 1",
    (stratum, SERIES / stratum, COLD / SERIES, {panel_v1[o]["series"] for o in ORIGINS}),
    (1_000, 5.0, 0.2, {stratum}),
    (
        "into five strata of $1{,}000$ ranks and draw one series in five from each",
        f"and its {count(WARM_V1)} warm series are warm",
        f"have the sales ranks {count(SERIES_V1 + 1)} to {count(SERIES)}",
        f"panels of {count(SERIES_V1)} series) and of version $2$ (a container with an L4 GPU, "
        f"panels of {count(SERIES)} series)",
    ),
)
check(
    "width of a bootstrap interval: the square root of the ratio of the cold series",
    round((COLD / COLD_V1) ** 0.5, 1),
    2.2,
    (
        f"With {count(COLD)} cold series in place of {count(COLD_V1)} a bootstrap interval is "
        r"about $2.2$ times narrower ($\sqrt{5} \approx 2.2$)"
    ),
)
check(
    "cold series of a product without a warm series",
    span([panel[o]["cold_series_of_a_product_without_a_warm_series"] for o in ORIGINS], 0),
    (2, 9),
    f"$2$ to $9$ of the {count(COLD)} cold series belong to a product that no warm series has",
)
paired = {m: [between_versions(o, m) for o in ORIGINS] for m in METHODS}
build(
    "tbl-versions-paired",
    [(NAMES[m], [interval_cell(*r, bold=excludes(*r[1:])) for r in paired[m]]) for m in METHODS],
    align="l",
)
between = {m: [round(r[0], 1) for r in paired[m]] for m in METHODS}
check(
    "paired comparison, version 2 minus version 1 on the shared series (%): the origins where "
    "the refit with the base prior and LightGBM score lower, the refit with the base prior, "
    "LightGBM at the first origin and at the others, the network, and the refit",
    (
        [
            [o for o, v in zip(ORIGINS, between[m], strict=True) if v < 0]
            for m in (BASE, "LightGBM")
        ],
        span(between[BASE], 1),
        between["LightGBM"][0],
        span(between["LightGBM"][1:], 1),
        span(between["amortized"], 1),
        span(between[REFIT], 1),
    ),
    (
        [[34, 48, 62, 76], [48, 62, 76]],
        (-3.8, -1.8),
        2.4,
        (-5.4, -1.0),
        (-4.5, 1.5),
        (-1.1, 1.7),
    ),
    (
        "the refit with the base prior scores lower in version $2$ at every origin, and LightGBM "
        "at three of the four",
        r"The refit with the base prior is $1.8\%$ to $3.8\%$ lower",
        r"LightGBM is $1.0\%$ to $5.4\%$ lower at origins $48$, $62$ and $76$, and $2.4\%$ higher "
        "at origin $34$",
        r"The network changes by $-4.5\%$ to $+1.5\%$ and the refit by $-1.1\%$ to $+1.7\%$",
    ),
)
check(
    "the shared series with 3 and with 28 days of context, version 2 minus version 1 (%): the "
    "refit with the base prior and the refit with 3 days, and the largest change of the refit "
    "with the base prior with 28 days",
    (
        span([between_versions(o, BASE, contexts=(3,))[0] for o in ORIGINS], 1),
        span([between_versions(o, REFIT, contexts=(3,))[0] for o in ORIGINS], 1),
        round(max(abs(between_versions(o, BASE, contexts=(28,))[0]) for o in ORIGINS), 1),
    ),
    ((-10.4, -4.4), (-1.7, 5.2), 0.8),
    (
        r"on the shared series with $3$ days it scores $4.4\%$ to $10.4\%$ lower in version $2$, "
        r"while the refit changes by $-1.7\%$ to $+5.2\%$",
        r"its change fades to within $0.8\%$ with $28$ days of context",
    ),
)
shared_short = {
    o: tuple(round(between_versions(o, m, contexts=(3,))[0], 1) for m in (BASE, REFIT))
    for o in ORIGINS
}
check(
    "the shared series with 3 days of context, version 2 minus version 1 (%): the origins where "
    "the refit with the base prior changes more than the refit, and the two changes at the "
    "other origins",
    (
        [o for o, (base, refit) in shared_short.items() if abs(base) > abs(refit)],
        {o: pair for o, pair in shared_short.items() if abs(pair[0]) <= abs(pair[1])},
    ),
    ([34, 48, 62], {76: (-5.1, 5.2)}),
    (
        "At origins $34$, $48$ and $62$ this is mostly as the refit with the base prior improved",
        r"At origin $76$ the two changes have the same size, $5.1\%$ lower for the refit with the "
        r"base prior and $5.2\%$ higher for the refit",
        "at three of the four forecast dates mostly as the refit with the base prior improved",
        "at origins $34$, $48$ and $62$ mostly as the refit with the base prior improved",
    ),
)
LOCAL = ("Naive", "HistoricAverage", "SeasonalNaive", "AutoETS", "AutoTheta")
ALONE = ("Chronos-2", "Chronos-2 + covariates")
check(
    "paired comparison: largest absolute difference between the versions (%) of a local model, "
    "and of Chronos-2 without cross-learning",
    tuple(
        max(abs(between_versions(o, m)[0]) for o in ORIGINS for m in methods) < 0.01
        for methods in (LOCAL, ALONE)
    ),
    (True, True),
    r"the score of every local model changes by less than $0.01\%$ between the two versions, as "
    "does that of Chronos-2 without cross-learning",
)
REFERENCES = (REFIT, BASE, "LightGBM", AHEAD, REPEATED)
subsets = {"Shared cold series": shared_ids, "New cold series": new_ids}
build(
    "tbl-versions-new",
    [
        row
        for title, ids in subsets.items()
        for row in (
            block(title),
            *[
                (
                    NAMES[m],
                    [
                        interval_cell(*r, bold=excludes(*r[1:]))
                        for r in (within_version(o, m, ids[o]) for o in ORIGINS)
                    ],
                )
                for m in (REFIT, "LightGBM")
            ],
        )
    ],
    align="l",
    corner="`amortized` against",
    small=True,
)
INFORMATION = {"planned": "planned availability", "realized": "recorded availability"}
SETS = {"All cold series": cold} | subsets
on_sets = {
    (title, information, m): [
        compared(
            series_scores(o, information=information).filter(
                pl.col("unique_id").is_in(sorted(ids[o]))
            ),
            "amortized",
            m,
            o,
        )
        for o in ORIGINS
    ]
    for title, ids in SETS.items()
    for information in INFORMATION
    for m in (REFIT, "LightGBM")
}
check(
    "the network against the refit and against LightGBM on all the cold series: the verdicts "
    "rebuilt here against those of the study, for both information sets",
    {
        (m, information): [verdict_of(r) for r in on_sets["All cold series", information, m]]
        for m in (REFIT, "LightGBM")
        for information in INFORMATION
    },
    {
        (REFIT, "planned"): ["better", "better", "not worse", "better"],
        (REFIT, "realized"): ["worse", "not worse", "not worse", "not worse"],
        ("LightGBM", "planned"): ["better", "undecided", "worse", "better"],
        ("LightGBM", "realized"): ["better", "worse", "worse", "better"],
    },
    "Under recorded availability the network is better than LightGBM at origins $34$ and $76$ "
    "and worse at origins $48$ and $62$",
)
check(
    "the network against the refit, shared and new cold series, both information sets: verdicts",
    {
        (title, information): [verdict_of(r) for r in on_sets[title, information, REFIT]]
        for title in subsets
        for information in INFORMATION
    },
    {
        ("Shared cold series", "planned"): ["better", "better", "not worse", "not worse"],
        ("Shared cold series", "realized"): ["worse", "worse", "worse", "not worse"],
        ("New cold series", "planned"): ["not worse", "better", "better", "better"],
        ("New cold series", "realized"): ["worse", "not worse", "not worse", "not worse"],
    },
    (
        'Under recorded availability the network is "worse" than the refit on the shared series '
        "at origins $34$, $48$ and $62$",
        "and on the new series at origin $34$ alone",
    ),
)
check(
    "the network against the refit on the shared cold series under recorded availability, at "
    "the origins where it is worse (%)",
    span(
        [
            100 * r.difference / r.reference
            for r in on_sets["Shared cold series", "realized", REFIT]
            if r is not None and verdict_of(r) == "worse"
        ],
        1,
    ),
    (1.5, 2.3),
    r"where its score is $1.5\%$ to $2.3\%$ higher",
)
check(
    "the network against LightGBM, shared and new cold series, both information sets: verdicts",
    {
        (title, information): [verdict_of(r) for r in on_sets[title, information, "LightGBM"]]
        for title in subsets
        for information in INFORMATION
    },
    {
        ("Shared cold series", "planned"): ["better", "undecided", "worse", "better"],
        ("Shared cold series", "realized"): ["better", "undecided", "worse", "better"],
        ("New cold series", "planned"): ["better", "not worse", "worse", "better"],
        ("New cold series", "realized"): ["not worse", "worse", "worse", "better"],
    },
    "Against LightGBM the difference has the same sign on the shared and on the new series at "
    "every origin",
)
against_lightgbm = [
    [round(within_version(o, "LightGBM", ids[o])[0], 1) for o in ORIGINS]
    for ids in subsets.values()
]
check(
    "the network against LightGBM on the shared and on the new cold series (%): the same sign "
    "at every origin, a smaller difference on the new series, and the two at origins 34 and 62",
    (
        all(a * b > 0 for a, b in zip(*against_lightgbm, strict=True)),
        all(abs(b) < abs(a) for a, b in zip(*against_lightgbm, strict=True)),
        [(a, b) for a, b in zip(*against_lightgbm, strict=True)][::2],
    ),
    (True, True, [(-21.1, -2.4), (10.3, 7.0)]),
    "Against LightGBM the difference has the same sign on the shared and on the new series at "
    "every origin, and it is smaller on the new ones. The network is "
    r"$21.1\%$ and $2.4\%$ lower at origin $34$, and $10.3\%$ and $7.0\%$ higher at origin $62$",
)
against_refit = [
    [round(within_version(o, REFIT, ids[o])[0], 1) for o in ORIGINS] for ids in subsets.values()
]
check(
    "the network against the refit on the shared and on the new cold series (%): the origins "
    "where the sign differs, and the two differences there",
    {o: (a, b) for o, a, b in zip(ORIGINS, *against_refit, strict=True) if a * b < 0},
    {34: (-4.4, 1.0), 62: (0.5, -1.0)},
    (
        "Against the refit the sign differs at two origins",
        r"At origin $34$ the score of the network is $4.4\%$ lower on the shared series and "
        r"$1.0\%$ higher on the new ones",
        r"and at origin $62$ it is $0.5\%$ higher and $1.0\%$ lower",
    ),
)
top_ids = {o: top_shared(o) for o in ORIGINS}
rest_ids = {o: shared_ids[o] - top_ids[o] for o in ORIGINS}
SALES_SPLIT = {
    "Highest sales quarter": top_ids,
    "Other three quarters": rest_ids,
}
by_sales = {
    (m, contexts): {
        label: [between_versions(o, m, ids[o], contexts) for o in ORIGINS]
        for label, ids in SALES_SPLIT.items()
    }
    for m in ("amortized", REFIT, BASE)
    for contexts in ((CONTEXTS[0],), CONTEXTS)
}
build(
    "tbl-versions-sales",
    [
        row
        for (m, contexts), rows in by_sales.items()
        for row in (
            block(
                f"{NAMES[m]}, "
                + (
                    f"${contexts[0]}$ days of context"
                    if len(contexts) == 1
                    else "mean over the four context lengths"
                )
            ),
            *[
                (label, [interval_cell(*r, bold=excludes(*r[1:])) for r in readings])
                for label, readings in rows.items()
            ],
        )
    ],
    align="l",
    small=True,
)
top_quarter = {
    m: [round(r[0], 1) for r in by_sales[m, CONTEXTS]["Highest sales quarter"]]
    for m in ("amortized", REFIT, BASE)
}
check(
    "highest sales quarter of the shared series, version 2 minus version 1 on the mean over the "
    "context lengths (%): the network, the refit and the refit with the base prior, per origin",
    top_quarter,
    {
        "amortized": [-5.2, 4.5, 4.9, 5.0],
        REFIT: [-0.4, 2.1, 1.7, 4.5],
        BASE: [-1.5, 0.5, -1.0, 0.9],
    },
    (
        r"the network scores the highest quarter $4.5\%$ to $5.0\%$ higher than in version $1$ at "
        r"origins $48$, $62$ and $76$, and the refit $1.7\%$ to $4.5\%$ higher",
        r"At origin $34$ both score it lower, by $5.2\%$ and $0.4\%$",
        r"and it changes by $-1.5\%$ to $+0.9\%$ on this quarter",
        "at origins $48$, $62$ and $76$ the network and the refit both score the series that "
        "sell most worse than in version $1$",
    ),
)
check(
    "highest sales quarter of the shared series: the refit changes in the direction of the "
    "network at every origin, and the loss of the network over that of the refit at origins 48 "
    "and 62",
    (
        all(a * b > 0 for a, b in zip(top_quarter["amortized"], top_quarter[REFIT], strict=True)),
        [
            round(a / b, 1)
            for a, b in list(zip(top_quarter["amortized"], top_quarter[REFIT], strict=True))[1:3]
        ],
    ),
    (True, [2.1, 2.9]),
    "The refit changes in the same direction as the network at every origin, and at origins "
    "$48$ and $62$ the network loses two to three times as much as the refit",
)
check(
    "mean daily sales in the context of the two groups of shared series, and of the new series",
    tuple(
        span(
            [
                sales_level(o)
                .filter(pl.col("unique_id").is_in(sorted(ids[o])))
                .select(pl.col("sales").mean())
                .item()
                for o in ORIGINS
            ],
            1,
        )
        for ids in (top_ids, rest_ids, new_ids)
    ),
    ((7.5, 15.3), (4.3, 5.2), (2.4, 2.7)),
    ("which sell $7.5$ to $15.3$ units a day", "$2.4$ to $2.7$ units a day in their context"),
)
CLAIMS = {
    f"`amortized` against `{REFIT}`": ("amortized", REFIT, "all"),
    f"`{REFIT}` against `{BASE}`, $3$ days of context": (REFIT, BASE, "3"),
    f"`{REFIT}` against `{BASE}`, $7$ days of context": (REFIT, BASE, "7"),
    "`amortized` against LightGBM": ("amortized", "LightGBM", "all"),
    f"`amortized` against {NAMES[AHEAD]}": ("amortized", AHEAD, "all"),
    f"`amortized` against {NAMES[REPEATED]}": ("amortized", REPEATED, "all"),
}
VERSIONS = {"Version $1$": V1, "Version $2$": RESULTS}


def left_out(origin: int, method: str, reference: str, k: str) -> bool:
    """Return whether the interval of version 1 leaves out the estimate of version 2.

    The other direction decides nothing: the estimate of version 1 has the noise of its smaller
    cold set, so the narrower interval of version 2 often leaves it out when nothing differs.
    """
    _, low_end, high_end, _ = estimate(origin, method, reference, k, "planned", "unique_id", V1)
    return excludes(
        low_end, high_end, estimate(origin, method, reference, k, "planned", "unique_id")[0]
    )


def claim_cells(method: str, reference: str, k: str, root: Path) -> list[str]:
    """Return the cells of a claim: the estimate of a version and its interval, in percent.

    The estimate of version 2 is bold when the interval of version 1 leaves it out.
    """
    cells = []
    for o in ORIGINS:
        center, low_end, high_end, _ = estimate(
            o, method, reference, k, "planned", "unique_id", root
        )
        differs = root == RESULTS and left_out(o, method, reference, k)
        cells.append(interval_cell(center, low_end, high_end, bold=differs))
    return cells


def local_verdicts(origin: int, root: Path, information: str = "planned") -> tuple[int, int]:
    """Return how often the network is better than a local model, and the comparisons."""
    rows = table(origin, "comparisons.parquet", root).filter(
        pl.col("method") == "amortized",
        pl.col("reference").is_in(LOCAL),
        pl.col("k") != "all",
        pl.col("information") == information,
        pl.col("cluster") == "unique_id",
    )
    return rows.filter(pl.col("verdict") == "better").height, rows.height


def contexts_that_pass(origin: int, root: Path) -> int:
    """Return the context lengths whose coverage is inside 85% to 95% in each third."""
    thirds = coverage(origin, "tercile", root=root)
    inside_band = thirds.group_by("k").agg(pl.col("coverage").is_between(0.85, 0.95).all())
    return int(inside_band["coverage"].sum())


build(
    "tbl-versions-claims",
    [
        row
        for title, (method, reference, k) in CLAIMS.items()
        for row in (
            block(title),
            *[
                (label, claim_cells(method, reference, k, root))
                for label, root in VERSIONS.items()
            ],
        )
    ]
    + [
        block("Comparisons in which `amortized` is better than a local model, of all"),
        *[
            (
                label,
                [
                    f"{number(better, 0)} of {number(total, 0)}"
                    for better, total in (local_verdicts(o, root) for o in ORIGINS)
                ],
            )
            for label, root in VERSIONS.items()
        ],
        block(
            "Context lengths whose interval of `amortized` passes, of " + number(len(CONTEXTS), 0)
        ),
        *[
            (label, [number(contexts_that_pass(o, root), 0) for o in ORIGINS])
            for label, root in VERSIONS.items()
        ],
    ],
    align="l",
)


def in_both_versions(information: str) -> pl.DataFrame:
    """Return the comparisons that both versions hold, with the series resampled.

    The estimate of version 2 and the interval of version 1 are in percent of the reference.
    """
    return pl.concat(
        [
            table(o, "comparisons.parquet")
            .join(
                table(o, "comparisons.parquet", V1),
                on=["information", "k", "method", "reference", "cluster"],
                suffix="_v1",
            )
            .filter(pl.col("information") == information, pl.col("cluster") == "unique_id")
            .with_columns(pl.lit(o).alias("origin"))
            for o in ORIGINS
        ]
    ).with_columns(
        (100 * pl.col("difference") / pl.col("reference_score")).alias("after"),
        (100 * pl.col("low_v1") / pl.col("reference_score_v1")).alias("low_end"),
        (100 * pl.col("high_v1") / pl.col("reference_score_v1")).alias("high_end"),
    )


LEFT_OUT = (pl.col("after") < pl.col("low_end")) | (pl.col("after") > pl.col("high_end"))
both_versions = in_both_versions("planned")
differing = both_versions.filter(LEFT_OUT)
both_recorded = in_both_versions("realized")
# The comparisons that the notebook counts: the mean over the context lengths, and 3 and 7 days.
of_claims = pl.col("k").is_in(["all", "3", "7"])
check(
    "comparisons of both versions under the plan with all, 3 and 7 days of context, and those "
    "where the interval of version 1 leaves out the estimate of version 2: all of them, over "
    "every context length, and those of the table per origin",
    (
        (both_versions.filter(of_claims).height, differing.filter(of_claims).height),
        (both_versions.height, differing.height),
        {o: sum(left_out(o, *claim) for claim in CLAIMS.values()) for o in ORIGINS},
    ),
    ((128, 52), (232, 80), {34: 4, 48: 3, 62: 3, 76: 3}),
    "the interval of version $1$ leaves out the estimate of version $2$ in $52$ of the $128$ "
    "comparisons",
)
turned = both_recorded.filter(
    pl.col("k") == "all",
    pl.col("method") == "amortized",
    pl.col("reference").is_in(METHODS),
    pl.col("verdict") == "worse",
    pl.col("verdict_v1") != "worse",
).sort("origin")
check(
    "recorded availability: the comparisons with all, 3 and 7 days of context where the "
    "interval of version 1 leaves out the estimate of version 2, and the verdicts of the "
    'network on the mean over the context lengths that turn to "worse" (reference, origin, '
    "verdict and estimate of version 1, estimate of version 2)",
    (
        (both_recorded.filter(of_claims).height, both_recorded.filter(of_claims, LEFT_OUT).height),
        [
            (
                row["reference"],
                row["origin"],
                row["verdict_v1"],
                round(100 * row["difference_v1"] / row["reference_score_v1"], 1),
                round(row["after"], 1),
            )
            for row in turned.iter_rows(named=True)
        ],
    ),
    ((128, 57), [(REFIT, 34, "not worse", 0.6, 2.1), ("LightGBM", 48, "not worse", -1.8, 2.8)]),
    (
        "Under recorded availability it does so in $57$ of $128$",
        "Under recorded availability two verdicts turn against the network",
        "with two verdicts against the network under recorded availability",
        "worse than the refit at the first forecast date and than LightGBM at the second",
        "worse than the refit at origin $34$ and than LightGBM at origin $48$",
        r'Against the refit at origin $34$ it goes from "not worse" ($+0.6\%$) to "worse" '
        r"($+2.1\%$)",
        r'Against LightGBM at origin $48$ it goes from "not worse" ($-1.8\%$) to "worse" '
        r"($+2.8\%$)",
        "Under recorded availability the network is now worse than the refit at origin $34$",
        "Under recorded availability it is now worse than the refit at the first forecast date",
        r"Under recorded availability its score is $2.1\%$ higher than that of the refit at "
        'origin $34$, and the verdict is "worse"',
    ),
)
check(
    "the three changes: the origins where the gain from the population prior with 3 days is "
    "smaller in version 2, the verdict against LightGBM at origin 62 in version 1 and in "
    "version 2 with both ways of resampling, and the verdicts that turn under recorded "
    "availability",
    (
        [
            o
            for o, after, before in zip(
                ORIGINS,
                percents(REFIT, BASE, "3"),
                percents(REFIT, BASE, "3", root=V1),
                strict=True,
            )
            if after > before
        ],
        estimate(62, "amortized", "LightGBM", "all", "planned", "unique_id", V1)[3],
        {
            estimate(62, "amortized", "LightGBM", "all", "planned", cluster, RESULTS)[3]
            for cluster in ("unique_id", "product_id")
        },
        turned.height,
    ),
    ([34, 48, 62, 76], "undecided", {"worse"}, 2),
    (
        "on the larger panel, with three changes. The measured gain",
        "with three changes that matter",
        "at origin $62$ LightGBM is now more accurate than the network with both ways of "
        "resampling",
    ),
)
check(
    "the estimates of the table of the claims, those that the interval of version 1 leaves out, "
    "and their origins per claim",
    (
        len(CLAIMS) * len(ORIGINS),
        sum(left_out(o, *claim) for claim in CLAIMS.values() for o in ORIGINS),
        [[o for o in ORIGINS if left_out(o, *claim)] for claim in CLAIMS.values()],
    ),
    (24, 13, [[48], [34, 48, 62, 76], [34, 48, 62, 76], [62, 76], [34], [34]]),
    "Of the $24$ estimates of @tbl-versions-claims, $13$ differ from version $1$",
)
claims_of = {
    root: {
        claim: [estimate(o, *claim, "planned", "unique_id", root) for o in ORIGINS]
        for claim in CLAIMS.values()
    }
    for root in (RESULTS, V1)
}
check(
    "the claims under planned availability, version 2 and version 1: the verdicts of the "
    "network against the refit, the context lengths that pass, the cells of the population "
    'prior with 3 and 7 days that are not "better", and the comparisons with a local model',
    (
        [{r[3] for r in claims_of[root]["amortized", REFIT, "all"]} for root in (RESULTS, V1)],
        [[contexts_that_pass(o, root) for o in ORIGINS] for root in (RESULTS, V1)],
        [
            [
                (o, k, r[3])
                for k in ("3", "7")
                for o, r in zip(ORIGINS, claims_of[root][REFIT, BASE, k], strict=True)
                if r[3] != "better"
            ]
            for root in (RESULTS, V1)
        ],
        [[local_verdicts(o, root) for o in ORIGINS] for root in (RESULTS, V1)],
    ),
    (
        [{"better", "not worse"}, {"better"}],
        [[1, 1, 2, 2], [1, 2, 2, 1]],
        [[], [(34, "7", "not worse")]],
        [[(16, 16)] * 4, [(14, 16), (16, 16), (16, 16), (16, 16)]],
    ),
    (
        "the network is not worse than the refit at any origin, and its interval passes at only "
        "one or two of the four context lengths",
        "The population prior helps with $3$ and $7$ days of context in every cell, where version "
        '$1$ had "not worse" with $7$ days at origin $34$',
        "and the network is better than a local model in all $16$ comparisons, against $14$ in "
        "version $1$",
    ),
)
check(
    "the second and the third claim under recorded availability, in both versions: the "
    "verdicts of the population prior with 3 and 7 days, and the comparisons with a local model",
    (
        {
            estimate(o, REFIT, BASE, k, "realized", "unique_id", root)[3]
            for o in ORIGINS
            for k in ("3", "7")
            for root in (RESULTS, V1)
        },
        {local_verdicts(o, root, "realized") for o in ORIGINS for root in (RESULTS, V1)},
    ),
    ({"better"}, {(16, 16)}),
    "The second and the third claim hold under recorded availability in both versions",
)
check(
    "the claims that differ: the network against LightGBM at origins 62 and 76 in version 1 "
    "and in version 2 (estimate and interval in percent, verdict), on the shared series at "
    "origin 62, and against Chronos-2 at origin 34 in version 1",
    (
        [
            (tuple(round(v, 1) for v in r[:3]), r[3])
            for root in (V1, RESULTS)
            for r in claims_of[root]["amortized", "LightGBM", "all"][2:]
        ],
        tuple(round(v, 1) for v in within_version(62, "LightGBM", shared_ids[62])),
        [claims_of[V1]["amortized", m, "all"][0][3] for m in (AHEAD, REPEATED)],
    ),
    (
        [
            ((2.8, -0.2, 5.7), "undecided"),
            ((-10.4, -14.1, -6.8), "better"),
            ((8.1, 6.6, 9.7), "worse"),
            ((-3.3, -4.9, -1.8), "better"),
        ],
        (10.3, 7.1, 13.3),
        ["worse", "undecided"],
    ),
    (
        r"Against LightGBM the comparison at origin $62$ was undecided in version $1$ ($+2.8\%$, "
        r"with the interval $[-0.2, +5.7]$), and the network is worse in version $2$ ($+8.1\%$, "
        "$[+6.6, +9.7]$)",
        r"on the shared series it is $+10.3\%$ $[+7.1, +13.3]$",
        r"At origin $76$ the lead of the network shrinks from $10.4\%$ to $3.3\%$",
        "Against Chronos-2 the exception of version $1$ at origin $34$ is gone",
    ),
)
# With no true difference and a cold set of version 1 that is a part of that of version 2, the two
# estimates differ by a Normal error with variance s^2 (1 / n_1 - 1 / n_2), and the half-width of
# a 95% interval with n series is 1.96 s / sqrt(n).
spread = abs(1 / COLD_V1 - 1 / COLD) ** 0.5
false_alarms = [2 * norm.sf(norm.ppf(0.975) / (size**0.5 * spread)) for size in (COLD, COLD_V1)]
check(
    "nothing differs: how often the interval of version 2 leaves out the estimate of version 1 "
    "(about one time in three), the interval of version 1 that of version 2 (below 5%), and "
    "how many of the comparisons with all, 3 and 7 days of context that would be",
    (
        round(1 / false_alarms[0]),
        bool(false_alarms[1] < 0.05),
        round(false_alarms[1] * both_versions.filter(of_claims).height),
    ),
    (3, True, 4),
    (
        "about one time in three when nothing differs",
        "where we expect about $4$ when nothing differs",
    ),
)


def series_coverage(origin: int, ids: set[str]) -> float:
    """Return the share of the sales of some cold series inside the network's interval (%)."""
    rows = table(origin, "scores_series.parquet").filter(
        pl.col("information") == "planned",
        run_filter(origin, "amortized"),
        pl.col("k").is_in(CONTEXTS),
        pl.col("unique_id").is_in(sorted(ids)),
    )
    return 100 * rows.select(pl.col("coverage").mean()).item()


def scale_prior(origin: int, root: Path = RESULTS) -> tuple[float, float, float]:
    """Return the prior of the logarithm of the scale of a new series.

    The first two numbers are the mean and the standard deviation of the population prior. The
    third is the mean of the base prior, which is read from the warm series too, so the refit
    with the base prior is not the same comparator in both versions.
    """
    primary = summary(origin, "config.json", root)["dynamics"][0]
    row = (
        table(origin, "prior.parquet", root)
        .filter(pl.col("dynamics") == primary, pl.col("coordinate") == "log_scale")
        .row(0, named=True)
    )
    return row["loc"], row["scale"], row["base_loc"]


def distance_ratios(origin: int, root: Path = RESULTS) -> list[float]:
    """Return the distance of the real contexts over that of a simulated set, per context length.

    A distance between two sets of contexts shrinks with their size, and the sets of version 2
    hold five times the contexts of version 1, so only this ratio compares the two versions.
    """
    primary = summary(origin, "config.json", root)["dynamics"][0]
    rows = table(origin, "summary_space.parquet", root).filter(pl.col("dynamics") == primary)
    return rows.select(pl.col("distance") / pl.col("simulated_median")).to_series().to_list()


def factor_of_prior(origin: int, availability: float, root: Path = RESULTS) -> float:
    """Return the availability factor at the median of the population prior, in percent."""
    primary = summary(origin, "config.json", root)["dynamics"][0]
    prior = table(origin, "prior.parquet", root).filter(pl.col("dynamics") == primary)
    link = [
        prior.filter(pl.col("coordinate") == c)["loc"].item()
        for c in ("logit_floor", "log_availability_curvature")
    ]
    return factor(*link, availability)


build(
    "tbl-versions-rest",
    [
        block("Sales inside the $90\\%$ interval of `amortized`"),
        (
            "Version $1$",
            [number(share(tails(o, "planned", "amortized", V1)), 1, PERCENT) for o in ORIGINS],
        ),
        (
            "Version $2$, shared cold series",
            [number(series_coverage(o, shared_ids[o]), 1, PERCENT) for o in ORIGINS],
        ),
        (
            "Version $2$, all cold series",
            [number(series_coverage(o, cold[o]), 1, PERCENT) for o in ORIGINS],
        ),
        *[
            row
            for m in ("LightGBM",)
            for row in (
                block(f"Series with a negative lift, {COUNTERFACTUAL[m]}"),
                *[
                    (
                        label,
                        [
                            number(100 * v, 1, PERCENT)
                            for v in per_origin(m, NEGATIVE.mean(), root)
                        ],
                    )
                    for label, root in VERSIONS.items()
                ],
            )
        ],
        *[
            row
            for availability, title in (
                (0.5, "Share of the demand sold at half availability, population prior"),
            )
            for row in (
                block(title),
                *[
                    (
                        label,
                        [
                            number(factor_of_prior(o, availability, root), 1, PERCENT)
                            for o in ORIGINS
                        ],
                    )
                    for label, root in VERSIONS.items()
                ],
            )
        ],
        block("Sales of a typical series of the population prior (units a day)"),
        *[
            (label, [number(float(np.exp(scale_prior(o, root)[0])), 1) for o in ORIGINS])
            for label, root in VERSIONS.items()
        ],
        block("Real contexts: distance in units of the median distance of a simulated set"),
        *[
            (
                label,
                [
                    f"{number(min(ratios), 1)} to {number(max(ratios), 1)}"
                    for ratios in (distance_ratios(o, root) for o in ORIGINS)
                ],
            )
            for label, root in VERSIONS.items()
        ],
    ],
)
check(
    "prior of the logarithm of the scale, version 2 and version 1: mean and standard deviation "
    "of the population prior, and the largest gap to the mean of the base prior",
    {
        label: (
            span([scale_prior(o, root)[0] for o in ORIGINS], 2),
            span([scale_prior(o, root)[1] for o in ORIGINS], 2),
            round(max(abs(scale_prior(o, root)[0] - scale_prior(o, root)[2]) for o in ORIGINS), 4),
        )
        for label, root in VERSIONS.items()
    },
    {
        "Version $1$": ((1.58, 1.76), (0.24, 0.41), 0.0),
        "Version $2$": ((0.98, 1.07), (0.38, 0.44), 0.0),
    },
    "The base prior takes the mean of its scale from the warm series too",
)
check(
    "median scale of the population prior (units per day), version 2 and version 1",
    tuple(
        span([float(np.exp(scale_prior(o, root)[0])) for o in ORIGINS], 1)
        for root in (RESULTS, V1)
    ),
    ((2.7, 2.9), (4.9, 5.8)),
    "a typical series of the prior sells $2.7$ to $2.9$ units a day, against $4.9$ to $5.8$ in "
    "version $1$",
)
check(
    "distance of the real contexts over the median distance of a simulated set, both versions",
    {
        label: span([r for o in ORIGINS for r in distance_ratios(o, root)], 1)
        for label, root in VERSIONS.items()
    },
    {"Version $1$": (2.1, 4.5), "Version $2$": (1.7, 3.8)},
    "$1.7$ to $3.8$ times the median distance between two sets of simulated contexts, against "
    "$2.1$ to $4.5$ in version $1$",
)
check(
    "the network has no negative lift in either version",
    [max(per_origin("amortized", NEGATIVE.mean(), root)) for root in VERSIONS.values()],
    [0.0, 0.0],
    "The network has no negative lift in either version",
)
check(
    "coverage of the network on the shared cold series: version 2 minus version 1 (points)",
    span(
        [
            series_coverage(o, shared_ids[o]) - share(tails(o, "planned", "amortized", V1))
            for o in ORIGINS
        ],
        1,
    ),
    (-1.7, 0.9),
    "differs from that of version $1$ by $-1.7$ to $+0.9$ points",
)
check(
    "share of the demand sold at half availability, population prior (%): version 2, version 1",
    tuple(span([factor_of_prior(o, 0.5, root) for o in ORIGINS], 1) for root in (RESULTS, V1)),
    ((73.7, 75.9), (70.7, 73.2)),
    r"at half availability a typical series sells $73.7\%$ to $75.9\%$ of its demand, against "
    r"$70.7\%$ to $73.2\%$",
)


# Version 2. The cost: the container, the stage times and the bill
def stage_minutes(origin: int, root: Path = RESULTS) -> dict[str, float]:
    """Return the minutes of every stage of an origin."""
    seconds = summary(origin, "config.json", root)["stage_seconds"]
    return {stage: value / 60 for stage, value in seconds.items()}


def run_times(origin: int, root: Path) -> dict[str, float]:
    """Return the times of one origin that do not depend on the size of a batch."""
    times = summary(origin, "timings.json", root)["1_series"]
    return {
        "Network, $1$ new series (s)": times["amortized"],
        "Refit, $1$ new series (s)": times["svi"],
        "Refit, $1$ new series: fixed time (s)": refit_parts(origin, 1, root)[0],
        "Refit, $1$ new series: time of one step (ms)": refit_parts(origin, 1, root)[1],
        "Refit, a batch of the cold set: fixed time (s)": refit_parts(
            origin, summary(origin, "panel.json", root)["cold"], root
        )[0],
        "Refit, a batch of the cold set: time of one step (ms)": refit_parts(
            origin, summary(origin, "panel.json", root)["cold"], root
        )[1],
        "Warm fit (s)": summary(origin, "warm.json", root)["seconds"],
        "Simulation and training of one network (s)": paid_once(origin, root),
        "Break-even, new series one at a time": break_even(origin, 1, root),
        "All stages of the origin (min)": sum(stage_minutes(origin, root).values()),
    }


TIME_DIGITS = (2, 1, 1, 3, 1, 3, 0, 0, 0, 0)
build(
    "tbl-versions-cost",
    [
        row
        for (title, digits) in zip(run_times(ORIGINS[0], V1), TIME_DIGITS, strict=True)
        for row in (
            block(title),
            *[
                (label, [number(run_times(o, root)[title], digits) for o in ORIGINS])
                for label, root in VERSIONS.items()
            ],
        )
    ],
)
# Version 3 changed the launcher: the container of version 2 is the one of the commit that ran it.
container = subprocess.run(  # noqa: S603
    ["git", "show", f"{summary(ORIGINS[0], 'config.json')['commit']}:scripts/names.py"],  # noqa: S607
    capture_output=True,
    text=True,
    check=True,
).stdout
check(
    "the container: GPU, CPU cores and GiB of memory (request and limit), JAX and LightGBM processes",
    (
        found(r'gpu: str = "(\w+)"', container),
        tuple(
            float(v)
            for v in found(r"cpus: tuple\[float, float\] = \(([0-9., ]+)\)", container).split(",")
        ),
        tuple(
            int(v.replace("_", "")) / 1_024
            for v in found(r"memory_mib: tuple\[int, int\] = \(([0-9_, ]+)\)", container).split(
                ","
            )
        ),
        int(found(r"jax_workers: int = (\d+)", container)),
        int(found(r"lightgbm_workers: int = (\d+)", container)),
        int(found(r"timeout_seconds: int = ([0-9_]+)", container).replace("_", "")) / 3_600,
    ),
    ("L4", (8.0, 24.0), (32.0, 48.0), 1, 6, 4.0),
    (
        "container with one L4 GPU, $8$ CPU cores and $32$ GiB of memory",
        "The container runs one JAX process on the GPU and $6$ LightGBM fits on its CPU cores",
        "the $4$ hours that we allow a launch",
    ),
)
hours = [sum(stage_minutes(o).values()) / 60 for o in ORIGINS]
check(
    "all stages of an origin (hours): the origins with one variant of the population prior, the "
    "development origin, the four origins, and version 1",
    (
        span([h for o, h in zip(ORIGINS, hours, strict=True) if o not in development], 1),
        [round(h, 1) for o, h in zip(ORIGINS, hours, strict=True) if o in development],
        span(hours, 1),
        span([sum(stage_minutes(o, V1).values()) / 60 for o in ORIGINS], 1),
    ),
    ((1.3, 1.7), [2.1], (1.3, 2.1), (1.0, 1.5)),
    (
        "The stages of an origin take $1.3$ to $1.7$ hours at origins $34$, $48$ and $76$, and "
        "$2.1$ hours at origin $62$",
        "On the laptop of version $1$ they took $1.0$ to $1.5$ hours",
        "The stages of an origin take $1.3$ to $2.1$ hours on one GPU in the cloud",
    ),
)
longest = {o: max(stage_minutes(o), key=stage_minutes(o).__getitem__) for o in ORIGINS}
check(
    "the longest stage of each origin, and its share of the time (%)",
    (
        longest,
        span(
            [
                100 * stage_minutes(o)[longest[o]] / (60 * h)
                for o, h in zip(ORIGINS, hours, strict=True)
            ],
            0,
        ),
    ),
    ({34: "train", 48: "refit", 62: "train", 76: "lightgbm"}, (19, 23)),
    "the longest one is the training at origins $34$ and $62$, the refit at origin $48$ and "
    r"LightGBM at origin $76$, with $19\%$ to $23\%$ of the time",
)
ten_times = {
    o: (
        10 * (sum(stage_minutes(o).values()) - stage_minutes(o)["train"])
        + stage_minutes(o)["train"]
    )
    / 60
    for o in ORIGINS
}
check(
    "ten times the series: hours of an origin if every stage but the training grew in "
    "proportion, at the origins with one variant of the population prior and at the "
    "development origin",
    (
        span([h for o, h in ten_times.items() if o not in development], 0),
        [round(h) for o, h in ten_times.items() if o in development],
    ),
    ((10, 15), [17]),
    "one container would need $10$ to $15$ hours per origin for the $50{,}000$ series, and $17$ "
    "hours with the two variants of origin $62$",
)
check(
    "the refit and the network for one series: the time of version 2 over that of version 1. "
    "The warm fit, and the simulation and training: the time of version 1 over that of version 2",
    tuple(
        span([run_times(o, top)[title] / run_times(o, bottom)[title] for o in ORIGINS], 1)
        for title, top, bottom in (
            ("Refit, $1$ new series (s)", RESULTS, V1),
            ("Network, $1$ new series (s)", RESULTS, V1),
            ("Warm fit (s)", V1, RESULTS),
            ("Simulation and training of one network (s)", V1, RESULTS),
        )
    ),
    ((10.7, 12.9), (4.4, 5.3), (1.5, 1.7), (1.7, 2.0)),
    (
        "The refit of one series takes $10.7$ to $12.9$ times longer on the GPU than on the "
        "laptop, and the network $4.4$ to $5.3$ times longer",
        "is $1.5$ to $1.7$ times faster on five times the series, and the simulation and the "
        "training of a network $1.7$ to $2.0$ times faster",
    ),
)
check(
    "the network, one new series (s), rounded",
    {round(timings[o]["1_series"]["amortized"]) for o in ORIGINS},
    {1},
    "the posterior of a new series comes in about a second",
)
check(
    "refit of one series and of a batch of the size of the cold set: the time of one step (ms) "
    "and the time that does not depend on the steps (s), in both versions",
    {
        label: {
            size: tuple(
                span([refit_parts(o, sizes[o], root)[part] for o in ORIGINS], digits)
                for part, digits in ((1, 3), (0, 1))
            )
            for size, sizes in (
                ("one series", dict.fromkeys(ORIGINS, 1)),
                ("a batch", {o: summary(o, "panel.json", root)["cold"] for o in ORIGINS}),
            )
        }
        for label, root in VERSIONS.items()
    },
    {
        "Version $1$": {
            "one series": ((0.018, 0.025), (1.2, 1.2)),
            "a batch": ((0.535, 0.569), (1.5, 1.6)),
        },
        "Version $2$": {
            "one series": ((0.282, 0.302), (11.2, 12.4)),
            "a batch": ((0.308, 0.321), (9.7, 10.9)),
        },
    },
    (
        "A step of the refit takes $0.282$ to $0.321$ milliseconds in the container",
        "On the laptop of version $1$ a step takes $0.018$ to $0.025$ milliseconds for one series",
        "spends $9.7$ to $12.4$ seconds on what does not depend on the number of steps",
    ),
)
check(
    "steps of a refit, in both versions",
    {summary(o, "config.json", root)["refit_steps"] for o in ORIGINS for root in (RESULTS, V1)},
    {60_000},
    (
        "A refit runs an optimization of $60{,}000$ steps",
        "the number of its $60{,}000$ steps",
    ),
)
check(
    "variants of the population prior that an origin runs",
    {o: len(config[o]["dynamics"]) for o in ORIGINS},
    {34: 1, 48: 1, 62: 2, 76: 1},
    "where several stages also run a second variant of the population prior that this paper "
    "does not report",
)
check(
    "break-even, new series one at a time: version 2 and version 1",
    tuple(span([break_even(o, 1, root) for o in ORIGINS], 0) for root in (RESULTS, V1)),
    ((10, 12), (224, 264)),
    (
        "One at a time, the network pays back its training after $10$ to $12$ new series, "
        "against $224$ to $264$ in version $1$",
        "one at a time the network pays back its training after $10$ to $12$ new series",
    ),
)


# Version 2. Guards: a score that one series sets, the example series, the order of the runs
def largest_share(
    origin: int, methods: Sequence[str], information: str
) -> tuple[float, str, int, str]:
    """Return the largest share of one series in the summed score of a method at a context length.

    The share is in percent, with the method, the context length and the series that hold it.
    The scores are those of one information set, after the mean over the seeds.
    """
    totals = (
        series_scores(origin, information=information)
        .filter(pl.col("method").is_in(methods))
        .with_columns((100 * pl.col("crps") / pl.col("crps").sum().over("method", "k")).alias("s"))
        .sort("s", "method", "k", "unique_id", descending=[True, False, False, False])
    )
    row = totals.row(0, named=True)
    return row["s"], row["method"], row["k"], row["unique_id"]


check(
    "largest share of one series in the summed score of a local model at one context length "
    "(%), over both information sets, with its origin, information set, method, context length "
    "and series",
    max(
        (round(share, 1), o, information, method, k, unique_id)
        for o in ORIGINS
        for information in INFORMATION
        for share, method, k, unique_id in (largest_share(o, LOCAL, information),)
    ),
    (28.2, 62, "realized", "AutoETS", 7, "678::802"),
    r"which holds up to $28.2\%$ of the summed score of `AutoETS` at one context length",
)
check(
    "largest share of one series in the summed score of the average of the context with 3 days, "
    "under the plan (%)",
    round(
        max(
            series_scores(o)
            .filter(pl.col("method") == "HistoricAverage", pl.col("k") == 3)
            .select(100 * pl.col("crps").max() / pl.col("crps").sum())
            .item()
            for o in ORIGINS
        ),
        1,
    ),
    0.8,
    r"the largest share of one series is $0.8\%$",
)


def stage_times(origin: int, root: Path = RESULTS) -> list[tuple[str, str]]:
    """Return the stage and the time of the end of every run of a stage of an origin, in order."""
    log = (root / f"origin_{origin}" / "runs.jsonl").read_text().splitlines()
    return [(run["stage"], run["utc"]) for run in map(json.loads, log)]


development_end = {o: dict(stage_times(o))["score"] for o in development}
others = [o for o in ORIGINS if o not in development]
check(
    "the other origins: a stage ended before the development origin was scored, and no score "
    "was computed before it",
    {
        o: (
            any(utc < end for _, utc in stage_times(o) for end in development_end.values()),
            all(
                utc > end
                for stage, utc in stage_times(o)
                if stage == "score"
                for end in development_end.values()
            ),
        )
        for o in others
    },
    dict.fromkeys(others, (True, True)),
    (
        "the stages of the other three origins started while origin $62$ was finishing",
        "No score of another origin was computed before",
    ),
)
# The gates read the tables of three stages, which end before any stage forecasts a cold series.
GATE_STAGES = ("warm", "train", "checks")
FORECAST_STAGES = ("amortized", "refit", "nixtla", "lightgbm", "chronos", "score")
check(
    "the development origin: the last end of a stage that the gates read, against the first "
    "end of a stage that forecasts or scores a cold series",
    [
        max(utc for stage, utc in stage_times(o) if stage in GATE_STAGES)
        < min(utc for stage, utc in stage_times(o) if stage in FORECAST_STAGES)
        for o in development
    ],
    [True],
    "The gates use no forecast and no score of a cold series",
)
billing = RESULTS / "billing.json"
if billing.exists():
    report = json.loads(billing.read_text())
    study = [launch for launch in report["launches"] if launch["panel"] == "top_5k"]
    rehearsals = [launch for launch in report["launches"] if launch["panel"] == "smoke"]
    rates = report["rates_usd_per_hour"]
    cores, memory = (
        float(found(pattern, container))
        for pattern in (
            r"cpus: tuple\[float, float\] = \(([0-9.]+),",
            r"memory_mib: tuple\[int, int\] = \(([0-9_]+),",
        )
    )
    check(
        "the bill of the runs of version 2 (USD), their hours and their launches",
        (
            round(sum(launch["usd"] for launch in study), 2),
            round(sum(launch["hours"] for launch in study), 1),
            len(study),
        ),
        (9.71, 6.8, 13),
        "The $13$ launches of the four origins ran for $6.8$ hours and cost $9.71$ USD",
    )
    check(
        "the launches that were canceled (their origin and the stage that was running), and "
        "whether every other launch took less than an hour",
        (
            [
                (
                    launch["origin"],
                    found(r"cancelled during (\w+) when the local client", launch["note"]),
                )
                for launch in study
                if "cancelled" in launch["note"]
            ],
            all(launch["hours"] < 1 for launch in study if "cancelled" not in launch["note"]),
        ),
        ([(62, "chronos")], True),
        (
            "One launch of origin $62$ was canceled when its local client stopped, during the "
            "`chronos` stage",
            "and every other launch took less than an hour",
        ),
    )
    check(
        "launches stopped by a segmentation fault: the rehearsals with three JAX processes, and "
        "all the other launches",
        (
            sum(
                "three JAX processes" in launch["note"] and "segmentation fault" in launch["note"]
                for launch in rehearsals
            ),
            sum(
                "segmentation fault" in launch["note"]
                for launch in report["launches"]
                if "three JAX processes" not in launch["note"]
            ),
        ),
        (1, 0),
        (
            "With three processes, one died in a rehearsal with a segmentation fault",
            "With one JAX process the crash did not return",
        ),
    )
    check(
        "the bill per origin (USD)",
        {
            o: round(sum(launch["usd"] for launch in study if launch["origin"] == o), 2)
            for o in ORIGINS
        },
        {34: 1.95, 48: 1.91, 62: 3.23, 76: 2.62},
        "$1.91$ to $2.62$ USD at origins $34$, $48$ and $76$, and $3.23$ USD at origin $62$",
    )
    check(
        "the bill of the rehearsals (USD), and of everything (USD): below the limit of 80 USD",
        (
            round(sum(launch["usd"] for launch in rehearsals), 2),
            round(sum(launch["usd"] for launch in report["launches"]), 2),
            sum(launch["usd"] for launch in report["launches"]) < 80,
            report["currency"],
        ),
        (3.15, 12.86, True, "USD"),
        (
            "With their rehearsals on a small panel, the runs of version $2$ cost $12.86$ USD, "
            "below the limit of $80$ USD",
            "and the runs of version $2$ cost $12.86$ USD with their rehearsals",
        ),
    )
    check(
        "the total of the report against the sum of its launches (USD)",
        round(report["total_usd"], 2),
        round(sum(launch["usd"] for launch in report["launches"]), 2),
        f"the runs of version $2$ cost ${report['total_usd']:.2f}$ USD",
        times=2,
    )
    check(
        "rate of the request of the container, and of its GPU (USD per hour)",
        (
            round(
                rates["gpu_l4"] + cores * rates["cpu_core"] + memory / 1_024 * rates["memory_gib"],
                2,
            ),
            rates["gpu_l4"],
        ),
        (1.37, 0.74),
        "The request of the container costs $1.37$ USD per hour ($0.74$ for the GPU)",
    )
else:
    SKIPPED.append(f"{billing} does not exist: the bill is not checked")
    print(f"skip  {SKIPPED[-1]}")

if "--tables" in sys.argv:
    for name, lines in TABLES.items():
        print(f"\n{name}\n" + "\n".join(lines))
else:
    for name, lines in TABLES.items():
        # The first tabular after the opening of the div: a row of another table fails here.
        # A table without its div is listed with every line, and the run goes on.
        tabular = re.search(rf"(?s)::: \{{#{name} .*?(\\setlength.*?\\end\{{tabular\}})", TEXT)
        printed_lines = tabular[1].splitlines() if tabular else []
        check(
            f"{name}: lines of the tabular (in the paper, built here) that differ",
            [pair for pair in zip_longest(printed_lines, lines) if pair[0] != pair[1]],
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
        # The shaded intervals are below their nominal level at every origin.
        shade = r"\cellcolor{C1!30}" if max(offsets[m]) < 0 else ""
        row = " & ".join([label, *scores, shade + ends(shares[m])]) + r" \\"
        check(f"one-pager: row of {label}", True, True, row, text=one_pager)
    half, empty = (number(factor(*medians["loc"], a), 1, PERCENT) for a in (0.5, 0.0))
    refit_time, network_time = (
        float(np.median([timings[o][batch_key(o)][m] for o in ORIGINS]))
        for m in ("svi", "amortized")
    )
    days = [date.fromisoformat(panel[o]["origin"]) for o in ORIGINS]
    largest_drop = -min(per_origin("LightGBM", pl.col("lift").min()))
    for claim in (
        f"the model to {count(WARM)} **warm** series",
        f"each with {count(COLD)} cold series",
        f"\\node[data] (warm) {{{count(WARM)} warm series}};",
        f"For {count(COLD)} new series the refit takes",
        " & ".join(f"{day:%B} {day.day}" for day in days),
        f"sells {half} of its demand at half availability and only {empty} on a day without",
        f"LightGBM does so for {ends(negative['LightGBM'])} of the series, by at most "
        f"{number(largest_drop, 1, PERCENT)}",
        f"Chronos-2 does so for {ends(negative[REPEATED])}",
        f"for a plan below $80\\%$ its median lift is {ends(per_origin(REPEATED, low))}, "
        f"against {ends(per_origin('amortized', low))} for the network",
        f"its intervals contain only {ends(shares['LightGBM'])}. "
        f"Those of the network contain {ends(shares['amortized'])}",
        f"the refit takes about {number(refit_time, 0)} seconds, and the network about "
        f"{number(network_time, 1)} seconds",
        f"The simulation and the training (about ${round(float(np.median(list(once.values()))) / 60)}$ "
        "minutes per date) pay off after "
        + " to ".join(count(v) for v in span(batch, -2))
        + f" new series in batches of {count(COLD)}",
        f"{days[2]:%B} {days[2].day} LightGBM is more accurate (the network's score is "
        f"{number(claims_of[RESULTS]['amortized', 'LightGBM', 'all'][2][0], 1, PERCENT)} higher)",
        f"and ${above_axis[0]}$ series of the network, ${above_axis[1]}$ of LightGBM and ${above_axis[2]}$ of "
        "Chronos-2 are above it",
    ):
        check(f"one-pager: {claim}", True, True, claim, text=one_pager)
    three_days = [cells.filter(pl.col("k") == 3) for cells in planned["amortized"]]
    check(
        "one-pager: the claims in words",
        (
            verdicts_of(REFIT, "planned", "product_id"),
            [
                o
                for o, a, b in zip(
                    ORIGINS,
                    verdicts_of("LightGBM", "planned", "unique_id"),
                    verdicts_of("LightGBM", "planned", "product_id"),
                    strict=True,
                )
                if a == b and a in ("better", "worse")
            ],
            [m for m in FIGURE if max(ranks[m]) <= 2],
            (best.count("LightGBM"), best.count(REPEATED)),
            all(share(cells) > nominal(cells) for cells in three_days),
            [label for label, m in labels.items() if max(offsets[m]) < 0],
        ),
        (
            ["not worse", "better", "not worse", "not worse"],
            [62],
            ["amortized"],
            (2, 0),
            True,
            ["LightGBM"],
        ),
        (
            "the network is as accurate as the refit when both read a planned availability",
            "the only decided verdict between the two that holds when we resample products",
            "the network is the only method whose score is among the two lowest at every date.",
            "LightGBM has the lowest score at two dates, but neither it nor Chronos-2 states",
            "They are too wide with $3$ days of sales",
            "Orange marks intervals too narrow at every date",
        ),
        text=one_pager,
    )
skipped = f", {len(SKIPPED)} skipped ({'; '.join(SKIPPED)})" if SKIPPED else ""
if FAILED:
    raise AssertionError(
        f"{len(FAILED)} of {CHECKS} checks failed{skipped}:\n" + "\n".join(FAILED)
    )
print(f"{CHECKS} checks passed{skipped}")
