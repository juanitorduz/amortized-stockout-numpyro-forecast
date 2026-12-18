"""Recompute every number and every table of the white paper from results/.

Run from the repository root:

    uv run python docs/white_paper/v1/check_numbers.py            # compare with the paper
    uv run python docs/white_paper/v1/check_numbers.py --tables   # print the lines of every table
    uv run python docs/white_paper/v1/check_numbers.py --pages    # blank gap of every page of the PDF

A number that stays in the prose has one `check` with the value as printed. A table is built here
as the lines of a LaTeX tabular, and the paper must hold each line as built: paste the output of
`--tables` into the source, never type a row. `--pages` needs `pdftoppm` (poppler).
"""

import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from scipy.special import expit
from scipy.stats import spearmanr

PAPER = Path("docs/white_paper/v1/amortized-stockout-numpyro-forecast-v1.qmd")
ORIGINS = (34, 48, 62, 76)
CONTEXTS = (3, 7, 14, 28)
REPEATED = "Chronos-2 + covariates + cross-learning, last inputs repeated"
AHEAD = "Chronos-2 + covariates + cross-learning, inputs ahead"
LOCAL = ("AutoETS", "AutoTheta", "HistoricAverage", "Naive", "SeasonalNaive")
REFIT = "svi (population prior)"
BASE = "svi (base prior)"
FIGURE = ("amortized", REFIT, BASE, "LightGBM", REPEATED, AHEAD)
CHECKS = 0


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


def check(claim: str, computed: object, printed: object) -> None:
    """Compare a computed value with the value as the paper prints it, and count the check."""
    global CHECKS
    CHECKS += 1
    if computed != printed:
        msg = f"{claim}: computed {computed}, printed {printed}"
        raise AssertionError(msg)
    print(f"ok  {claim}: {printed}")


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


def cell(origin: int, reference: str) -> str:
    """Return a cell of the first verdict table of the paper as it was printed."""
    percent, series = comparison(origin, "amortized", reference, "all", "planned", "unique_id")
    return f"{percent:+.1f}% ({series})"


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
    "refit, one series (s)", span([timings[o]["1_series"]["svi"] for o in ORIGINS], 1), (2.3, 3.2)
)
check(
    "the network against the refit (%)",
    percents("amortized", REFIT, "all"),
    [-0.9, -1.7, -0.9, -0.4],
)
check(
    "series, warm, cold",
    {(panel[o]["series"], panel[o]["warm"], panel[o]["cold"]) for o in ORIGINS},
    {(1_000, 800, 200)},
)
check("warm fit (steps)", {summary(o, "warm.json")["steps"] for o in ORIGINS}, {60_000})
check("warm fit (s)", span([summary(o, "warm.json")["seconds"] for o in ORIGINS], 0), (118, 184))
check(
    "contexts, days ahead",
    {(tuple(config[o]["contexts"]), config[o]["horizon"]) for o in ORIGINS},
    {(CONTEXTS, 14)},
)
check(
    "days below half availability (%)",
    span([100 * panel[o]["share_days_availability_below_half"] for o in ORIGINS], 0),
    (13, 19),
)
check("products of the panel", span([panel[o]["products"] for o in ORIGINS], 0), (29, 33))
check(
    "series in five products (%)",
    span([100 * panel[o]["share_of_series_in_top_five_products"] for o in ORIGINS], 0),
    (76, 81),
)
check("commit of the tables", {config[o]["commit"][:7] for o in ORIGINS}, {"35946d7"})
check(
    "median sales of a series per day, rounded",
    {round(panel[o]["scale_quantiles"]["median"]) for o in ORIGINS},
    {5},
)
check(
    "days with zero sales (%)",
    span([100 * panel[o]["share_zero_sales_days"] for o in ORIGINS], 1),
    (1.2, 1.4),
)
check(
    "constant of the noise scale",
    float(found(r"BASAL_NOISE = ([0-9.]+)", Path("src/model.py").read_text())),
    0.02,
)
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
    check(
        "the dataset", dataset.collect().row(0), (50_000, 898, 865, 90, "2024-03-28", "2024-06-25")
    )
except OSError as error:  # the dataset is not in the local cache
    print(f"--  the dataset: not checked ({type(error).__name__})")
check(
    "methods of the notebook",
    {
        table(o, "scores_series.parquet")
        .filter(pl.col("k").is_in(CONTEXTS), pl.col("dynamics") != "fitted")
        .select("method", "dynamics")
        .n_unique()
        for o in ORIGINS
    },
    {13},
)

# Model Specification and Amortization
floors = []
ratios = []
level_coverage = []
distances = []
simulated = []
for o in ORIGINS:
    reported = pl.col("dynamics") == config[o]["dynamics"][0]
    prior = table(o, "prior.parquet").filter(reported)
    floors.append(100 * expit(prior.filter(pl.col("coordinate") == "logit_floor")["loc"].item()))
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
)
check(
    "factor at origin 76, base prior: no stock and half availability (%)",
    [round(factor(*medians["base_loc"], a), 1) for a in (0.0, 0.5)],
    [8.7, 81.3],
)
check(
    "unknowns of a new series",
    {
        len(table(o, "prior.parquet").filter(pl.col("dynamics") == config[o]["dynamics"][0]))
        for o in ORIGINS
    },
    {20},
)
check("fitted over true step scale", span(ratios, 2), (0.18, 0.31))
check(
    "simulated series",
    {
        (config[o]["simulations_per_k"], config[o]["k_max"], training[o]["simulations"])
        for o in ORIGINS
    },
    {(4_096, 28, 114_688)},
)
check(
    "training of one network (min)",
    span([training[o]["training_seconds_alone"] / 60 for o in ORIGINS], 0),
    (9, 9),
)
check("coverage of the true demand level (%)", span(level_coverage, 1), (88.6, 91.2))
check("distance of the real contexts", span(distances, 3), (0.118, 0.251))
check("largest distance of a simulated set", round(max(simulated), 3), 0.073)

# Results: the table
printed = {
    REFIT: ["-0.9% (better)", "-1.7% (better)", "-0.9% (better)", "-0.4% (not worse)"],
    "LightGBM": ["-17.5% (better)", "-0.5% (undecided)", "+2.3% (undecided)", "-9.9% (better)"],
    AHEAD: ["+3.6% (worse)", "-9.9% (better)", "-9.0% (better)", "-6.4% (better)"],
    REPEATED: ["+2.4% (undecided)", "-14.5% (better)", "-5.9% (better)", "-6.4% (better)"],
}
for reference, cells in printed.items():
    check(f"table, amortized against {reference}", [cell(o, reference) for o in ORIGINS], cells)

# Introduction: the findings in words
check(
    "population prior, three days, rounded (%)",
    span(percents(REFIT, BASE, "3"), 0),
    (-20, -17),
)
check(
    "origins where amortized is better than LightGBM",
    verdicts_of("LightGBM", "planned", "unique_id").count("better"),
    2,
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
)

# Results: the figure
highest_34 = (
    score_by_context(34).sort("crps", descending=True).group_by("k", maintain_order=True).first()
)
check(
    "origin 34: the highest of the six lines at every context length",
    set(highest_34["method"]),
    {"LightGBM"},
)
lowest_62 = score_by_context(62).sort("crps").group_by("k", maintain_order=True).first()
check(
    "origin 62: context lengths where LightGBM is the lowest of the six lines",
    sorted(lowest_62.filter(pl.col("method") == "LightGBM")["k"].to_list()),
    [3, 7],
)

# Results: the text
check(
    "the network against the refit, products resampled",
    verdicts_of(REFIT, "planned", "product_id"),
    ["not worse"] * 4,
)
check(
    "the network against the refit, realized (%)",
    span(percents("amortized", REFIT, "all", "realized"), 1),
    (-0.2, 0.6),
)
check(
    "the network against the refit, realized, series resampled",
    verdicts_of(REFIT, "realized", "unique_id"),
    ["not worse"] * 4,
)
check(
    "the network against the refit, realized, products resampled: undecided origins",
    verdicts_of(REFIT, "realized", "product_id").count("undecided"),
    3,
)
check(
    "amortized against LightGBM, products resampled: better origins",
    verdicts_of("LightGBM", "planned", "product_id").count("better"),
    0,
)
methods = set(table(76, "scores_series.parquet")["method"].unique())
check(
    "local models, and versions of Chronos-2",
    (len(methods & set(LOCAL)), sum(m.startswith("Chronos-2") for m in methods)),
    (5, 4),
)
check(
    "population prior, mean (%)",
    span(percents(REFIT, BASE, "all"), 1),
    (-10.1, -3.5),
)
check(
    "population prior, three days (%)",
    span(percents(REFIT, BASE, "3"), 1),
    (-20.0, -16.8),
)
check(
    "population prior, origin 34, 14 and 28 days (%)",
    [round(comparison(34, REFIT, BASE, k, "planned", "unique_id")[0], 1) for k in ("14", "28")],
    [3.7, 1.9],
)
check("days after the step at origin 34", panel[34]["post_launch_days_before_origin"], 4)
no_history = {}
for o in ORIGINS:
    scores = table(o, "scores_series.parquet").filter(
        pl.col("information") == "planned",
        pl.col("k") == 0,
        pl.col("dynamics").is_in([config[o]["dynamics"][0], "none"]),
    )
    mean = dict(scores.group_by("method").agg(pl.col("crps").mean()).iter_rows())
    no_history[o] = mean["prior"] > mean["population"]
check(
    "no history: the population prior is behind the warm sales",
    no_history,
    dict.fromkeys(ORIGINS, True),
)
check("lowest endpoint at origin 62", endpoint(62)["method"][0], "LightGBM")
check(
    "amortized against LightGBM, three days (%)",
    percents("amortized", "LightGBM", "3"),
    [-17.8, 6.8, 4.9, -12.1],
)
check(
    "amortized against LightGBM, three days, series resampled",
    [comparison(o, "amortized", "LightGBM", "3", "planned", "unique_id")[1] for o in ORIGINS],
    ["better", "worse", "worse", "better"],
)
check(
    "amortized against LightGBM, three days, products resampled",
    {comparison(o, "amortized", "LightGBM", "3", "planned", "product_id")[1] for o in ORIGINS},
    {"undecided"},
)
not_better = {}
verdicts = []
for o in ORIGINS:
    comparisons = table(o, "comparisons.parquet")
    verdicts += comparisons["verdict"].to_list()
    local = comparisons.filter(
        pl.col("method") == "amortized",
        pl.col("reference").is_in(LOCAL),
        pl.col("information") == "planned",
        pl.col("cluster") == "unique_id",
    )
    not_better[o] = local.filter(pl.col("verdict") != "better").height
check(
    "local models, series resampled: comparisons that are not better",
    not_better,
    {34: 2, 48: 0, 62: 0, 76: 0},
)
check("verdicts, and worse verdicts", (len(verdicts), verdicts.count("worse")), (928, 20))
check(
    "worse verdicts where amortized is the method",
    sum(
        table(o, "comparisons.parquet")
        .filter(pl.col("verdict") == "worse", pl.col("method") == "amortized")
        .height
        for o in ORIGINS
    ),
    18,
)
cold = {
    o: set(
        table(o, "scores_series.parquet")
        .filter(pl.col("method") == "amortized")["unique_id"]
        .unique()
    )
    for o in ORIGINS
}
check("cold series per origin", {len(ids) for ids in cold.values()}, {200})
shared = [len(cold[a] & cold[b]) for i, a in enumerate(ORIGINS) for b in ORIGINS[i + 1 :]]
check("cold series shared by two origins", (min(shared), max(shared)), (36, 63))
data_source = Path("src/data.py").read_text()
check("days of the plan", int(found(r"PLAN_WINDOW = (\d+)", data_source)), 7)
check(
    "quantile levels of the score",
    "QUANTILES = tuple(round(0.05 * i, 2) for i in range(1, 20))" in data_source,
    True,
)
check(
    "margin of the verdict",
    float(
        found(
            r"def verdict\(comparison: Comparison, margin: float = ([0-9.]+)\)",
            Path("src/evaluation.py").read_text(),
        )
    ),
    0.02,
)
check(
    "worse verdicts per origin",
    [table(o, "comparisons.parquet").filter(pl.col("verdict") == "worse").height for o in ORIGINS],
    [11, 5, 4, 0],
)
inside = 0
wide = []
narrow = []
for o in ORIGINS:
    by_third = coverage(o, "tercile")
    inside += (
        by_third.group_by("k")
        .agg(pl.col("coverage").is_between(0.85, 0.95).all())
        .select(pl.col("coverage").sum())
        .item()
    )
    if o in (48, 62):
        wide += (100 * by_third.filter(pl.col("k") == 3)["coverage"]).to_list()
    narrow += (
        100
        * coverage(o, "stratum").filter(pl.col("k") == 28, pl.col("stratum") == "below half")[
            "coverage"
        ]
    ).to_list()
check(
    "combinations with coverage inside 85% to 95%", (inside, len(ORIGINS) * len(CONTEXTS)), (5, 16)
)
check("coverage with three days, origins 48 and 62 (%)", span(wide, 0), (96, 99))
check("coverage below half availability, 28 days (%)", span(narrow, 0), (25, 57))
check(
    "network, 200 series (s)",
    span([timings[o]["200_series"]["amortized"] for o in ORIGINS], 2),
    (0.51, 0.56),
)
check(
    "refit, 200 series (s)",
    span([timings[o]["200_series"]["svi"] for o in ORIGINS], 1),
    (34.9, 36.5),
)
check(
    "refit over network, 200 series: more than 60 times at every origin",
    min(timings[o]["200_series"]["svi"] / timings[o]["200_series"]["amortized"] for o in ORIGINS)
    > 60,
    True,
)
once = {
    o: training[o]["simulation_seconds"] + training[o]["training_seconds_alone"] for o in ORIGINS
}
check("simulation and training (s)", span(list(once.values()), 0), (546, 585))
single = [
    once[o] / (timings[o]["1_series"]["svi"] - timings[o]["1_series"]["amortized"])
    for o in ORIGINS
]
batch = [
    200 * once[o] / (timings[o]["200_series"]["svi"] - timings[o]["200_series"]["amortized"])
    for o in ORIGINS
]
check("break-even, one at a time", span(single, 0), (190, 272))
check(
    "break-even, batches of 200 (rounded to 100)",
    span([round(b, -2) for b in batch], 0),
    (3_100, 3_400),
)
check("networks per score", {config[o]["network_seeds"] for o in ORIGINS}, {5})


# The offset of the intervals, the stockout days and the counterfactuals
CHRONOS_SHOWN = REPEATED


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
    "coverage over all days, planned (%)",
    span([pooled(o, "planned", "amortized")[0] for o in ORIGINS], 1),
    (88.8, 94.2),
)
check(
    "nominal coverage, planned (%)",
    span([pooled(o, "planned", "amortized")[1] for o in ORIGINS], 1),
    (91.0, 91.5),
)
check(
    "coverage of Chronos-2, last inputs repeated (%)",
    span([pooled(o, "planned", REPEATED)[0] for o in ORIGINS], 1),
    (89.8, 93.1),
)
check(
    "coverage of LightGBM (%)",
    span([pooled(o, "planned", "LightGBM")[0] for o in ORIGINS], 1),
    (66.9, 81.7),
)
check(
    "largest offset from the nominal coverage (points)",
    round(max(abs(c - n) for c, n in (pooled(o, "planned", "amortized") for o in ORIGINS)), 1),
    3.2,
)
check(
    "coverage over all days, realized (%)",
    span([pooled(o, "realized", "amortized")[0] for o in ORIGINS], 1),
    (93.4, 97.9),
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
check("forecast days below half availability (%)", span(below_share, 0), (6, 9))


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
)
check(
    "network, median lift (%)",
    span(per_origin("amortized", pl.col("lift").median()), 1),
    (3.0, 7.8),
)
check(
    "network, median lift below a plan of 80% (%)",
    span(per_origin("amortized", low), 1),
    (14.4, 21.9),
)
check(
    "network, share of negative lifts",
    max(per_origin("amortized", (pl.col("lift") < 0).mean())),
    0.0,
)
check(
    "network, largest lift (%)",
    span(per_origin("amortized", pl.col("lift").max()), 1),
    (51.6, 68.2),
)
check(
    "LightGBM, share of negative lifts (%)",
    span([100 * v for v in per_origin("LightGBM", (pl.col("lift") < 0).mean())], 1),
    (83.5, 94.0),
)
check(
    "LightGBM, median lift (%)",
    span(per_origin("LightGBM", pl.col("lift").median()), 1),
    (-7.2, -2.1),
)
check(
    "LightGBM, median lift below a plan of 80% (%)",
    span(per_origin("LightGBM", low), 1),
    (-12.9, -5.5),
)
check(
    "Chronos-2, median lift (%)",
    span(per_origin(REPEATED, pl.col("lift").median()), 1),
    (0.4, 1.3),
)
check(
    "Chronos-2, share of negative lifts (%)",
    span([100 * v for v in per_origin(REPEATED, (pl.col("lift") < 0).mean())], 1),
    (14.5, 31.5),
)
check(
    "Chronos-2, largest absolute lift with a plan of 1 (%)",
    round(max(per_origin(REPEATED, pl.col("lift").filter(pl.col("plan") == 1).abs().max())), 1),
    5.1,
)
check(
    "network and LightGBM, lift with a plan of 1",
    max(
        max(per_origin(m, pl.col("lift").filter(pl.col("plan") == 1).abs().max()))
        for m in ("amortized", "LightGBM")
    ),
    0.0,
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
)
check(
    "the series of the figure, lifts (%)",
    [
        round(
            lift[76]
            .filter(pl.col("unique_id") == shown["unique_id"], pl.col("method") == m)["lift"]
            .item(),
            1,
        )
        for m in ("amortized", "LightGBM", REPEATED)
    ],
    [12.8, -17.4, 3.1],
)
# Second review: signed lifts of Chronos-2, its lift under a low plan, the offsets under realized availability
one = pl.col("lift").filter(pl.col("plan") == 1)
check(
    "Chronos-2, lift with a plan of 1 (%)",
    (
        round(min(per_origin(REPEATED, one.min())), 1),
        round(max(per_origin(REPEATED, one.max())), 1),
    ),
    (-5.1, 1.5),
)
check(
    "Chronos-2, median lift below a plan of 80% (%)",
    [round(v, 1) for v in per_origin(REPEATED, low)],
    [2.7, 0.3, 2.2, 7.4],
)
check(
    "offset from the nominal coverage, realized (points)",
    [
        round(pooled(o, "realized", "amortized")[0] - pooled(o, "realized", "amortized")[1], 1)
        for o in ORIGINS
    ],
    [2.2, 6.8, 5.9, 5.0],
)
check(
    "coverage of the refit over all days (%)",
    span([pooled(o, "planned", REFIT)[0] for o in ORIGINS], 1),
    (85.6, 92.6),
)
check(
    "network, median lift below a plan of 80%, origins 48 and 76 (%)",
    [round(v, 1) for v in per_origin("amortized", low)][1::2],
    [14.4, 21.9],
)
effects = pl.concat([table(o, "simulated_calibration.parquet") for o in ORIGINS]).filter(
    pl.col("method") == "amortized",
    pl.col("variable").is_in(["effect_discount_magnitude", "effect_activity_flag"]),
)
check(
    "largest contraction of the discount and promotion effects",
    round(effects.select(pl.col("contraction").max()).item(), 2),
    0.12,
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
for i, o in enumerate(ORIGINS):
    stored = dict(score_by_context(o).group_by("method").agg(pl.col("crps").mean()).iter_rows())
    check(
        f"origin {o}: the mean scores of the table are those of the checks above",
        all(abs(stored[m] - mean_score[m][i]) < 1e-12 for m in METHODS),
        True,
    )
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
check(
    "coverage and nominal level as in the checks above",
    [(round(share(c), 9), round(nominal(c), 9)) for c in planned["amortized"]],
    [tuple(round(v, 9) for v in pooled(o, "planned", "amortized")) for o in ORIGINS],
)
network = planned["amortized"]
passes = {
    k: [
        coverage(o, "tercile").filter(pl.col("k") == k)["coverage"].is_between(0.85, 0.95).all()
        for o in ORIGINS
    ]
    for k in CONTEXTS
}
check("context lengths that pass, as in the check above", sum(sum(v) for v in passes.values()), 5)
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
check("sales above the interval (%)", span([above(cells) for cells in network], 1), (1.0, 8.7))
check(
    "nominal level of the six methods (%)",
    span([nominal(cells) for m in METHODS for cells in planned[m]], 1),
    (90.0, 92.1),
)
stockout_misses = [
    cells.filter(pl.col("k") == 28, pl.col("stratum") == "below half") for cells in network
]
check(
    "stockout days, 28 days of context: smallest share of the misses that are sales below the interval (%)",
    round(
        min(
            100
            * c.select(pl.col("below").sum()).item()
            / (c.select(pl.col("below").sum()).item() + c.select(pl.col("above").sum()).item())
            for c in stockout_misses
        )
    ),
    78,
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
)
check(
    "coverage with three days, at most (%)",
    round(max(share(cells.filter(pl.col("k") == 3)) for cells in network), 1),
    97.5,
)
check(
    "largest absolute offset of Chronos-2 (points)",
    round(max(abs(v) for m in (AHEAD, REPEATED) for v in offsets[m]), 1),
    2.1,
)
check("offset of LightGBM (points)", span(offsets["LightGBM"], 1), (-23.1, -8.3))

# The lift
COUNTERFACTUAL = {"amortized": "`amortized`", "LightGBM": "LightGBM", REPEATED: "Chronos-2"}
negative = {
    m: [100 * v for v in per_origin(m, (pl.col("lift") < 0).mean())] for m in COUNTERFACTUAL
}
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
)
check(
    "LightGBM at origin 62, where its score is the lowest: series with a negative lift (%)",
    round(negative["LightGBM"][ORIGINS.index(62)], 1),
    94.0,
)
check(
    "Chronos-2: smallest share of positive lifts (%)",
    round(min(100 * v for v in per_origin(REPEATED, (pl.col("lift") > 0).mean())), 1),
    68.5,
)
check(
    "median absolute lift of Chronos-2 over that of the network, at most",
    round(
        max(
            c / n
            for c, n in zip(
                per_origin(REPEATED, pl.col("lift").abs().median()),
                per_origin("amortized", pl.col("lift").abs().median()),
                strict=True,
            )
        ),
        2,
    ),
    0.39,
)
rank = {
    m: [
        round(
            spearmanr(
                lift[o].filter(pl.col("method") == m)["plan"],
                lift[o].filter(pl.col("method") == m)["lift"],
            ).statistic,
            2,
        )
        for o in ORIGINS
    ]
    for m in ("amortized", "LightGBM")
}
check(
    "rank correlation of the plan and the lift: negative for the network, positive for LightGBM",
    (max(rank["amortized"]) < -0.7, min(rank["LightGBM"]) > 0.5),
    (True, True),
)
never_falls = [
    table(o, "counterfactual.parquet")
    .filter(pl.col("method") == "amortized", pl.col("scenario") != "recorded availability")
    .pivot(on="scenario", index=["unique_id", "ds"], values="mean")
    .filter(pl.col("full availability") < pl.col("plan"))
    .height
    for o in ORIGINS
]
check("days on which the network forecasts less at full availability", never_falls, [0, 0, 0, 0])

# The lift of LightGBM, split by the days whose availability goes to one
SPLIT = {
    "full availability, own day": "Own day",
    "full availability, other days": "Other $13$ days",
    "full availability": "All $14$ days",
}


def split_lifts(origin: int, scenario: str) -> pl.DataFrame:
    """Return the lift of LightGBM of every cold series under one scenario, in percent."""
    totals = (
        table(origin, "counterfactual.parquet")
        .filter(pl.col("method") == "LightGBM")
        .group_by("unique_id", "scenario")
        .agg(pl.col("mean").sum(), pl.col("availability").first())
    )
    plan = totals.filter(pl.col("scenario") == "plan").select(
        "unique_id", pl.col("availability").alias("plan"), pl.col("mean").alias("planned")
    )
    return (
        totals.filter(pl.col("scenario") == scenario)
        .join(plan, on="unique_id")
        .with_columns((100 * (pl.col("mean") / pl.col("planned") - 1)).alias("lift"))
    )


def split_statistic(scenario: str, statistic: pl.Expr) -> list[float]:
    """Return a statistic of the lifts of LightGBM under one scenario, per origin."""
    return [split_lifts(o, scenario).select(statistic).item() for o in ORIGINS]


low_lifts = pl.col("lift").filter(pl.col("plan") < 0.8)
high_lifts = pl.col("lift").filter(pl.col("plan") > 0.9, pl.col("plan") < 1)
share_negative = 100 * (pl.col("lift") < 0).mean()
split_negative = {s: split_statistic(s, share_negative) for s in SPLIT}
split_low = {s: split_statistic(s, low_lifts.median()) for s in SPLIT}
build(
    "tbl-lift-split",
    [
        block("Series with a negative lift"),
        *[(label, [number(v, 1, r"\%") for v in split_negative[s]]) for s, label in SPLIT.items()],
        block("Median lift of the series with a plan below $80\\%$"),
        *[
            (label, [number(v, 1, r"\%", sign=True) for v in split_low[s]])
            for s, label in SPLIT.items()
        ],
    ],
)
check(
    "split of the lift: the rows of all days are those of the lift table",
    (
        split_negative["full availability"] == negative["LightGBM"],
        split_low["full availability"] == per_origin("LightGBM", low),
    ),
    (True, True),
)
own, other = "full availability, own day", "full availability, other days"
check(
    "own day, plan below 80%: every lift is positive, and the median (%)",
    (min(split_statistic(own, low_lifts.min())) > 0, span(split_low[own], 1)),
    (True, (6.7, 10.6)),
)
check("own day: series with a negative lift (%)", span(split_negative[own], 1), (16.5, 44.5))
check(
    "own day, plan above 90% and below 1: negative lifts (%) and the median (%)",
    (
        span(split_statistic(own, 100 * (high_lifts < 0).mean()), 1),
        span(split_statistic(own, high_lifts.median()), 1),
    ),
    ((60.4, 86.4), (-0.7, -0.1)),
)
from_high_plans = (
    100 * ((pl.col("lift") < 0) & (pl.col("plan") > 0.9)).sum() / (pl.col("lift") < 0).sum()
)
check(
    "own day: smallest share of the negative lifts that come from a plan above 90% (%)",
    round(min(split_statistic(own, from_high_plans))),
    75,
)
check("other days: series with a negative lift (%)", span(split_negative[other], 1), (90.5, 95.5))
check(
    "other days, plan below 80%: every lift is negative, and the median (%)",
    (max(split_statistic(other, low_lifts.max())) < 0, span(split_low[other], 1)),
    (True, (-24.1, -18.6)),
)

# The cost
faster = all(
    timings[o][n]["amortized"] < timings[o][n]["svi"]
    for o in ORIGINS
    for n in ("1_series", "200_series")
)
check("the network is the faster method", faster, True)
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
    "series of the demand figure: the highest standard deviation of the availability",
    demand_ids,
    ["63::117", "195::300", "662::309", "231::300", "179::300", "371::300"],
)
check(
    "cold series with a day without stock (%), and whether the six of the figure have one",
    (
        round(100 * spread.select(pl.col("empty").mean()).item(), 1),
        spread["empty"].head(6).all(),
    ),
    (18.5, True),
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
        [str(day) for day in empty["ds"]],
        empty["y"].sum(),
        span(empty["recorded availability"].to_list(), 1),
        span(empty["full availability"].to_list(), 1),
    ),
    (["2024-06-18", "2024-06-19", "2024-06-20", "2024-06-21"], 0.0, (0.1, 0.1), (2.1, 2.4)),
)
check(
    "days with a full shelf: largest gap between the two forecasts",
    demand.filter(pl.col("availability") == 1)
    .select((pl.col("full availability") - pl.col("recorded availability")).abs().max())
    .item(),
    0.0,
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
check("demand forecast over the sales forecast, six series (%)", span(over, 0), (26, 46))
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
    {"counterfactual": {"26b0682"}, "counterfactual_chronos": {"26b0682"}},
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
)
check(
    "days without stock: mean forecast under the recorded availability (units per day)",
    by_method(without, pl.col("recorded").mean(), 1),
    [0.2, 0.4, 4.6],
)
check(
    "days without stock: mean forecast at an availability of 1 (units per day)",
    by_method(without, pl.col("full").mean(), 1),
    [4.7, 4.9, 4.6],
)
check(
    "days with a full shelf of the six series: days with a lower forecast at an availability of 1",
    by_method(shelf, (pl.col("full") < pl.col("recorded")).sum(), 0)[:2],
    [0, 25],
)
check(
    "days with a full shelf of the six series: days where the two forecasts of the network differ",
    shelf.filter(pl.col("method") == "amortized", pl.col("full") != pl.col("recorded")).height,
    0,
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
    [(0.0, 0.0), (34.5, 61.5), (22.5, 43.5)],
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
check("three days: rank of the network among the six methods", ranks["amortized"], [2, 2, 2, 1])
check(
    "three days: methods among the two lowest scores at every origin",
    [m for m in FIGURE if max(ranks[m]) <= 2],
    ["amortized"],
)
check(
    "three days: largest gap to the lowest score of an origin (%)",
    [
        round(100 * max(short[o][m] / min(short[o].values()) - 1 for o in ORIGINS), 1)
        for m in ("amortized", REFIT, "LightGBM")
    ],
    [6.8, 12.0, 22.8],
)
mean_short = {m: sum(short[o][m] for o in ORIGINS) / len(ORIGINS) for m in FIGURE}
check(
    "three days: mean score over the origins, and the method with the lowest one",
    (
        [round(mean_short[m], 2) for m in ("amortized", REFIT, "LightGBM")],
        min(mean_short, key=mean_short.__getitem__),
    ),
    ([1.46, 1.48, 1.55], "amortized"),
)
check(
    "three days: the method with the lowest score at each origin",
    [min(short[o], key=short[o].__getitem__) for o in ORIGINS],
    [REFIT, "LightGBM", "LightGBM", "amortized"],
)
gaps = {
    k: [max(scores_at(o, k).values()) - min(scores_at(o, k).values()) for o in ORIGINS]
    for k in CONTEXTS
}
check(
    "gap between the highest and the lowest score at origins 48, 62 and 76: 3 and 28 days",
    (span(gaps[3][1:], 2), span(gaps[28][1:], 2)),
    ((0.34, 0.54), (0.12, 0.16)),
)
check(
    "the same gap at origin 34: 3 and 28 days",
    (round(gaps[3][0], 2), round(gaps[28][0], 2)),
    (0.32, 0.59),
)
check(
    "origins 48, 62 and 76: more than half of the fall of the gap is between 3 and 7 days",
    all(gaps[3][i] - gaps[7][i] > 0.5 * (gaps[3][i] - gaps[28][i]) for i in (1, 2, 3)),
    True,
)
check(
    "origin 34: the score of LightGBM rises with the context",
    [scores_at(34, k)["LightGBM"] for k in CONTEXTS]
    == sorted(scores_at(34, k)["LightGBM"] for k in CONTEXTS),
    True,
)

# What is paid once per forecast date, and the refit on the whole history
check(
    "warm fit, simulation and training: about 12 minutes at every origin",
    all(abs((summary(o, "warm.json")["seconds"] + once[o]) / 60 - 12) < 0.6 for o in ORIGINS),
    True,
)
check(
    "refit: origins where the whole history has a higher score than the last 28 days",
    [o for o in ORIGINS if crps(o, REFIT, (o,)) > crps(o, REFIT, (28,))],
    [34, 48, 76],
)
check(
    "refit at origin 76: the whole history and the last 28 days",
    (round(crps(76, REFIT, (76,)), 3), round(crps(76, REFIT, (28,)), 3)),
    (1.444, 1.407),
)
check(
    "population prior against the inference method: largest difference of the network (%)",
    max(abs(v) for v in percents("amortized", REFIT, "all")),
    1.7,
)
check("origin 34 fails at every context length", any(passes[k][0] for k in CONTEXTS), False)
check(
    "origins where Chronos-2 is closer to its nominal level than the network",
    sum(
        max(abs(offsets[m][i]) for m in (AHEAD, REPEATED)) < abs(offsets["amortized"][i])
        for i in range(4)
    ),
    3,
)
check(
    "highest and lowest mean score: LightGBM at origins 34 and 62",
    (
        max(mean_score, key=lambda m: mean_score[m][0]),
        min(mean_score, key=lambda m: mean_score[m][2]),
    ),
    ("LightGBM", "LightGBM"),
)
check(
    "warm fit (min)", span([summary(o, "warm.json")["seconds"] / 60 for o in ORIGINS], 0), (2, 3)
)
check("simulation and training (min)", span([once[o] / 60 for o in ORIGINS], 1), (9.1, 9.8))
check(
    "break-even: a few hundred and a few thousand series",
    (span(single, -2), span(batch, -3)),
    ((200, 300), (3_000, 3_000)),
)
check(
    "products of the panel, about 30", span([panel[o]["products"] for o in ORIGINS], -1), (30, 30)
)
check(
    "series in five products, more than three quarters",
    min(panel[o]["share_of_series_in_top_five_products"] for o in ORIGINS) > 0.75,
    True,
)

if "--tables" in sys.argv:
    for name, lines in TABLES.items():
        print(f"\n{name}\n" + "\n".join(lines))
else:
    paper = PAPER.read_text()
    for name, lines in TABLES.items():
        check(
            f"{name}: rows that the paper does not hold as built here",
            [line for line in lines if line not in paper],
            [],
        )
    check("tables of the paper", sorted(re.findall(r"\{#(tbl-[a-z-]+)", paper)), sorted(TABLES))
    check("tabulars of the paper", paper.count("\\begin{tabular}"), len(TABLES))
print(f"{CHECKS} checks passed")
