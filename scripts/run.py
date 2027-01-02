"""Run one stage of the cold-start study for one forecast origin.

```bash
uv run python scripts/run.py <stage> --origin 62 [--panel top_5k]
```

The stages, in order: ``panel``, ``warm``, ``recovery``, ``train``, ``checks``,
``amortized``, ``refit``, ``timing``, ``nixtla``, ``lightgbm``, ``chronos``,
``counterfactual``, ``counterfactual_chronos``, ``score``.
Large artifacts go to ``outputs/origin_<n>/`` (not committed); the tables the
notebook loads go to ``results/origin_<n>/``. Another panel than the default
``top_1k`` has its own folder in both (`PANELS`): ``results/v2/origin_<n>/``
for ``top_5k`` and ``results/v3/origin_<n>/`` for ``top_15k``.

The study has four origins (`CONFIGS`). Design choices are made at the
development origin (day 62). ``lightgbm`` and ``chronos`` must run in separate
processes: on macOS LightGBM and torch load two OpenMP runtimes and crash each
other. So must ``counterfactual`` and ``counterfactual_chronos``.

Every stage records the commit and the configuration it ran with. ``score``
refuses to write the tables if a record is missing or if the stages disagree.
Every stage run also adds a line to ``results/origin_<n>/runs.jsonl``, which is
committed. At an origin other than the development origin, a stage that is
already in that log runs again only with ``--force``, and the log says so.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import partial, reduce
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Literal, NamedTuple

import bayesflow as bf
import jax.numpy as jnp
import keras
import numpy as np
import polars as pl
from jax import random
from jaxtyping import Bool, Float, PRNGKeyArray
from joblib import Parallel, delayed
from numpyro_forecast import eval_crps, forecast
from paths import ROOT

from src.amortizer import (
    build_workflow,
    demand_level,
    forecast_from_draws,
    network_inputs,
    sample_posterior,
    simulate_training_set,
    simulate_windows,
    summary_distances,
    train_workflow,
)
from src.benchmarks import (
    MAX_LAG,
    MAX_ROLLING_WINDOW,
    chronos_quantiles,
    fit_lightgbm,
    lightgbm_crossed_share,
    lightgbm_quantiles,
    load_chronos,
    population_quantiles,
    statsforecast_quantiles,
)
from src.data import (
    PLAN_WINDOW,
    build_panel,
    context_window,
    forecast_window,
    inputs_ahead,
    load_raw_dataset,
    panel_to_arrays,
)
from src.evaluation import comparison_verdict, paired_bootstrap, quantile_forecast, score_forecasts
from src.inference import fit_panel, population_draws, population_prior
from src.model import (
    base_prior,
    move_state_to_window_end,
    panel_model,
    simulate_panel,
    unpack_series_parameters,
)
from src.names import COVARIATES, QUANTILE_COLUMNS, TARGETS, ChronosLocation
from src.schemas import ForecastSchema
from src.types import Dynamics, Information, MultivariateNormalPrior, PanelArrays, Posterior

INFORMATION = ("planned", "realized")
"""The two information sets about the availability of the forecast days."""

BASE_PRIOR = "base prior"
"""Value of the ``dynamics`` column for the SVI refit under the base prior."""

REFIT = "svi (population prior)"
"""Method label of the SVI refit under the population prior."""

REFIT_BASE = "svi (base prior)"
"""Method label of the SVI refit under the base prior."""

ALL_CONTEXTS = "all"
"""Value of the ``k`` column of a comparison pooled over the context lengths."""

FULL_AVAILABILITY = "full availability"
"""The scenario of a counterfactual forecast with an availability of one on every forecast day."""

RECORDED_AVAILABILITY = "recorded availability"
"""The scenario of the network forecast that reads the availability recorded on the forecast days."""

JAX_WORKERS = int(os.environ.get("JAX_WORKERS", "3"))
"""Parallel JAX processes: one JAX program uses about four of the fourteen cores of the laptop.

The Modal container sets its own number in the environment (``scripts/names.py``).
"""

LIGHTGBM_WORKERS = int(os.environ.get("LIGHTGBM_WORKERS", "1"))
"""LightGBM fits of the ``lightgbm`` stage that run at once, each with its four threads.

The fits are independent, so their number changes no forecast. The Modal
container sets its own number in the environment (``scripts/names.py``).
"""

SIMULATED_COLD_SETS = 10
"""Sets of simulated contexts, each of the size of the cold set, that the real contexts are read against."""

OOD_LEVEL = 0.05
"""Share of the training simulations beyond the distance that flags a series.

The level of the out-of-distribution test of
[Li et al. (2024)](https://arxiv.org/abs/2409.04332).
"""

RANK_BINS = 20
"""Bins of the rank of a true value among the posterior draws (simulation-based calibration)."""

RECOVERY_EXAMPLES = 200
"""Simulated series per job whose true values and posterior medians are stored."""

SCORED_TOLERANCE = 1e-3
"""Relative and absolute difference that `check_scored` allows between two forecasts of one run."""

TRAINING_PRIOR = "training prior"
"""Label of the simulated series drawn from the prior the network was trained on."""

WIDE_PRIOR = "prior twice as wide"
"""Label of the simulated series drawn from a prior with twice the standard deviations."""

STAGE_FORECASTS = {
    "amortized": "amortized",
    "refit": "svi",
    "nixtla": "nixtla",
    "lightgbm": "lightgbm",
    "chronos": "chronos",
}
"""The forecast file, without its suffix, that each forecasting stage writes."""

Panel = Literal["top_1k", "top_5k", "top_15k", "full", "smoke"]

PANELS: dict[Panel, dict[str, int]] = {
    "top_1k": {},
    "top_5k": {"n_series": 5_000, "n_cold": 1_000},
    "top_15k": {"n_series": 15_000, "n_cold": 3_000},
    "full": {"n_series": 50_000, "n_cold": 10_000},
    "smoke": {
        "n_series": 200,
        "n_cold": 40,
        "check_simulations": 80,
        "network_seeds": 2,
        "svi_seeds": 1,
        "warm_steps": 2_000,
        "refit_steps": 1_000,
        "posterior_draws": 50,
        "forecast_draws": 100,
        "simulations_per_k": 256,
        "validation_per_k": 64,
        "epochs": 2,
        "bootstrap_resamples": 500,
    },
}
"""The settings of `Config` that each panel overrides.

``top_1k`` is version 1 of the study and takes the defaults. ``top_5k`` is
version 2 and ``top_15k`` version 3. ``full`` is every series that sold before
the origin, and it has not been run. One in five series is cold in every
panel, so a larger panel keeps the cold series of a smaller one
(`src.data.assign_split_by_stratum`).
``smoke`` rehearses every stage in minutes, for the Modal container: its
tables mean nothing.
"""

PANEL_FOLDERS: dict[Panel, str] = {
    "top_1k": "",
    "top_5k": "v2",
    "top_15k": "v3",
    "full": "full",
    "smoke": "smoke",
}
"""The folder of each panel under ``outputs/`` and ``results/``.

``top_1k`` has none: its tables stay where version 1 committed them.
"""


@dataclass(frozen=True)
class Config:
    """The settings of one origin, frozen in a commit before the origin is run."""

    origin: int
    dynamics: tuple[Dynamics, ...]
    development: bool = False
    panel: Panel = "top_1k"
    network_seeds: int = 5
    svi_seeds: int = 3
    split_seed: int = 20_261_110
    n_series: int = 1_000
    n_cold: int = 200
    horizon: int = 14
    contexts: tuple[int, ...] = (3, 7, 14, 28)
    k_max: int = 28
    timing_context: int = 14
    warm_steps: int = 60_000
    refit_steps: int = 60_000
    posterior_draws: int = 200
    forecast_draws: int = 500
    simulations_per_k: int = 4_096
    validation_per_k: int = 256
    check_simulations: int = 2_000
    epochs: int = 40
    batch_size: int = 256
    chronos_batch_size: int = 100
    bootstrap_resamples: int = 10_000

    @property
    def folder(self) -> Path:
        """The folder of this origin under ``outputs/`` and ``results/`` (`PANEL_FOLDERS`)."""
        return Path(PANEL_FOLDERS[self.panel]) / f"origin_{self.origin}"

    @property
    def outputs(self) -> Path:
        """Directory of the large artifacts of this origin."""
        return Path("outputs") / self.folder

    @property
    def results(self) -> Path:
        """Directory of the tables the notebook loads."""
        return Path("results") / self.folder


TREATMENTS: tuple[Dynamics, ...] = ("fitted", "base")
"""The two treatments of the dynamics coordinates of the population prior."""

CONFIGS = {
    34: Config(origin=34, dynamics=("base",)),
    48: Config(origin=48, dynamics=("base",)),
    62: Config(origin=62, dynamics=("base", "fitted"), development=True),
    76: Config(origin=76, dynamics=("base",)),
}
"""The settings of the four forecast origins, whose forecast windows do not overlap.

Day 62 is the development origin: it runs both treatments of the dynamics, and
its stages may be run again without ``--force``. The first treatment of
``dynamics`` is the reported one, and the only one of the other origins. The
notebook tells how the base treatment was chosen (*The history of this study*).
"""


def config_for(origin: int, panel: Panel) -> Config:
    """Return the configuration of an origin with the settings of a panel.

    Parameters
    ----------
    origin
        The forecast origin, a key of `CONFIGS`.
    panel
        The panel, a key of `PANELS`.

    Returns
    -------
    Config
        The configuration of the origin in `CONFIGS`, with the panel and the
        settings it overrides.
    """
    return replace(CONFIGS[origin], panel=panel, **PANELS[panel])


class Study(NamedTuple):
    """The panel of one origin, cut the ways the stages need it."""

    panel: pl.DataFrame
    origin: date
    warm: PanelArrays
    warm_ahead: PanelArrays
    scale: Float[np.ndarray, " series"]
    default_availability: float


def load_study(cfg: Config) -> Study:
    """Load the stored panel and derive the warm arrays of the training window."""
    panel = pl.read_parquet(cfg.outputs / "panel.parquet")
    origin = panel.select(pl.col("ds").min()).item() + timedelta(days=cfg.origin)
    warm = panel.filter(pl.col("split") == "warm")
    train = warm.filter(pl.col("ds") < origin)
    arrays = panel_to_arrays(train)
    last_week = context_window(warm, origin, PLAN_WINDOW)
    return Study(
        panel=panel,
        origin=origin,
        warm=arrays,
        warm_ahead=panel_to_arrays(forecast_window(warm, origin, cfg.horizon)),
        scale=arrays.sales.mean(axis=0),
        default_availability=float(last_week["availability"].to_numpy().mean()),
    )


def job_key(cfg: Config, stage: str, *job: int) -> PRNGKeyArray:
    """Return the random key of one job of a stage.

    Parameters
    ----------
    cfg
        The configuration. Its ``split_seed`` seeds every key, and its origin
        is folded in first, so two origins share no key.
    stage
        Name of the stage.
    job
        The integers that identify the job within the stage.

    Returns
    -------
    PRNGKeyArray
        A key that no other job of the study uses.
    """
    return reduce(
        random.fold_in,
        (cfg.origin, list(STAGES).index(stage), *job),
        random.PRNGKey(cfg.split_seed),
    )


def integer_seed(key: PRNGKeyArray) -> int:
    """Draw from a random key the integer seed that Keras and BayesFlow take."""
    return int(random.randint(key, (), 0, 2**31 - 1))


def write_json(path: Path, content: dict) -> None:
    """Write a small JSON table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def run_git(*arguments: str, root: Path = ROOT) -> str:
    """Run a git command in a repository and return its output."""
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(root), *arguments],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def current_commit(root: Path = ROOT) -> str:
    """Return the last commit that changed the code, marked when the code differs from it.

    The code is the package, the scripts and the locked dependencies. A commit
    that changes only tests, the notebook or the documentation leaves it as is.
    The commit is read from the history, so a shallow clone, whose first commit
    holds every file, gives another one than a full clone. A Modal container has
    the code and no repository: there the launcher passes the commit it read on
    the local machine in ``STUDY_COMMIT``, which is returned as it is.

    Parameters
    ----------
    root
        Root of the repository.

    Returns
    -------
    str
        The hash of the commit. If a file of the code is changed, added or not
        tracked, ``-dirty-`` and a hash of the changes follow, so that two
        states of uncommitted code get two names.
    """
    if commit := os.environ.get("STUDY_COMMIT"):
        return commit
    code = ("src", "scripts", "pyproject.toml", "uv.lock")
    commit = run_git("log", "-1", "--format=%H", "--", *code, root=root)
    changed = run_git("status", "--porcelain", "--untracked-files=all", "--", *code, root=root)
    if not changed:
        return commit
    difference = run_git("diff", "HEAD", "--", *code, root=root)
    return f"{commit}-dirty-{sha256((changed + difference).encode()).hexdigest()[:8]}"


def stage_provenance(cfg: Config) -> dict:
    """Return the configuration and the commit a stage runs with, as JSON stores them."""
    return json.loads(json.dumps(asdict(cfg))) | {"commit": current_commit()}


def run_log(cfg: Config) -> list[dict]:
    """Read the log of the stage runs of an origin, oldest first."""
    path = cfg.results / "runs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def stage_seconds(cfg: Config) -> dict[str, float]:
    """Return the run time of the stages, after checking where their outputs come from.

    Parameters
    ----------
    cfg
        The configuration of the origin.

    Returns
    -------
    dict
        Seconds of every stage but ``score``, as `run_stage()` recorded them.

    Raises
    ------
    RuntimeError
        If a stage has no record, if a stage ran at another commit or with
        another configuration than the current ones, or if the stored forecast
        files are not exactly those of `STAGE_FORECASTS`.
    """
    expected = stage_provenance(cfg)
    paths = {name: cfg.outputs / "stages" / f"{name}.json" for name in STAGES if name != "score"}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        msg = f"the stages {missing} have no record: run them with this script"
        raise RuntimeError(msg)
    records = {name: json.loads(path.read_text()) for name, path in paths.items()}
    stale = [
        name
        for name, record in records.items()
        if {key: record.get(key) for key in expected} != expected
    ]
    if stale:
        msg = f"the stages {stale} ran at another commit or configuration: run them again"
        raise RuntimeError(msg)
    stored = sorted(path.stem for path in (cfg.outputs / "forecasts").glob("*.parquet"))
    if stored != sorted(STAGE_FORECASTS.values()):
        msg = f"the forecast files {stored} are not those of the stages: {STAGE_FORECASTS}"
        raise RuntimeError(msg)
    return {name: record["seconds"] for name, record in records.items()}


def loss_change(losses: Float[np.ndarray, " steps"]) -> float:
    """Relative change of the SVI loss over the last 5% of the steps (means of 100 steps)."""
    return float(losses[-100:].mean() / losses[-(losses.size // 20) :][:100].mean() - 1.0)


def horizon_tercile(day: pl.Expr) -> pl.Expr:
    """Third of a 14-day horizon that a forecast day, counted from zero, falls in."""
    return pl.when(day < 5).then(1).when(day < 10).then(2).otherwise(3)


def cold_windows(
    study: Study, cfg: Config, k: int
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Cut what a method may see of the cold series.

    Parameters
    ----------
    study
        The panel of the origin.
    cfg
        The configuration of the origin.
    k
        Number of context days.

    Returns
    -------
    context : polars.DataFrame
        The last ``k`` days of every cold series before the origin.
    ahead : dict
        The inputs of the forecast days under each information set, without
        sales.
    """
    cold = study.panel.filter(pl.col("split") == "cold")
    context = context_window(cold, study.origin, k)
    future = forecast_window(cold, study.origin, cfg.horizon)
    ahead = {
        information: inputs_ahead(context, future, information, study.default_availability)
        for information in INFORMATION
    }
    return context, ahead


def warm_inputs_ahead(study: Study, cfg: Config) -> dict[str, pl.DataFrame]:
    """Cut the inputs of the forecast days of the warm series, as a forecast would read them.

    They are built like those of a cold series (`cold_windows`), from the last
    `PLAN_WINDOW` days of each warm series. Under planned availability a warm
    series carries the mean availability of those days, where a cold series
    with a shorter context carries the mean of its context.

    Parameters
    ----------
    study
        The panel of the origin.
    cfg
        The configuration of the origin.

    Returns
    -------
    dict
        The inputs of the forecast days of the warm series under each
        information set, without sales.
    """
    warm = study.panel.filter(pl.col("split") == "warm")
    context = context_window(warm, study.origin, PLAN_WINDOW)
    future = forecast_window(warm, study.origin, cfg.horizon)
    return {
        information: inputs_ahead(context, future, information, study.default_availability)
        for information in INFORMATION
    }


def repeated_input_mismatch(train: pl.DataFrame, ahead: pl.DataFrame) -> dict[str, float]:
    """Measure how far the last inputs of a series are from the inputs of its forecast days.

    Parameters
    ----------
    train
        The series, every day before the forecast origin.
    ahead
        The inputs of the forecast days of the same series.

    Returns
    -------
    dict
        Per input of `src.names.COVARIATES`, the share of the cells of
        ``ahead`` (series and day) whose value differs from the value of the
        last day of ``train`` of the same series.
    """
    last = train.sort("unique_id", "ds").group_by("unique_id", maintain_order=True).last()
    both = ahead.join(last.select("unique_id", *COVARIATES), on="unique_id", suffix="_last")
    return {
        name: float(both.select((pl.col(name) != pl.col(f"{name}_last")).mean()).item())
        for name in COVARIATES
    }


def label_forecast(frame: pl.DataFrame, **columns: str | int) -> pl.DataFrame:
    """Validate a forecast frame and add the columns that identify its run."""
    frame = ForecastSchema.validate(frame)
    return frame.with_columns([pl.lit(value).alias(name) for name, value in columns.items()])


def write_forecasts(cfg: Config, stage: str, frames: list[pl.DataFrame]) -> None:
    """Store the forecasts of one stage in its file of `STAGE_FORECASTS`."""
    path = cfg.outputs / "forecasts" / f"{STAGE_FORECASTS[stage]}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(frames, how="diagonal_relaxed").write_parquet(path)


def load_warm_fit(cfg: Config) -> Posterior:
    """Load the stored draws of the warm fit."""
    with np.load(cfg.outputs / "warm_fit.npz") as stored:
        return {name: stored[name] for name in stored.files}


def panel_base_prior(log_scale: Float[np.ndarray, " series"]) -> MultivariateNormalPrior:
    """Return the base prior with the Normal fitted to the log scales of the warm series."""
    return base_prior(log_scale=(float(log_scale.mean()), float(log_scale.std())))


def stage_panel(cfg: Config) -> None:
    """Build and store the panel, and a summary of it."""
    panel = build_panel(
        load_raw_dataset(),
        n_series=cfg.n_series,
        t_train=cfg.origin,
        n_cold=cfg.n_cold,
        seed=cfg.split_seed,
    )
    cfg.outputs.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(cfg.outputs / "panel.parquet")
    study = load_study(cfg)
    train = panel.filter(pl.col("ds") < study.origin)
    cold = panel.filter(pl.col("split") == "cold")
    products = panel.group_by("product_id").agg(pl.col("unique_id").n_unique().alias("series"))
    top_five = products.sort("series", descending=True).head(5)["series"].sum()
    cold_products = cold.group_by("product_id").agg(pl.col("unique_id").n_unique().alias("series"))
    cold_top_five = cold_products.sort("series", descending=True).head(5)["series"].sum()
    constant = (
        train.filter(pl.col("split") == "warm")
        .group_by("unique_id")
        .agg(pl.col("activity_flag", "discount_magnitude").n_unique() == 1)
    )
    write_json(
        cfg.results / "panel.json",
        {
            "series": panel["unique_id"].n_unique(),
            "warm": panel.filter(pl.col("split") == "warm")["unique_id"].n_unique(),
            "cold": cold["unique_id"].n_unique(),
            "stores": panel["store_id"].n_unique(),
            "products": panel["product_id"].n_unique(),
            "share_of_series_in_top_five_products": top_five / panel["unique_id"].n_unique(),
            "cold_products": cold_products.height,
            "share_of_cold_series_in_top_five_products": cold_top_five
            / cold["unique_id"].n_unique(),
            "cold_series_of_a_product_without_a_warm_series": cold.filter(
                ~pl.col("product_id").is_in(
                    panel.filter(pl.col("split") == "warm")["product_id"].unique().implode()
                )
            )["unique_id"].n_unique(),
            "first_day": str(panel["ds"].min()),
            "origin": str(study.origin),
            "last_day": str(panel["ds"].max()),
            "post_launch_days_before_origin": train.filter(pl.col("post_launch") > 0)[
                "ds"
            ].n_unique(),
            "share_zero_sales_days": float((train["y"].to_numpy() == 0).mean()),
            "share_days_availability_below_half": float(
                (train["availability"].to_numpy() < 0.5).mean()
            ),
            "share_of_warm_series_with_a_constant_promotion": constant["activity_flag"].mean(),
            "share_of_warm_series_with_a_constant_discount": constant["discount_magnitude"].mean(),
            "scale_quantiles": dict(
                zip(
                    ("min", "q25", "median", "q75", "max"),
                    np.quantile(study.scale, [0.0, 0.25, 0.5, 0.75, 1.0]).round(3).tolist(),
                    strict=True,
                )
            ),
            "planned_availability_without_history": study.default_availability,
        },
    )


def stage_warm(cfg: Config) -> None:
    """Fit the warm panel under the base prior and check its forecast of the warm series."""
    study = load_study(cfg)
    local_forecasts = statsforecast_quantiles(warm_history(study), cfg.horizon)
    model = partial(panel_model, prior=base_prior(), scale=study.scale)
    key_fit, key_forecast = random.split(job_key(cfg, "warm"))
    fit = fit_panel(
        key_fit,
        model,
        study.warm.inputs,
        study.warm.sales,
        num_steps=cfg.warm_steps,
        num_draws=cfg.posterior_draws,
        batch_size=100,
    )
    log_scale = np.log(study.scale)
    np.savez_compressed(
        cfg.outputs / "warm_fit.npz",
        u=fit.posterior["u"],
        level=fit.posterior["level"],
        slope=fit.posterior["slope"],
        log_scale=log_scale,
    )
    steps = np.arange(0, cfg.warm_steps, 100)
    pl.DataFrame({"step": steps, "loss": fit.losses[steps]}).write_parquet(
        cfg.results / "warm_losses.parquet"
    )

    inputs = np.concatenate([study.warm.inputs, study.warm_ahead.inputs], axis=1)
    draws = np.asarray(
        forecast(
            key_forecast,
            model,
            fit.posterior,
            jnp.asarray(study.warm.sales),
            jnp.asarray(inputs),
            batch_size=100,
        )
    )
    actuals = forecast_window(study.panel, study.origin, cfg.horizon)
    forecasts = pl.concat(
        [
            quantile_forecast(draws, study.warm.unique_id, study.warm_ahead.ds, "panel model"),
            local_forecasts,
        ]
    )
    scores = (
        score_forecasts(forecasts, actuals)
        .group_by("method")
        .agg(pl.col("crps").mean())
        .sort("crps")
    )
    write_json(
        cfg.results / "warm.json",
        {
            "seconds": fit.seconds,
            "steps": cfg.warm_steps,
            "final_loss": float(fit.losses[-100:].mean()),
            "loss_change_over_last_5_percent": loss_change(fit.losses),
            "sample_crps": float(eval_crps(np.clip(draws, 0.0, None), study.warm_ahead.sales)),
            "crps": dict(zip(scores["method"], scores["crps"].round(4), strict=True)),
        },
    )
    base = panel_base_prior(log_scale)
    rows = []
    for dynamics in TREATMENTS:
        prior = population_prior(fit.posterior, log_scale, k=0, dynamics=dynamics)
        rows.append(
            pl.DataFrame(
                {
                    "dynamics": dynamics,
                    "coordinate": TARGETS,
                    "loc": prior.loc.astype(np.float64),
                    "scale": np.sqrt(np.diag(prior.scale_tril @ prior.scale_tril.T)).astype(
                        np.float64
                    ),
                    "base_loc": base.loc.astype(np.float64),
                    "base_scale": np.diag(base.scale_tril).astype(np.float64),
                }
            )
        )
    pl.concat(rows).write_parquet(cfg.results / "prior.parquet")


def recovery_job(cfg: Config, truth: Dynamics) -> pl.DataFrame:
    """Simulate a warm panel with known parameters and refit it as the warm panel was fitted.

    The refit receives the true scale of each simulated series, so the fitted
    and the true parameters are on the same axis.

    Parameters
    ----------
    cfg
        The configuration of the origin.
    truth
        The treatment of the dynamics of the prior the panel is simulated from.

    Returns
    -------
    polars.DataFrame
        One row per simulated series and parameter: the true value and the
        posterior mean of the refit.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    truth_prior = population_prior(posterior, posterior["log_scale"], k=cfg.origin, dynamics=truth)
    key_simulate, key_fit = random.split(job_key(cfg, "recovery", TREATMENTS.index(truth)))
    draw = simulate_panel(key_simulate, study.warm.inputs, prior=truth_prior)
    u_true = np.asarray(draw["u"][0])
    scale = np.exp(u_true[:, 0])
    fit = fit_panel(
        key_fit,
        partial(panel_model, prior=base_prior(), scale=scale),
        study.warm.inputs,
        np.asarray(draw["obs"][0]),
        num_steps=cfg.warm_steps,
        num_draws=cfg.posterior_draws,
        batch_size=100,
    )
    true = unpack_series_parameters(jnp.asarray(u_true[:, 1:]), scale=scale)
    draws = fit.posterior["u"]
    fitted = unpack_series_parameters(
        jnp.asarray(draws), scale=np.broadcast_to(scale, draws.shape[:2])
    )
    names = ("drift_scale", "slope_damping", "slope_scale", "sigma")
    return pl.concat(
        pl.DataFrame(
            {
                "truth": truth,
                "parameter": name,
                "true": np.asarray(getattr(true, name), dtype=np.float64),
                "fitted": np.asarray(getattr(fitted, name), dtype=np.float64).mean(axis=0),
            }
        )
        for name in names
    )


def stage_recovery(cfg: Config) -> None:
    """Measure what the warm fit does to dynamics of a known size.

    Two panels are simulated and refitted: one whose dynamics are the fitted
    ones, and one whose dynamics follow the base prior, whose level moves more
    from day to day.
    """
    tables = Parallel(n_jobs=min(2, JAX_WORKERS))(
        delayed(recovery_job)(cfg, truth) for truth in TREATMENTS
    )
    pl.concat(tables).write_parquet(cfg.results / "recovery.parquet")


def train_job(cfg: Config, dynamics: Dynamics, seed: int) -> dict:
    """Train one network on the stored simulations and store it."""
    with np.load(cfg.outputs / f"simulations_{dynamics}.npz") as stored:
        sets = {name: stored[name] for name in stored.files}
    training = {name[len("train_") :]: v for name, v in sets.items() if name.startswith("train_")}
    held_out = {name[len("val_") :]: v for name, v in sets.items() if name.startswith("val_")}
    key = job_key(cfg, "train", TREATMENTS.index(dynamics), seed)
    workflow = build_workflow(seed=integer_seed(key))
    start = perf_counter()
    history = train_workflow(
        workflow, training, held_out, epochs=cfg.epochs, batch_size=cfg.batch_size
    )
    seconds = perf_counter() - start
    workflow.estimator.save(cfg.outputs / f"estimator_{dynamics}_{seed}.keras")
    return {"dynamics": dynamics, "seed": seed, "seconds": seconds} | history


def stage_train(cfg: Config) -> None:
    """Simulate the training sets and train the networks.

    The first network is trained alone, so its wall time is free of contention
    and is the one the cost comparison uses. The others share the machine,
    `JAX_WORKERS` at a time, and their wall times are stored next to it. The
    simulation time includes compilation.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    summary: dict[str, dict] = {}
    for dynamics in cfg.dynamics:
        priors = {
            k: population_prior(posterior, posterior["log_scale"], k=k, dynamics=dynamics)
            for k in range(1, cfg.k_max + 1)
        }
        key_train, key_val = random.split(job_key(cfg, "train", TREATMENTS.index(dynamics)))
        start = perf_counter()
        training = simulate_training_set(
            key_train, study.warm.inputs, priors, num_per_k=cfg.simulations_per_k
        )
        held_out = simulate_training_set(
            key_val, study.warm.inputs, priors, num_per_k=cfg.validation_per_k
        )
        simulation_seconds = perf_counter() - start
        negative = np.sinh(training["context"][..., 0]) < 0
        summary[dynamics] = {
            "simulation_seconds": simulation_seconds,
            "simulations": int(training["k"].size),
            "share_negative_sales": float(negative[training["observed"]].mean()),
            "share_negative_sales_by_k": {
                str(k): float(
                    negative[training["k"] == k][training["observed"][training["k"] == k]].mean()
                )
                for k in cfg.contexts
            },
        }
        stored = {f"train_{name}": values for name, values in training.items()}
        stored |= {f"val_{name}": values for name, values in held_out.items()}
        np.savez_compressed(cfg.outputs / f"simulations_{dynamics}.npz", **stored)  # ty: ignore[invalid-argument-type]
    first, *others = [
        (dynamics, seed) for dynamics in cfg.dynamics for seed in range(cfg.network_seeds)
    ]
    histories = [
        train_job(cfg, *first),
        *Parallel(n_jobs=JAX_WORKERS)(
            delayed(train_job)(cfg, dynamics, seed) for dynamics, seed in others
        ),
    ]
    rows = [
        {
            "dynamics": h["dynamics"],
            "seed": h["seed"],
            "epoch": epoch + 1,
            "loss": h["loss"][epoch],
            "val_loss": h["val_loss"][epoch],
        }
        for h in histories
        for epoch in range(cfg.epochs)
    ]
    pl.DataFrame(rows).write_parquet(cfg.results / "training.parquet")
    for history in histories:
        seconds = summary[history["dynamics"]].setdefault("training_seconds", {})
        seconds[str(history["seed"])] = history["seconds"]
    summary[first[0]]["training_seconds_alone"] = histories[0]["seconds"]
    write_json(cfg.results / "training.json", summary)


def load_estimator(cfg: Config, dynamics: Dynamics, seed: int) -> bf.BasicEstimator:
    """Load a trained network."""
    return keras.saving.load_model(cfg.outputs / f"estimator_{dynamics}_{seed}.keras")


def network_keys(
    cfg: Config, dynamics: Dynamics, seed: int, k: int
) -> tuple[PRNGKeyArray, PRNGKeyArray]:
    """Return the keys of the posterior draws and of the forecast of one network and context."""
    keys = random.split(job_key(cfg, "amortized", TREATMENTS.index(dynamics)), 4)
    key_network, key = random.split(reduce(random.fold_in, (seed, k), keys[3]))
    return key_network, key


def simulated_actuals(
    future: Float[np.ndarray, " time series"], ids: list[str], days: list[date]
) -> pl.DataFrame:
    """Lay simulated future sales out as the frame `score_forecasts` reads."""
    return pl.DataFrame(
        {
            "unique_id": np.repeat(np.asarray(ids), len(days)),
            "ds": days * len(ids),
            "y": np.clip(future, 0.0, None).T.reshape(-1).astype(np.float64),
        }
    )


def summarize_predictive(scores: pl.DataFrame, origin: date, **columns: str | int) -> pl.DataFrame:
    """Count the scored cells by method, third of the horizon and PIT value.

    Parameters
    ----------
    scores
        The cells of `src.evaluation.score_forecasts`.
    origin
        The first forecast day.
    columns
        Constant columns that identify the run.

    Returns
    -------
    polars.DataFrame
        Per group the number of cells, the sum of their scores and the number
        of covered cells.
    """
    groups = ["method", "tercile", "pit", "pit_ties"]
    day = (pl.col("ds") - origin).dt.total_days()
    return (
        scores.with_columns(horizon_tercile(day).alias("tercile"))
        .group_by(groups)
        .agg(
            pl.len().alias("cells"),
            pl.col("crps").sum().alias("crps_sum"),
            pl.col("covered").sum().alias("covered"),
        )
        .with_columns([pl.lit(value).alias(name) for name, value in columns.items()])
        .sort(groups)
    )


def count_covered_by_flag(
    flagged: Bool[np.ndarray, " series"],
    theta: Float[np.ndarray, " series draws dim"],
    truth: Float[np.ndarray, " series dim"],
) -> pl.DataFrame:
    """Count the simulated series whose interval holds the true demand level, by flag.

    Parameters
    ----------
    flagged
        Whether the out-of-distribution test flags each series.
    theta
        Posterior draws of `TARGETS` for each series.
    truth
        The vector each series was simulated from.

    Returns
    -------
    polars.DataFrame
        One row per value of ``flagged``: the number of series, and of those
        whose central 90% interval of the demand level holds the true one.
    """
    low, high = np.quantile(demand_level(theta), [0.05, 0.95], axis=1)
    level = demand_level(truth)
    return (
        pl.DataFrame({"flagged": flagged, "covered": (level >= low) & (level <= high)})
        .group_by("flagged")
        .agg(pl.len().alias("series"), pl.col("covered").sum())
        .sort("flagged")
    )


def flag_threshold(estimator: bf.BasicEstimator, reference: dict[str, np.ndarray]) -> float:
    """Return the distance beyond which a series is flagged as out of distribution.

    It is the ``1 - OOD_LEVEL`` quantile of the distances of the reference
    windows to their own set (`src.amortizer.summary_distances`).
    """
    return float(np.quantile(summary_distances(estimator, reference, reference), 1 - OOD_LEVEL))


def check_job(cfg: Config, dynamics: Dynamics, k: int) -> dict[str, pl.DataFrame]:
    """Check the network of seed 0 on simulated series of known truth and on the real contexts.

    The amortized posterior and the SVI refit are compared on
    ``check_simulations`` series simulated from the prior: the forecasts, the
    calibration, the ranks of the true values among the draws and the recovery
    of the true values by the posterior medians. Simulated contexts, in
    `SIMULATED_COLD_SETS` sets of the size of the cold set, give the distances
    in summary space that the simulator produces by itself; the distance of the
    real contexts is read against them.

    The out-of-distribution test of the network is checked on two simulated
    sets of known truth: series from the prior, which it should flag at the
    rate `OOD_LEVEL`, and series from a prior twice as wide, which it should
    flag more often. Both sets are also refitted, and the intervals of the
    demand level of both methods are counted by flag. On the second set the
    prior of either method is not the one the series come from, so a lower
    coverage there is no fault of a method: the two methods are read against
    each other.

    Parameters
    ----------
    cfg
        The configuration of the origin.
    dynamics
        The treatment of the dynamics of the population prior.
    k
        Number of context days.

    Returns
    -------
    dict
        The result tables ``simulated_predictive``, ``simulated_calibration``,
        ``simulated_ranks``, ``simulated_recovery``, ``simulated_flags``,
        ``simulated_distances`` and ``summary_space``, by name.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    prior = population_prior(posterior, posterior["log_scale"], k=k, dynamics=dynamics)
    keys = random.split(job_key(cfg, "checks", TREATMENTS.index(dynamics), k), 6)
    checked = cfg.check_simulations
    num_contexts = max(checked, SIMULATED_COLD_SETS * cfg.n_cold)
    series = np.asarray(random.choice(keys[0], study.warm.inputs.shape[-1], (num_contexts,)))
    context_inputs = study.warm.inputs[:, cfg.origin - k :][:, :, series]
    inputs = np.concatenate([context_inputs, study.warm_ahead.inputs[:, :, series]], axis=1)
    windows = simulate_windows(keys[1], inputs, prior=prior, k=k)
    ids = [f"simulated_{i}" for i in range(checked)]
    days = study.warm_ahead.ds
    actuals = simulated_actuals(windows.future[:, :checked], ids, days)

    context, observed = network_inputs(windows.sales, context_inputs, k_max=cfg.k_max)
    estimator = load_estimator(cfg, dynamics, 0)
    theta = sample_posterior(
        estimator,
        context[:checked],
        observed[:checked],
        num_draws=cfg.posterior_draws,
        seed=integer_seed(keys[5]),
    )
    amortized = forecast_from_draws(keys[2], theta, inputs[:, k:, :checked])

    model = partial(panel_model, prior=prior)
    sales = windows.sales[:, :checked]
    fit = fit_panel(
        keys[3],
        model,
        context_inputs[:, :, :checked],
        sales,
        num_steps=cfg.refit_steps,
        num_draws=cfg.posterior_draws,
    )
    refit = np.asarray(
        forecast(
            keys[4],
            model,
            fit.posterior,
            jnp.asarray(sales),
            jnp.asarray(inputs[:, :, :checked]),
        )
    )
    theta_refit = move_state_to_window_end(
        fit.posterior["u"], fit.posterior["level"], fit.posterior["slope"]
    )

    forecasts = pl.concat(
        [
            quantile_forecast(amortized, ids, days, "amortized"),
            quantile_forecast(refit, ids, days, REFIT),
        ]
    )
    predictive = summarize_predictive(
        score_forecasts(forecasts, actuals), study.origin, dynamics=dynamics, k=k
    )

    names = [*TARGETS, "demand_level"]
    truth = windows.theta[:checked]
    true = np.concatenate([truth, demand_level(truth)[:, None]], axis=-1)
    estimates = {
        "amortized": np.concatenate([theta, demand_level(theta)[..., None]], axis=-1),
        REFIT: np.concatenate(
            [theta_refit, demand_level(theta_refit)[..., None]], axis=-1
        ).swapaxes(0, 1),
    }
    run = {"dynamics": dynamics, "k": k}
    examples = min(checked, RECOVERY_EXAMPLES)
    rows, ranks, recovery = [], [], []
    for method, draws in estimates.items():
        error = bf.diagnostics.metrics.calibration_error(draws, true, variable_names=names)
        contraction = bf.diagnostics.metrics.posterior_contraction(
            draws, true, variable_names=names
        )
        low, high = np.quantile(draws, [0.05, 0.95], axis=1)
        median = np.median(draws, axis=1)
        rows.append(
            pl.DataFrame(
                run
                | {
                    "method": method,
                    "variable": names,
                    "calibration_error": np.asarray(error["values"], dtype=np.float64),
                    "contraction": np.asarray(contraction["values"], dtype=np.float64),
                    "coverage_90": ((true >= low) & (true <= high)).mean(axis=0),
                    "recovery_correlation": [
                        float(np.corrcoef(true[:, i], median[:, i])[0, 1])
                        for i in range(len(names))
                    ],
                }
            )
        )
        # One draw is left out: with an even number of possible ranks the bins hold as many each.
        rank = bf.utils.ecdf.fractional_ranks(draws[:, : cfg.posterior_draws - 1], true)
        ranks.append(
            pl.DataFrame(
                run
                | {
                    "method": method,
                    "variable": np.repeat(names, RANK_BINS),
                    "bin": np.tile(np.arange(RANK_BINS), len(names)),
                    "simulations": np.concatenate(
                        [
                            np.histogram(rank[:, i], bins=RANK_BINS, range=(0.0, 1.0))[0]
                            for i in range(len(names))
                        ]
                    ),
                }
            )
        )
        recovery.append(
            pl.DataFrame(
                run
                | {
                    "method": method,
                    "variable": np.tile(names, examples),
                    "simulation": np.repeat(np.arange(examples), len(names)),
                    "true": true[:examples].reshape(-1).astype(np.float32),
                    "median": median[:examples].reshape(-1).astype(np.float32),
                }
            )
        )

    with np.load(cfg.outputs / f"simulations_{dynamics}.npz") as stored:
        same_k = stored["val_k"] == k
        reference = {name: stored[f"val_{name}"][same_k] for name in ("context", "observed")}
        trained = stored["train_k"] == k
        training = {name: stored[f"train_{name}"][trained] for name in ("context", "observed")}
    threshold = flag_threshold(estimator, training)
    wide = MultivariateNormalPrior(loc=prior.loc, scale_tril=2 * prior.scale_tril)
    shifted = simulate_windows(random.fold_in(keys[1], 1), inputs[:, :, :checked], prior=wide, k=k)
    shifted_context, shifted_observed = network_inputs(
        shifted.sales, context_inputs[:, :, :checked], k_max=cfg.k_max
    )
    shifted_theta = sample_posterior(
        estimator,
        shifted_context,
        shifted_observed,
        num_draws=cfg.posterior_draws,
        seed=integer_seed(random.fold_in(keys[5], 1)),
    )
    shifted_fit = fit_panel(
        random.fold_in(keys[3], 1),
        model,
        context_inputs[:, :, :checked],
        shifted.sales,
        num_steps=cfg.refit_steps,
        num_draws=cfg.posterior_draws,
    )
    shifted_refit = move_state_to_window_end(
        shifted_fit.posterior["u"], shifted_fit.posterior["level"], shifted_fit.posterior["slope"]
    )
    simulated_sets = {
        TRAINING_PRIOR: (context[:checked], observed[:checked], truth, theta, theta_refit),
        WIDE_PRIOR: (
            shifted_context,
            shifted_observed,
            shifted.theta,
            shifted_theta,
            shifted_refit,
        ),
    }
    flags, simulated_distances = [], []
    for simulations, (contexts, masks, vectors, *posteriors) in simulated_sets.items():
        distance = summary_distances(estimator, {"context": contexts, "observed": masks}, training)
        labels = run | {"simulations": simulations}
        simulated_distances.append(pl.DataFrame(labels | {"distance": distance}))
        for method, draws in zip(("amortized", REFIT), posteriors, strict=True):
            series_first = draws if method == "amortized" else draws.swapaxes(0, 1)
            flags.append(
                count_covered_by_flag(distance > threshold, series_first, vectors).with_columns(
                    [
                        pl.lit(value).alias(name)
                        for name, value in (labels | {"method": method}).items()
                    ]
                )
            )

    real = panel_to_arrays(cold_windows(study, cfg, k)[0])
    real_context, real_observed = network_inputs(real.sales, real.inputs, k_max=cfg.k_max)
    sets = [{"context": real_context, "observed": real_observed}]
    sets += [
        {
            "context": context[start : start + cfg.n_cold],
            "observed": observed[start : start + cfg.n_cold],
        }
        for start in range(0, num_contexts - cfg.n_cold + 1, cfg.n_cold)
    ]
    distances = [
        float(
            bf.diagnostics.metrics.summary_space_comparison(
                observed_data=data,
                reference_data=reference,
                estimator=estimator,
                num_null_samples=0,
            )[0]
        )
        for data in sets
    ]
    summary_space = pl.DataFrame(
        {
            "dynamics": dynamics,
            "k": k,
            "distance": distances[0],
            "simulated_median": float(np.median(distances[1:])),
            "simulated_max": float(np.max(distances[1:])),
            "simulated_sets": len(distances) - 1,
        }
    )
    return {
        "simulated_predictive": predictive,
        "simulated_calibration": pl.concat(rows),
        "simulated_ranks": pl.concat(ranks),
        "simulated_recovery": pl.concat(recovery),
        "simulated_flags": pl.concat(flags),
        "simulated_distances": pl.concat(simulated_distances),
        "summary_space": summary_space,
    }


def stage_checks(cfg: Config) -> None:
    """Check the amortized inference on simulations and against the real contexts."""
    jobs = [(dynamics, k) for dynamics in cfg.dynamics for k in cfg.contexts]
    results = Parallel(n_jobs=JAX_WORKERS)(
        delayed(check_job)(cfg, dynamics, k) for dynamics, k in jobs
    )
    for name in results[0]:
        pl.concat(r[name] for r in results).write_parquet(cfg.results / f"{name}.parquet")


def stage_amortized(cfg: Config) -> None:
    """Forecast the cold series with the networks, and without history from the prior.

    Without history there are two forecasts. ``prior`` runs the model from
    draws of the Gaussian population prior. ``prior (pooled draws)`` runs it
    from the pooled posterior vectors of the warm series themselves, with the
    dynamics coordinates treated as in the population prior. Both information
    sets share their random numbers.

    The distance of every cold series to the training simulations of its
    context length, in the summary space of each network, goes to
    ``summary_distances.parquet`` with the distance that flags a series
    (`flag_threshold`).
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    log_scale = posterior["log_scale"]
    frames, distances = [], []
    for dynamics in cfg.dynamics:
        keys = random.split(job_key(cfg, "amortized", TREATMENTS.index(dynamics)), 4)
        prior = population_prior(posterior, log_scale, k=0, dynamics=dynamics)
        pooled = population_draws(
            keys[0],
            posterior,
            log_scale,
            k=0,
            dynamics=dynamics,
            num_draws=cfg.forecast_draws,
            num_series=study.panel.filter(pl.col("split") == "cold")["unique_id"].n_unique(),
        )
        _, ahead = cold_windows(study, cfg, 0)
        for information in INFORMATION:
            arrays = panel_to_arrays(ahead[information])
            run = {"information": information, "dynamics": dynamics, "k": 0, "seed": 0}
            gaussian = simulate_panel(
                keys[1], arrays.inputs, prior=prior, num_draws=cfg.forecast_draws
            )
            frames.append(
                label_forecast(
                    quantile_forecast(
                        np.asarray(gaussian["obs"]), arrays.unique_id, arrays.ds, "prior"
                    ),
                    **run,
                )
            )
            empirical = simulate_panel(keys[2], arrays.inputs, u=pooled)
            frames.append(
                label_forecast(
                    quantile_forecast(
                        np.asarray(empirical["obs"]),
                        arrays.unique_id,
                        arrays.ds,
                        "prior (pooled draws)",
                    ),
                    **run,
                )
            )

        with np.load(cfg.outputs / f"simulations_{dynamics}.npz") as stored:
            training = {name: stored[f"train_{name}"] for name in ("context", "observed", "k")}
        for seed in range(cfg.network_seeds):
            estimator = load_estimator(cfg, dynamics, seed)
            for k in cfg.contexts:
                context, ahead = cold_windows(study, cfg, k)
                arrays = panel_to_arrays(context)
                network, observed = network_inputs(arrays.sales, arrays.inputs, k_max=cfg.k_max)
                same_k = training["k"] == k
                reference = {name: training[name][same_k] for name in ("context", "observed")}
                distances.append(
                    pl.DataFrame(
                        {
                            "dynamics": dynamics,
                            "seed": seed,
                            "k": k,
                            "unique_id": arrays.unique_id,
                            "distance": summary_distances(
                                estimator, {"context": network, "observed": observed}, reference
                            ),
                            "threshold": flag_threshold(estimator, reference),
                        }
                    )
                )
                key_network, key = network_keys(cfg, dynamics, seed, k)
                theta = sample_posterior(
                    estimator,
                    network,
                    observed,
                    num_draws=cfg.forecast_draws,
                    seed=integer_seed(key_network),
                )
                for information in INFORMATION:
                    future = panel_to_arrays(ahead[information])
                    draws = forecast_from_draws(key, theta, future.inputs)
                    frames.append(
                        label_forecast(
                            quantile_forecast(draws, future.unique_id, future.ds, "amortized"),
                            information=information,
                            dynamics=dynamics,
                            k=k,
                            seed=seed,
                        )
                    )
    write_forecasts(cfg, "amortized", frames)
    pl.concat(distances).write_parquet(cfg.results / "summary_distances.parquet")


def refit_seconds(
    key: PRNGKeyArray,
    model: partial,
    context: PanelArrays,
    inputs: Float[np.ndarray, " inputs duration series"],
    *,
    num_steps: int,
    num_draws: int,
) -> float:
    """Wall time of one SVI refit of context windows and of its forecast.

    Parameters
    ----------
    key
        Random key of the refit.
    model
        The panel model with its prior bound.
    context
        The context windows.
    inputs
        The inputs of the context and of the forecast days, concatenated.
    num_steps
        Number of SVI steps.
    num_draws
        Number of posterior draws.

    Returns
    -------
    float
        Seconds from the start of the fit to the forecast draws on the host.
    """
    key_fit, key_forecast = random.split(key)
    start = perf_counter()
    fit = fit_panel(
        key_fit,
        model,
        context.inputs,
        context.sales,
        num_steps=num_steps,
        num_draws=num_draws,
        batch_size=100,
    )
    np.asarray(
        forecast(
            key_forecast,
            model,
            fit.posterior,
            jnp.asarray(context.sales),
            jnp.asarray(inputs),
            batch_size=100,
        )
    )
    return perf_counter() - start


def stage_timing(cfg: Config) -> None:
    """Time the two inference routes alone, for one new series and for all cold series.

    Each route runs twice per batch size, and both runs are stored. The first
    run of each route also pays what a process pays once. The second amortized
    run reuses the compiled network and forecast. `fit_panel` still compiles
    its program on every call: a refit of 100 steps measures that fixed cost,
    compilation and the draws from the guide, with almost no optimization.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    dynamics, k = cfg.dynamics[0], cfg.timing_context
    prior = population_prior(posterior, posterior["log_scale"], k=k, dynamics=dynamics)
    model = partial(panel_model, prior=prior)
    estimator = load_estimator(cfg, dynamics, 0)
    context, ahead = cold_windows(study, cfg, k)
    series = context["unique_id"].unique().sort()
    key_forecast, key_refit, key_network = random.split(job_key(cfg, "timing"), 3)
    network_seed = integer_seed(key_network)
    timings = {}
    for size in (1, series.len()):
        chosen = series.head(size).to_list()
        arrays = panel_to_arrays(context.filter(pl.col("unique_id").is_in(chosen)))
        future = panel_to_arrays(ahead["planned"].filter(pl.col("unique_id").is_in(chosen)))
        network, observed = network_inputs(arrays.sales, arrays.inputs, k_max=cfg.k_max)
        inputs = np.concatenate([arrays.inputs, future.inputs], axis=1)
        seconds = {"amortized": [], "svi": []}
        for _ in range(2):
            start = perf_counter()
            theta = sample_posterior(
                estimator, network, observed, num_draws=cfg.forecast_draws, seed=network_seed
            )
            forecast_from_draws(key_forecast, theta, future.inputs)
            seconds["amortized"].append(perf_counter() - start)
            seconds["svi"].append(
                refit_seconds(
                    key_refit,
                    model,
                    arrays,
                    inputs,
                    num_steps=cfg.refit_steps,
                    num_draws=cfg.forecast_draws,
                )
            )
        timings[f"{size}_series"] = {
            "amortized_first": seconds["amortized"][0],
            "amortized": seconds["amortized"][1],
            "svi_first": seconds["svi"][0],
            "svi": seconds["svi"][1],
            "svi_fixed": refit_seconds(
                key_refit, model, arrays, inputs, num_steps=100, num_draws=cfg.forecast_draws
            ),
        }
    write_json(cfg.results / "timings.json", timings)


def refit_job(
    cfg: Config, dynamics: Dynamics | None, k: int, seed: int
) -> tuple[list[pl.DataFrame], dict]:
    """Refit the cold series on their context windows with SVI and forecast them.

    Parameters
    ----------
    cfg
        The configuration of the origin.
    dynamics
        A treatment of the dynamics of the population prior, or ``None`` for
        the base prior with the scale prior of the warm series.
    k
        Number of context days.
    seed
        Index of the repetition.

    Returns
    -------
    frames : list
        The labeled forecasts under each information set.
    fit : dict
        The wall time, the final loss and its change over the last 5% of the
        steps, under the name of the job.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    log_scale = posterior["log_scale"]
    if dynamics is None:
        prior, prior_name, prior_index = panel_base_prior(log_scale), BASE_PRIOR, len(TREATMENTS)
    else:
        prior = population_prior(posterior, log_scale, k=k, dynamics=dynamics)
        prior_name, prior_index = dynamics, TREATMENTS.index(dynamics)
    context, ahead = cold_windows(study, cfg, k)
    arrays = panel_to_arrays(context)
    model = partial(panel_model, prior=prior)
    key_fit, key_forecast = random.split(job_key(cfg, "refit", prior_index, k, seed))
    fit = fit_panel(
        key_fit,
        model,
        arrays.inputs,
        arrays.sales,
        num_steps=cfg.refit_steps,
        num_draws=cfg.forecast_draws,
        batch_size=100,
    )
    frames = []
    for information in INFORMATION:
        future = panel_to_arrays(ahead[information])
        inputs = np.concatenate([arrays.inputs, future.inputs], axis=1)
        draws = np.asarray(
            forecast(
                key_forecast,
                model,
                fit.posterior,
                jnp.asarray(arrays.sales),
                jnp.asarray(inputs),
                batch_size=100,
            )
        )
        frames.append(
            label_forecast(
                quantile_forecast(
                    draws,
                    future.unique_id,
                    future.ds,
                    REFIT_BASE if dynamics is None else REFIT,
                ),
                information=information,
                dynamics=prior_name,
                k=k,
                seed=seed,
            )
        )
    record = {
        "prior": prior_name,
        "k": k,
        "seed": seed,
        "seconds": fit.seconds,
        "final_loss": float(fit.losses[-100:].mean()),
        "loss_change_over_last_5_percent": loss_change(fit.losses),
    }
    return frames, record


def stage_refit(cfg: Config) -> None:
    """Refit the cold series with SVI for every prior, context length and seed."""
    lengths = [*cfg.contexts, cfg.origin]
    jobs: list[tuple[Dynamics | None, int, int]] = [
        (d, k, seed) for d in cfg.dynamics for k in lengths for seed in range(cfg.svi_seeds)
    ]
    jobs += [(None, k, 0) for k in lengths]
    results = Parallel(n_jobs=JAX_WORKERS)(
        delayed(refit_job)(cfg, dynamics, k, seed) for dynamics, k, seed in jobs
    )
    write_forecasts(cfg, "refit", [frame for frames, _ in results for frame in frames])
    pl.DataFrame([record for _, record in results]).write_parquet(cfg.results / "refits.parquet")


def warm_history(study: Study) -> pl.DataFrame:
    """Return the warm series up to the forecast origin."""
    return study.panel.filter(pl.col("split") == "warm", pl.col("ds") < study.origin)


def stage_nixtla(cfg: Config) -> None:
    """Forecast with the local Nixtla models and the no-history population reference."""
    study = load_study(cfg)
    frames = []
    for k in (0, *cfg.contexts, cfg.origin):
        context, ahead = cold_windows(study, cfg, k)
        common = {"dynamics": "none", "k": k, "seed": 0}
        if k == 0:
            forecasts = population_quantiles(warm_history(study), ahead["realized"])
        else:
            forecasts = statsforecast_quantiles(context, cfg.horizon)
        frames += [
            label_forecast(forecasts, information=information, **common)
            for information in INFORMATION
        ]
    write_forecasts(cfg, "nixtla", frames)


def lightgbm_job(
    warm: pl.DataFrame,
    warm_ahead: pl.DataFrame,
    context: pl.DataFrame,
    ahead: pl.DataFrame,
    k: int,
    information: Information,
) -> tuple[pl.DataFrame, float | None]:
    """Fit LightGBM for one context length and information set and forecast the cold series.

    Parameters
    ----------
    warm, warm_ahead
        The warm series before the origin and the inputs of their forecast days.
    context, ahead
        The context windows of the cold series and the inputs of their forecast days.
    k
        Number of context days.
    information
        The information set of ``warm_ahead`` and ``ahead``.

    Returns
    -------
    forecasts : polars.DataFrame
        The quantile forecasts of the cold series.
    crossed : float or None
        The share of forecast rows whose quantiles cross before they are
        sorted. ``None`` when there is no model (``k = 0``).
    """
    model = fit_lightgbm(warm, warm_ahead, k=k, information=information)
    forecasts = lightgbm_quantiles(model, context, ahead)
    crossed = None if model is None else lightgbm_crossed_share(model, context, ahead)
    return forecasts, crossed


def stage_lightgbm(cfg: Config) -> None:
    """Forecast with the pooled LightGBM models. Run in its own process.

    One model is fitted per context length and information set. There is no
    forecast without history, which mlforecast cannot give, and none from the
    full history: the sales features end at 28 days, so that forecast would
    repeat the one from 28 days. Two things are stored per fit. The share of
    forecast rows whose quantiles cross before they are sorted. And how much
    the fit trains on: the days per warm series that keep a training row
    (mlforecast drops the first ``min(k, 7)`` days, which lack a lag), and
    how many of them have the full window of the rolling mean of
    ``min(k, 28)`` days that every served row has. The fits are independent and
    run in `LIGHTGBM_WORKERS` processes.
    """
    study = load_study(cfg)
    warm, warm_ahead = warm_history(study), warm_inputs_ahead(study, cfg)
    jobs = list(product(cfg.contexts, INFORMATION))
    windows = {k: cold_windows(study, cfg, k) for k in cfg.contexts}
    results = Parallel(n_jobs=LIGHTGBM_WORKERS)(
        delayed(lightgbm_job)(
            warm,
            warm_ahead[information],
            windows[k][0],
            windows[k][1][information],
            k,
            information,
        )
        for k, information in jobs
    )
    frames = []
    crossed: dict[str, dict[str, float]] = {information: {} for information in INFORMATION}
    for (k, information), (forecasts, share) in zip(jobs, results, strict=True):
        frames.append(
            label_forecast(forecasts, information=information, dynamics="none", k=k, seed=0)
        )
        if share is not None:
            crossed[information][str(k)] = share
    write_forecasts(cfg, "lightgbm", frames)
    write_json(
        cfg.results / "lightgbm.json",
        {
            "share_of_rows_with_crossed_quantiles": crossed,
            "training_days_per_series": {
                str(k): cfg.origin - min(k, MAX_LAG) for k in cfg.contexts
            },
            "training_days_with_a_full_rolling_window": {
                str(k): cfg.origin - min(k, MAX_ROLLING_WINDOW) for k in cfg.contexts
            },
        },
    )


def stage_chronos(cfg: Config) -> None:
    """Forecast with Chronos-2. Run in its own process.

    The cross-learning variant is stored twice: with the last inputs of the
    warm series repeated over the horizon, and with their inputs of the
    forecast days. The share of cells in which the two differ is stored.
    """
    study = load_study(cfg)
    pipeline = load_chronos()
    warm, warm_ahead = warm_history(study), warm_inputs_ahead(study, cfg)
    predict = partial(chronos_quantiles, pipeline=pipeline, batch_size=cfg.chronos_batch_size)
    frames = []
    for k in (*cfg.contexts, cfg.origin):
        context, ahead = cold_windows(study, cfg, k)
        common = {"dynamics": "none", "k": k, "seed": 0}
        plain = predict(context, ahead["realized"], covariates=False)
        for information in INFORMATION:
            inputs = ahead[information]
            variants = [
                plain,
                predict(context, inputs, covariates=True),
                predict(context, inputs, covariates=True, train=warm),
                predict(
                    context,
                    inputs,
                    covariates=True,
                    train=warm,
                    train_ahead=warm_ahead[information],
                ),
            ]
            frames += [
                label_forecast(variant, information=information, **common) for variant in variants
            ]
    write_forecasts(cfg, "chronos", frames)
    write_json(
        cfg.results / "chronos.json",
        {
            "model": ChronosLocation.REPO_ID,
            "revision": ChronosLocation.REVISION,
            "device": str(pipeline.model.device),
            "batch_size": cfg.chronos_batch_size,
            "share_of_warm_cells_where_the_repeated_input_differs": {
                information: repeated_input_mismatch(warm, warm_ahead[information])
                for information in INFORMATION
            },
        },
    )


def counterfactual_scenarios(ahead: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Return the inputs of the forecast days under the plan and at full availability.

    Only the availability differs between the two: the promotions, the
    discount and the calendar of the forecast days stay.
    """
    plan = ahead["planned"]
    return {"plan": plan, FULL_AVAILABILITY: plan.with_columns(pl.lit(1.0).alias("availability"))}


def check_scored(
    cfg: Config, name: str, forecast: pl.DataFrame, *, information: str, dynamics: str, k: int
) -> None:
    """Check that a forecast is the one the study stored and scored for the same run.

    The quantiles may differ by `SCORED_TOLERANCE`. On a GPU the same forecast,
    computed in two processes, differs in its last digits: the rehearsal on
    Modal saw a relative difference of 2e-5 in one cell of 10,640. Another
    seed, context or model moves a quantile by a percent or more.

    Parameters
    ----------
    cfg
        The configuration of the origin.
    name
        The forecast file of the stage that stored the run (`STAGE_FORECASTS`).
    forecast
        A forecast of one method in the `src.schemas.ForecastSchema` layout.
    information, dynamics, k
        The run, with the first seed.

    Raises
    ------
    RuntimeError
        If the stored run has other series or days, or quantiles that differ by
        more than `SCORED_TOLERANCE`.
    """
    method = forecast["method"][0]
    stored = (
        pl.read_parquet(cfg.outputs / "forecasts" / f"{name}.parquet")
        .filter(
            pl.col("method") == method,
            pl.col("information") == information,
            pl.col("dynamics") == dynamics,
            pl.col("k") == k,
            pl.col("seed") == 0,
        )
        .sort("unique_id", "ds")
    )
    forecast = forecast.sort("unique_id", "ds")
    keys = ["unique_id", "ds"]
    if not forecast.select(keys).equals(stored.select(keys)) or not np.allclose(
        forecast.select(QUANTILE_COLUMNS).to_numpy(),
        stored.select(QUANTILE_COLUMNS).to_numpy(),
        rtol=SCORED_TOLERANCE,
        atol=SCORED_TOLERANCE,
    ):
        msg = f"the {information} forecast of {method} at k = {k} is not the one the study scored"
        raise RuntimeError(msg)


def counterfactual_rows(
    forecast: pl.DataFrame, scenario: str, ahead: pl.DataFrame
) -> pl.DataFrame:
    """Reduce a forecast to the columns the notebook reads, with its scenario and availability.

    ``mean`` is the mean of the 19 quantiles, which stands in for the mean of
    the forecast.
    """
    return (
        ForecastSchema.validate(forecast)
        .join(ahead.select("unique_id", "ds", "availability"), on=["unique_id", "ds"])
        .select(
            "method",
            pl.lit(scenario).alias("scenario"),
            "unique_id",
            "ds",
            "availability",
            pl.mean_horizontal(QUANTILE_COLUMNS).alias("mean"),
            "q05",
            "q50",
            "q95",
        )
        .sort("unique_id", "ds")
    )


def stage_counterfactual(cfg: Config) -> None:
    """Forecast the cold series under the plan and at full availability: the network and LightGBM.

    A counterfactual forecast changes the availability of the forecast days
    and nothing else, and one model with one set of random numbers serves both
    scenarios. The context is the longest one. The network is the first one of
    the reported treatment, with the keys of `stage_amortized`, so its forecast
    under the plan is the scored one. LightGBM is the model trained on the
    recorded availability (``"realized"``): the one that reads the
    availability of each forecast day. Both are checked against the stored
    forecasts first. Both are also stored under the recorded availability,
    which is their scored forecast under realized availability: the notebook
    draws it next to the forecast at full availability. Run in its own
    process.

    The sales and the availability of every cold series over the context and
    the forecast days go to ``cold_series.parquet``: the notebook draws the
    six series whose recorded availability has the highest standard deviation
    over the forecast days.
    """
    study = load_study(cfg)
    dynamics, k = cfg.dynamics[0], max(cfg.contexts)
    context, ahead = cold_windows(study, cfg, k)
    arrays = panel_to_arrays(context)
    network, observed = network_inputs(arrays.sales, arrays.inputs, k_max=cfg.k_max)
    key_network, key = network_keys(cfg, dynamics, 0, k)
    theta = sample_posterior(
        load_estimator(cfg, dynamics, 0),
        network,
        observed,
        num_draws=cfg.forecast_draws,
        seed=integer_seed(key_network),
    )
    warm_ahead = warm_inputs_ahead(study, cfg)["realized"]
    model = fit_lightgbm(warm_history(study), warm_ahead, k=k, information="realized")
    realized = lightgbm_quantiles(model, context, ahead["realized"])
    check_scored(cfg, "lightgbm", realized, information="realized", dynamics="none", k=k)
    frames = []
    for scenario, inputs in counterfactual_scenarios(ahead).items():
        future = panel_to_arrays(inputs)
        draws = forecast_from_draws(key, theta, future.inputs)
        forecast = quantile_forecast(draws, future.unique_id, future.ds, "amortized")
        if scenario == "plan":
            check_scored(cfg, "amortized", forecast, information="planned", dynamics=dynamics, k=k)
        frames += [
            counterfactual_rows(forecast, scenario, inputs),
            counterfactual_rows(lightgbm_quantiles(model, context, inputs), scenario, inputs),
        ]
    recorded = panel_to_arrays(ahead["realized"])
    forecast = quantile_forecast(
        forecast_from_draws(key, theta, recorded.inputs),
        recorded.unique_id,
        recorded.ds,
        "amortized",
    )
    check_scored(cfg, "amortized", forecast, information="realized", dynamics=dynamics, k=k)
    frames.append(counterfactual_rows(forecast, RECORDED_AVAILABILITY, ahead["realized"]))
    frames.append(counterfactual_rows(realized, RECORDED_AVAILABILITY, ahead["realized"]))
    pl.concat(frames).write_parquet(cfg.results / "counterfactual.parquet")
    cold = study.panel.filter(pl.col("split") == "cold")
    pl.concat([context, forecast_window(cold, study.origin, cfg.horizon)]).select(
        "unique_id", "ds", "y", "availability"
    ).sort("unique_id", "ds").write_parquet(cfg.results / "cold_series.parquet")


def stage_counterfactual_chronos(cfg: Config) -> None:
    """Forecast the cold series with Chronos-2: the plan, full and recorded availability.

    The version with covariates and cross-learning whose warm series repeat
    their last inputs (`Method.CHRONOS_REPEATED`), at the longest context. The
    availability of every cold series changes at once, so with cross-learning
    the forecast of a series can also move with the other cold series of its
    batch. The forecasts under the plan and under the recorded availability
    are checked against the stored ones: they are the scored forecasts under
    planned and under realized availability. Run in its own process.
    """
    study = load_study(cfg)
    pipeline = load_chronos()
    k = max(cfg.contexts)
    context, ahead = cold_windows(study, cfg, k)
    warm = warm_history(study)
    scored = {"plan": "planned", RECORDED_AVAILABILITY: "realized"}
    scenarios = counterfactual_scenarios(ahead) | {RECORDED_AVAILABILITY: ahead["realized"]}
    frames = []
    for scenario, inputs in scenarios.items():
        forecast = chronos_quantiles(
            context,
            inputs,
            pipeline=pipeline,
            covariates=True,
            train=warm,
            batch_size=cfg.chronos_batch_size,
        )
        if scenario in scored:
            check_scored(
                cfg, "chronos", forecast, information=scored[scenario], dynamics="none", k=k
            )
        frames.append(counterfactual_rows(forecast, scenario, inputs))
    pl.concat(frames).write_parquet(cfg.results / "counterfactual_chronos.parquet")


RUN = ["information", "dynamics", "method", "k", "seed"]
"""The columns that identify one forecast run."""


def stage_score(cfg: Config) -> None:
    """Score every stored forecast and write the tables the notebook loads.

    ``config.json``, which names the commit of the tables, is removed first and
    written last: a run that stops halfway leaves tables without it.
    """
    seconds = stage_seconds(cfg)
    (cfg.results / "config.json").unlink(missing_ok=True)
    study = load_study(cfg)
    actuals = forecast_window(study.panel, study.origin, cfg.horizon).filter(
        pl.col("split") == "cold"
    )
    forecasts = pl.concat(
        [
            pl.read_parquet(cfg.outputs / "forecasts" / f"{name}.parquet")
            for name in sorted(STAGE_FORECASTS.values())
        ],
        how="diagonal_relaxed",
    )
    names = [c for c in RUN if c != "method"]
    scored = []
    for run, frame in forecasts.group_by(names):
        scores = score_forecasts(frame.select(list(ForecastSchema.to_schema().columns)), actuals)
        scored.append(
            scores.with_columns([pl.lit(v).alias(n) for n, v in zip(names, run, strict=True)])
        )
    day = (pl.col("ds") - study.origin).dt.total_days()
    stratum = (
        pl.when(pl.col("availability") >= 0.9)
        .then(pl.lit("in stock"))
        .when(pl.col("availability") >= 0.5)
        .then(pl.lit("partial"))
        .otherwise(pl.lit("below half"))
    )
    cells = (
        pl.concat(scored)
        .join(
            actuals.select("unique_id", "ds", "product_id", "availability"),
            on=["unique_id", "ds"],
        )
        .with_columns(horizon_tercile(day).alias("tercile"), stratum.alias("stratum"))
        .sort([*RUN, "unique_id", "ds"])
    )

    by_series = [*RUN, "unique_id", "product_id"]
    series = cells.group_by(by_series, maintain_order=True).agg(
        pl.col("crps").mean(), pl.col("covered").mean().alias("coverage")
    )
    series.write_parquet(cfg.results / "scores_series.parquet")
    by_tercile = [*RUN, "tercile", "stratum", "pit", "pit_ties"]
    cells.group_by(by_tercile).agg(
        pl.len().alias("cells"),
        pl.col("crps").sum().alias("crps_sum"),
        pl.col("covered").sum().alias("covered"),
    ).sort(by_tercile).write_parquet(cfg.results / "scores_horizon.parquet")
    by_tail = [*RUN, "tercile", "stratum", "lower_at_zero"]
    cells.group_by(by_tail).agg(
        pl.len().alias("cells"),
        pl.col("covered").sum().alias("covered"),
        pl.col("below").sum().alias("below"),
        pl.col("above").sum().alias("above"),
        pl.col("zero_width").sum().alias("zero_width"),
    ).sort(by_tail).write_parquet(cfg.results / "scores_tails.parquet")

    primary = cfg.dynamics[0]
    mean_over_seeds = (
        series.filter(pl.col("dynamics").is_in([primary, "none", BASE_PRIOR]))
        .group_by(["information", "method", "k", "unique_id", "product_id"], maintain_order=True)
        .agg(pl.col("crps").mean())
    )
    comparisons = []
    for information in INFORMATION:
        scores = mean_over_seeds.filter(pl.col("information") == information)
        subsets = {ALL_CONTEXTS: scores.filter(pl.col("k").is_in(cfg.contexts))} | {
            str(k): scores.filter(pl.col("k") == k) for k in cfg.contexts
        }
        for subset, frame in subsets.items():
            pairs = [
                ("amortized", other) for other in sorted(set(frame["method"]) - {"amortized"})
            ]
            pairs.append((REFIT, REFIT_BASE))
            for (method, reference), cluster in product(pairs, ("unique_id", "product_id")):
                lengths = {
                    name: frame.filter(pl.col("method") == name)["k"].n_unique()
                    for name in (method, reference)
                }
                if lengths[reference] < lengths[method] or frame[cluster].n_unique() < 2:
                    continue
                comparison = paired_bootstrap(
                    frame,
                    method,
                    reference,
                    keys=("unique_id", "k"),
                    cluster=cluster,
                    n_resamples=cfg.bootstrap_resamples,
                )
                comparisons.append(
                    {
                        "information": information,
                        "k": subset,
                        "method": method,
                        "reference": reference,
                        "cluster": cluster,
                        "difference": comparison.difference,
                        "low": comparison.low,
                        "high": comparison.high,
                        "reference_score": comparison.reference,
                        "verdict": comparison_verdict(comparison),
                    }
                )
    pl.DataFrame(comparisons).write_parquet(cfg.results / "comparisons.parquet")

    examples = study.panel.filter(pl.col("split") == "cold")["unique_id"].unique().sort().head(6)
    forecasts.filter(
        pl.col("unique_id").is_in(examples.to_list()),
        pl.col("information") == "planned",
        pl.col("dynamics").is_in([primary, "none"]),
        pl.col("k").is_in(cfg.contexts),
        pl.col("seed") == 0,
    ).write_parquet(cfg.results / "forecast_examples.parquet")
    study.panel.filter(pl.col("unique_id").is_in(examples.to_list())).write_parquet(
        cfg.results / "example_series.parquet"
    )
    write_json(cfg.results / "config.json", stage_provenance(cfg) | {"stage_seconds": seconds})


STAGES = {
    "panel": stage_panel,
    "warm": stage_warm,
    "recovery": stage_recovery,
    "train": stage_train,
    "checks": stage_checks,
    "amortized": stage_amortized,
    "refit": stage_refit,
    "timing": stage_timing,
    "nixtla": stage_nixtla,
    "lightgbm": stage_lightgbm,
    "chronos": stage_chronos,
    "counterfactual": stage_counterfactual,
    "counterfactual_chronos": stage_counterfactual_chronos,
    "score": stage_score,
}

REQUIRES: dict[str, tuple[str, ...]] = {
    "panel": (),
    "warm": ("panel",),
    "recovery": ("panel", "warm"),
    "train": ("panel", "warm"),
    "checks": ("panel", "warm", "train"),
    "amortized": ("panel", "warm", "train"),
    "refit": ("panel", "warm"),
    "timing": ("panel", "warm", "train"),
    "nixtla": ("panel",),
    "lightgbm": ("panel",),
    "chronos": ("panel",),
    "counterfactual": ("panel", "train", "amortized", "lightgbm"),
    "counterfactual_chronos": ("panel", "chronos"),
    "score": tuple(stage for stage in STAGES if stage != "score"),
}
"""The stages whose files each stage reads.

A stage can run as soon as these have passed, so two stages that do not read
from each other can run at once (``scripts/modal_run.py``). ``make study`` runs
the stages in the order of `STAGES`, which puts every stage after those it
reads from.
"""


def run_stage(cfg: Config, stage: str, *, force: bool = False) -> None:
    """Run one stage, record where it came from and add the run to the log of the origin.

    The record (commit, configuration, seconds) goes to ``outputs/``, where
    ``score`` checks it. The log line goes to ``runs.jsonl`` in the results
    folder of the origin, which is committed: it tells how often each stage of
    an origin ran, when, and at which commit. On Modal the stages of an origin
    run in several containers, which cannot write one file at once: there the
    launcher names a file per stage in ``STAGE_LOG``, the line goes to that
    file, and the launcher writes the log from these files.

    Parameters
    ----------
    cfg
        The configuration of the origin.
    stage
        Name of the stage.
    force
        Run a stage that the log of the origin already holds. The development
        origin does not need it, except for the ``top_1k`` panel, whose
        tables are those of version 1.

    Raises
    ------
    RuntimeError
        If the stage is already in the log of an origin that is not the
        development origin, or of the ``top_1k`` panel, and ``force`` is not
        set: the stage is not run. Or if the code changed while the stage
        ran: the run is not recorded.
    """
    runs_once = not cfg.development or cfg.panel == "top_1k"
    if runs_once and not force and any(run["stage"] == stage for run in run_log(cfg)):
        msg = (
            f"the stage {stage} of origin {cfg.origin} is already in "
            f"{cfg.results / 'runs.jsonl'}: here a stage runs once. "
            "Run it again with --force, which the log will record."
        )
        raise RuntimeError(msg)
    cfg.results.mkdir(parents=True, exist_ok=True)
    record = stage_provenance(cfg)
    start = perf_counter()
    STAGES[stage](cfg)
    seconds = perf_counter() - start
    if current_commit() != record["commit"]:
        msg = f"the code changed while the stage {stage} ran: run it again"
        raise RuntimeError(msg)
    write_json(cfg.outputs / "stages" / f"{stage}.json", record | {"seconds": seconds})
    line = {
        "stage": stage,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": record["commit"],
        "seconds": round(seconds, 1),
        "forced": force,
    }
    with Path(os.environ.get("STAGE_LOG") or cfg.results / "runs.jsonl").open("a") as log:
        log.write(json.dumps(line) + "\n")


def main() -> None:
    """Parse the command line and run one stage."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--origin", type=int, choices=CONFIGS, required=True)
    parser.add_argument(
        "--force",
        action="store_true",
        help="run a stage again at an origin that is not the development origin",
    )
    parser.add_argument(
        "--panel",
        choices=PANELS,
        default="top_1k",
        help="the panel, which sets the sizes and the folders (default: %(default)s)",
    )
    arguments = parser.parse_args()
    run_stage(
        config_for(arguments.origin, arguments.panel), arguments.stage, force=arguments.force
    )


if __name__ == "__main__":
    main()
