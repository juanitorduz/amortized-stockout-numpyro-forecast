"""Run one stage of the cold-start study for one forecast origin.

```bash
uv run python scripts/run.py <stage> --origin 62
```

The stages, in order: ``panel``, ``warm``, ``recovery``, ``train``, ``checks``,
``amortized``, ``refit``, ``timing``, ``nixtla``, ``lightgbm``, ``chronos``,
``score``.
Large artifacts go to ``outputs/origin_<n>/`` (not committed); the tables the
notebook loads go to ``results/origin_<n>/``.

The study has two origins. Every design choice is made at the development
origin (day 62). The final origin (day 76) is run once with the frozen
`Config`. ``lightgbm`` and ``chronos`` must run in separate processes: on macOS
LightGBM and torch load two OpenMP runtimes and crash each other.

Every stage records the commit and the configuration it ran with. ``score``
refuses to write the tables if the stages disagree.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from functools import partial, reduce
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import bayesflow as bf
import jax.numpy as jnp
import keras
import numpy as np
import polars as pl
from jax import random
from jaxtyping import Array
from joblib import Parallel, delayed
from numpyro_forecast import eval_crps, forecast

from src.amortizer import (
    TARGETS,
    build_workflow,
    demand_level,
    forecast_from_draws,
    network_inputs,
    sample_posterior,
    simulate_training_set,
    simulate_windows,
    train,
)
from src.benchmarks import (
    CHRONOS_MODEL,
    CHRONOS_REVISION,
    chronos_quantiles,
    fit_lightgbm,
    lightgbm_quantiles,
    load_chronos,
    population_quantiles,
    statsforecast_quantiles,
)
from src.data import (
    FORECAST_SCHEMA,
    PanelArrays,
    build_panel,
    context_window,
    forecast_window,
    inputs_ahead,
    load_raw,
    to_arrays,
)
from src.evaluation import paired_bootstrap, quantile_forecast, score_forecasts, verdict
from src.inference import Dynamics, fit_panel, population_draws, population_prior
from src.model import Prior, base_prior, end_of_window, panel_model, simulate, unpack

INFORMATION = ("planned", "realized")
"""The two information sets about the availability of the forecast days."""

BASE_PRIOR = "base prior"
"""Value of the ``dynamics`` column for the SVI refit under the base prior."""

ALL_CONTEXTS = "all"
"""Value of the ``k`` column of a comparison pooled over the context lengths."""

JAX_WORKERS = 3
"""Parallel JAX processes: one JAX program uses about four of the fourteen cores."""


@dataclass(frozen=True)
class Config:
    """The settings of one origin. Frozen in a commit before the final origin is run."""

    origin: int
    dynamics: tuple[Dynamics, ...]
    network_seeds: int
    svi_seeds: int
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
    bootstrap_resamples: int = 10_000

    @property
    def outputs(self) -> Path:
        """Directory of the large artifacts of this origin."""
        return Path("outputs") / f"origin_{self.origin}"

    @property
    def results(self) -> Path:
        """Directory of the tables the notebook loads."""
        return Path("results") / f"origin_{self.origin}"


TREATMENTS: tuple[Dynamics, ...] = ("fitted", "base")
"""The two treatments of the dynamics coordinates of the population prior."""

CONFIGS = {
    62: Config(origin=62, dynamics=("base", "fitted"), network_seeds=2, svi_seeds=1),
    76: Config(origin=76, dynamics=("base",), network_seeds=5, svi_seeds=3),
}
"""The settings of the development and of the final origin.

The development origin ran both treatments of the dynamics. The base treatment
scored better on the primary endpoint. Its coverage by third of the horizon,
pooled over the context lengths, was 95%, 93% and 93%, where the fitted
treatment fell from 91% to 74%. It is the first, reported one, and the only
one of the final origin.
"""


class Study(NamedTuple):
    """The panel of one origin, cut the ways the stages need it."""

    panel: pl.DataFrame
    origin: date
    warm: PanelArrays
    warm_ahead: PanelArrays
    scale: np.ndarray
    default_availability: float


def load_study(cfg: Config) -> Study:
    """Load the stored panel and derive the warm arrays of the training window."""
    panel = pl.read_parquet(cfg.outputs / "panel.parquet")
    origin = panel.select(pl.col("ds").min()).item() + timedelta(days=cfg.origin)
    warm = panel.filter(pl.col("split") == "warm")
    train = warm.filter(pl.col("ds") < origin)
    arrays = to_arrays(train)
    last_week = context_window(warm, origin, 7)
    return Study(
        panel=panel,
        origin=origin,
        warm=arrays,
        warm_ahead=to_arrays(forecast_window(warm, origin, cfg.horizon)),
        scale=arrays.sales.mean(axis=0),
        default_availability=float(last_week["availability"].to_numpy().mean()),
    )


def stream(cfg: Config, stage: str, *job: int) -> Array:
    """Return the random key of one job of a stage.

    Parameters
    ----------
    cfg
        The configuration. Its ``split_seed`` seeds every key.
    stage
        Name of the stage.
    job
        The integers that identify the job within the stage.

    Returns
    -------
    Array
        A key that no other job of the study uses.
    """
    return reduce(
        random.fold_in, (list(STAGES).index(stage), *job), random.PRNGKey(cfg.split_seed)
    )


def write_json(path: Path, content: dict) -> None:
    """Write a small JSON table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def git(*arguments: str) -> str:
    """Run a git command in the repository and return its output."""
    return subprocess.run(  # noqa: S603
        ["git", *arguments],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def current_commit() -> str:
    """Return the last commit that changed the code, marked when the code differs from it.

    The code is the package, the scripts and the locked dependencies. A commit
    that changes only tests, the notebook or the documentation leaves it as is.
    """
    code = ("src", "scripts", "pyproject.toml", "uv.lock")
    changed = git("status", "--porcelain", "--untracked-files=no", "--", *code)
    return git("log", "-1", "--format=%H", "--", *code) + ("-dirty" if changed else "")


def provenance(cfg: Config) -> dict:
    """Return the configuration and the commit a stage runs with, as JSON stores them."""
    return json.loads(json.dumps(asdict(cfg))) | {"commit": current_commit()}


def stage_seconds(cfg: Config) -> dict[str, float]:
    """Return the run time of the recorded stages, after checking where they come from.

    Parameters
    ----------
    cfg
        The configuration of the origin.

    Returns
    -------
    dict
        Seconds of every stage that `main()` recorded, ``score`` excluded.

    Raises
    ------
    RuntimeError
        If a stage ran at another commit or with another configuration than
        the current ones.
    """
    expected = provenance(cfg)
    paths = sorted((cfg.outputs / "stages").glob("*.json"))
    records = {path.stem: json.loads(path.read_text()) for path in paths if path.stem != "score"}
    stale = [
        name
        for name, record in records.items()
        if {key: record.get(key) for key in expected} != expected
    ]
    if stale:
        msg = f"the stages {stale} ran at another commit or configuration: run them again"
        raise RuntimeError(msg)
    return {name: record["seconds"] for name, record in records.items()}


def loss_change(losses: np.ndarray) -> float:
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


def label(frame: pl.DataFrame, **columns: str | int) -> pl.DataFrame:
    """Validate a forecast frame and add the columns that identify its run."""
    frame = FORECAST_SCHEMA.validate(frame)
    return frame.with_columns([pl.lit(value).alias(name) for name, value in columns.items()])


def write_forecasts(cfg: Config, name: str, frames: list[pl.DataFrame]) -> None:
    """Store the forecasts of one stage."""
    path = cfg.outputs / "forecasts" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(frames, how="diagonal_relaxed").write_parquet(path)


def load_warm_fit(cfg: Config) -> dict[str, np.ndarray]:
    """Load the stored draws of the warm fit."""
    with np.load(cfg.outputs / "warm_fit.npz") as stored:
        return {name: stored[name] for name in stored.files}


def panel_base_prior(log_scale: np.ndarray) -> Prior:
    """Return the base prior with the Normal fitted to the log scales of the warm series."""
    return base_prior(log_scale=(float(log_scale.mean()), float(log_scale.std())))


def stage_panel(cfg: Config) -> None:
    """Build and store the panel, and a summary of it."""
    panel = build_panel(
        load_raw(),
        n_series=cfg.n_series,
        t_train=cfg.origin,
        n_cold=cfg.n_cold,
        seed=cfg.split_seed,
    )
    cfg.outputs.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(cfg.outputs / "panel.parquet")
    study = load_study(cfg)
    train = panel.filter(pl.col("ds") < study.origin)
    products = panel.group_by("product_id").agg(pl.col("unique_id").n_unique().alias("series"))
    top_five = products.sort("series", descending=True).head(5)["series"].sum()
    write_json(
        cfg.results / "panel.json",
        {
            "series": panel["unique_id"].n_unique(),
            "warm": panel.filter(pl.col("split") == "warm")["unique_id"].n_unique(),
            "cold": panel.filter(pl.col("split") == "cold")["unique_id"].n_unique(),
            "stores": panel["store_id"].n_unique(),
            "products": panel["product_id"].n_unique(),
            "share_of_series_in_top_five_products": top_five / panel["unique_id"].n_unique(),
            "first_day": str(panel["ds"].min()),
            "origin": str(study.origin),
            "last_day": str(panel["ds"].max()),
            "share_zero_sales_days": float((train["y"].to_numpy() == 0).mean()),
            "share_days_availability_below_half": float(
                (train["availability"].to_numpy() < 0.5).mean()
            ),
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
    model = partial(panel_model, prior=base_prior(), scale=study.scale)
    key_fit, key_forecast = random.split(stream(cfg, "warm"))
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
            statsforecast_quantiles(warm_history(study), cfg.horizon),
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
    key_simulate, key_fit = random.split(stream(cfg, "recovery", TREATMENTS.index(truth)))
    draw = simulate(key_simulate, study.warm.inputs, prior=truth_prior)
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
    true = unpack(jnp.asarray(u_true[:, 1:]), scale=scale)
    draws = fit.posterior["u"]
    fitted = unpack(jnp.asarray(draws), scale=np.broadcast_to(scale, draws.shape[:2]))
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
    workflow = build_workflow(seed=seed)
    start = perf_counter()
    history = train(workflow, training, held_out, epochs=cfg.epochs, batch_size=cfg.batch_size)
    seconds = perf_counter() - start
    workflow.estimator.save(cfg.outputs / f"estimator_{dynamics}_{seed}.keras")
    return {"dynamics": dynamics, "seed": seed, "seconds": seconds} | history


def stage_train(cfg: Config) -> None:
    """Simulate the training sets and train the networks.

    The first network is trained alone, so its wall time is free of contention
    and is the one the cost comparison uses. The others share the machine,
    `JAX_WORKERS` at a time. The simulation time includes compilation.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    summary = {}
    for dynamics in cfg.dynamics:
        priors = {
            k: population_prior(posterior, posterior["log_scale"], k=k, dynamics=dynamics)
            for k in range(1, cfg.k_max + 1)
        }
        key_train, key_val = random.split(stream(cfg, "train", TREATMENTS.index(dynamics)))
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
    summary[first[0]]["training_seconds_alone"] = histories[0]["seconds"]
    write_json(cfg.results / "training.json", summary)


def load_estimator(cfg: Config, dynamics: Dynamics, seed: int) -> bf.BasicEstimator:
    """Load a trained network."""
    return keras.saving.load_model(cfg.outputs / f"estimator_{dynamics}_{seed}.keras")


def simulated_actuals(future: np.ndarray, ids: list[str], days: list[date]) -> pl.DataFrame:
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


def check_job(cfg: Config, dynamics: Dynamics, k: int) -> dict[str, pl.DataFrame]:
    """Check the network of seed 0 on simulated series of known truth and on the real contexts.

    The amortized posterior and the SVI refit are compared on series simulated
    from the prior. The same simulated contexts, in sets of the size of the
    cold set, give the distances in summary space that the simulator produces
    by itself; the distance of the real contexts is read against them.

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
        The result tables ``simulated_predictive``, ``simulated_calibration``
        and ``summary_space``, by name.
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    prior = population_prior(posterior, posterior["log_scale"], k=k, dynamics=dynamics)
    keys = random.split(stream(cfg, "checks", TREATMENTS.index(dynamics), k), 5)
    series = np.asarray(
        random.choice(keys[0], study.warm.inputs.shape[-1], (cfg.check_simulations,))
    )
    context_inputs = study.warm.inputs[:, cfg.origin - k :][:, :, series]
    inputs = np.concatenate([context_inputs, study.warm_ahead.inputs[:, :, series]], axis=1)
    windows = simulate_windows(keys[1], inputs, prior=prior, k=k)
    ids = [f"simulated_{i}" for i in range(cfg.check_simulations)]
    days = study.warm_ahead.ds
    actuals = simulated_actuals(windows.future, ids, days)

    context, observed = network_inputs(windows.sales, context_inputs, k_max=cfg.k_max)
    estimator = load_estimator(cfg, dynamics, 0)
    theta = sample_posterior(estimator, context, observed, num_draws=cfg.posterior_draws, seed=k)
    amortized = forecast_from_draws(keys[2], theta, inputs[:, k:])

    model = partial(panel_model, prior=prior)
    fit = fit_panel(
        keys[3],
        model,
        context_inputs,
        windows.sales,
        num_steps=cfg.refit_steps,
        num_draws=cfg.posterior_draws,
    )
    refit = np.asarray(
        forecast(keys[4], model, fit.posterior, jnp.asarray(windows.sales), jnp.asarray(inputs))
    )
    theta_refit = end_of_window(fit.posterior["u"], fit.posterior["level"], fit.posterior["slope"])

    forecasts = pl.concat(
        [
            quantile_forecast(amortized, ids, days, "amortized"),
            quantile_forecast(refit, ids, days, "svi"),
        ]
    )
    predictive = summarize_predictive(
        score_forecasts(forecasts, actuals), study.origin, dynamics=dynamics, k=k
    )

    names = [*TARGETS, "demand_level"]
    true = np.concatenate([windows.theta, demand_level(windows.theta)[:, None]], axis=-1)
    estimates = {
        "amortized": np.concatenate([theta, demand_level(theta)[..., None]], axis=-1),
        "svi": np.concatenate(
            [theta_refit, demand_level(theta_refit)[..., None]], axis=-1
        ).swapaxes(0, 1),
    }
    rows = []
    for method, draws in estimates.items():
        error = bf.diagnostics.metrics.calibration_error(draws, true, variable_names=names)
        contraction = bf.diagnostics.metrics.posterior_contraction(
            draws, true, variable_names=names
        )
        low, high = np.quantile(draws, [0.05, 0.95], axis=1)
        rows.append(
            pl.DataFrame(
                {
                    "dynamics": dynamics,
                    "k": k,
                    "method": method,
                    "variable": names,
                    "calibration_error": np.asarray(error["values"], dtype=np.float64),
                    "contraction": np.asarray(contraction["values"], dtype=np.float64),
                    "coverage_90": ((true >= low) & (true <= high)).mean(axis=0),
                }
            )
        )

    with np.load(cfg.outputs / f"simulations_{dynamics}.npz") as stored:
        same_k = stored["val_k"] == k
        reference = {name: stored[f"val_{name}"][same_k] for name in ("context", "observed")}
    real = to_arrays(cold_windows(study, cfg, k)[0])
    real_context, real_observed = network_inputs(real.sales, real.inputs, k_max=cfg.k_max)
    sets = [{"context": real_context, "observed": real_observed}]
    sets += [
        {
            "context": context[start : start + cfg.n_cold],
            "observed": observed[start : start + cfg.n_cold],
        }
        for start in range(0, cfg.check_simulations - cfg.n_cold + 1, cfg.n_cold)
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
    """
    study = load_study(cfg)
    posterior = load_warm_fit(cfg)
    log_scale = posterior["log_scale"]
    frames = []
    for dynamics in cfg.dynamics:
        keys = random.split(stream(cfg, "amortized", TREATMENTS.index(dynamics)), 4)
        prior = population_prior(posterior, log_scale, k=0, dynamics=dynamics)
        pooled = population_draws(
            keys[0],
            posterior,
            log_scale,
            k=0,
            dynamics=dynamics,
            num_draws=cfg.forecast_draws,
            num_series=cfg.n_cold,
        )
        _, ahead = cold_windows(study, cfg, 0)
        for information in INFORMATION:
            arrays = to_arrays(ahead[information])
            run = {"information": information, "dynamics": dynamics, "k": 0, "seed": 0}
            gaussian = simulate(keys[1], arrays.inputs, prior=prior, num_draws=cfg.forecast_draws)
            frames.append(
                label(
                    quantile_forecast(
                        np.asarray(gaussian["obs"]), arrays.unique_id, arrays.ds, "prior"
                    ),
                    **run,
                )
            )
            empirical = simulate(keys[2], arrays.inputs, u=pooled)
            frames.append(
                label(
                    quantile_forecast(
                        np.asarray(empirical["obs"]),
                        arrays.unique_id,
                        arrays.ds,
                        "prior (pooled draws)",
                    ),
                    **run,
                )
            )

        for seed in range(cfg.network_seeds):
            estimator = load_estimator(cfg, dynamics, seed)
            for k in cfg.contexts:
                context, ahead = cold_windows(study, cfg, k)
                arrays = to_arrays(context)
                network, observed = network_inputs(arrays.sales, arrays.inputs, k_max=cfg.k_max)
                theta = sample_posterior(
                    estimator, network, observed, num_draws=cfg.forecast_draws, seed=seed
                )
                key = reduce(random.fold_in, (seed, k), keys[3])
                for information in INFORMATION:
                    future = to_arrays(ahead[information])
                    draws = forecast_from_draws(key, theta, future.inputs)
                    frames.append(
                        label(
                            quantile_forecast(draws, future.unique_id, future.ds, "amortized"),
                            information=information,
                            dynamics=dynamics,
                            k=k,
                            seed=seed,
                        )
                    )
    write_forecasts(cfg, "amortized", frames)


def refit_seconds(
    key: Array,
    model: partial,
    context: PanelArrays,
    inputs: np.ndarray,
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
    key_forecast, key_refit = random.split(stream(cfg, "timing"))
    timings = {}
    for size in (1, series.len()):
        chosen = series.head(size).to_list()
        arrays = to_arrays(context.filter(pl.col("unique_id").is_in(chosen)))
        future = to_arrays(ahead["planned"].filter(pl.col("unique_id").is_in(chosen)))
        network, observed = network_inputs(arrays.sales, arrays.inputs, k_max=cfg.k_max)
        inputs = np.concatenate([arrays.inputs, future.inputs], axis=1)
        seconds = {"amortized": [], "svi": []}
        for _ in range(2):
            start = perf_counter()
            theta = sample_posterior(
                estimator, network, observed, num_draws=cfg.forecast_draws, seed=0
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
    arrays = to_arrays(context)
    model = partial(panel_model, prior=prior)
    key_fit, key_forecast = random.split(stream(cfg, "refit", prior_index, k, seed))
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
        future = to_arrays(ahead[information])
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
            label(
                quantile_forecast(draws, future.unique_id, future.ds, "svi"),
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
    write_forecasts(cfg, "svi", [frame for frames, _ in results for frame in frames])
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
            label(forecasts, information=information, **common) for information in INFORMATION
        ]
    write_forecasts(cfg, "nixtla", frames)


def stage_lightgbm(cfg: Config) -> None:
    """Forecast with the pooled LightGBM models. Run in its own process.

    One model is fitted per context length and information set. There is no
    forecast without history, which mlforecast cannot give, and none from the
    full history: the sales features end at 28 days, so that forecast would
    repeat the one from 28 days.
    """
    study = load_study(cfg)
    frames = []
    for k, information in product(cfg.contexts, INFORMATION):
        context, ahead = cold_windows(study, cfg, k)
        model = fit_lightgbm(
            warm_history(study), k=k, horizon=cfg.horizon, information=information
        )
        forecasts = lightgbm_quantiles(model, context, ahead[information])
        frames.append(label(forecasts, information=information, dynamics="none", k=k, seed=0))
    write_forecasts(cfg, "lightgbm", frames)


def stage_chronos(cfg: Config) -> None:
    """Forecast with Chronos-2. Run in its own process."""
    study = load_study(cfg)
    pipeline = load_chronos()
    frames = []
    for k in (*cfg.contexts, cfg.origin):
        context, ahead = cold_windows(study, cfg, k)
        common = {"dynamics": "none", "k": k, "seed": 0}
        plain = chronos_quantiles(context, ahead["realized"], covariates=False, pipeline=pipeline)
        for information in INFORMATION:
            frames.append(label(plain, information=information, **common))
            frames.append(
                label(
                    chronos_quantiles(
                        context, ahead[information], covariates=True, pipeline=pipeline
                    ),
                    information=information,
                    **common,
                )
            )
            frames.append(
                label(
                    chronos_quantiles(
                        context,
                        ahead[information],
                        covariates=True,
                        train=warm_history(study),
                        pipeline=pipeline,
                    ),
                    information=information,
                    **common,
                )
            )
    write_forecasts(cfg, "chronos", frames)
    write_json(
        cfg.results / "chronos.json",
        {
            "model": CHRONOS_MODEL,
            "revision": CHRONOS_REVISION,
            "device": str(pipeline.model.device),
        },
    )


RUN = ["information", "dynamics", "method", "k", "seed"]
"""The columns that identify one forecast run."""


def stage_score(cfg: Config) -> None:
    """Score every stored forecast and write the tables the notebook loads."""
    seconds = stage_seconds(cfg)
    study = load_study(cfg)
    actuals = forecast_window(study.panel, study.origin, cfg.horizon).filter(
        pl.col("split") == "cold"
    )
    forecasts = pl.concat(
        [pl.read_parquet(path) for path in sorted((cfg.outputs / "forecasts").glob("*.parquet"))],
        how="diagonal_relaxed",
    )
    names = [c for c in RUN if c != "method"]
    scored = []
    for run, frame in forecasts.group_by(names):
        scores = score_forecasts(frame.select(list(FORECAST_SCHEMA.columns)), actuals)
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
    series = cells.group_by(by_series, maintain_order=True).agg(pl.col("crps").mean())
    series.write_parquet(cfg.results / "scores_series.parquet")
    by_tercile = [*RUN, "tercile", "stratum", "pit", "pit_ties"]
    cells.group_by(by_tercile).agg(
        pl.len().alias("cells"),
        pl.col("crps").sum().alias("crps_sum"),
        pl.col("covered").sum().alias("covered"),
    ).sort(by_tercile).write_parquet(cfg.results / "scores_horizon.parquet")

    primary = cfg.dynamics[0]
    mean_over_seeds = (
        series.filter(pl.col("dynamics").is_in([primary, "none", BASE_PRIOR]))
        .with_columns(
            pl.when(pl.col("dynamics") == BASE_PRIOR)
            .then(pl.col("method") + " (base prior)")
            .otherwise(pl.col("method"))
            .alias("method")
        )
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
            pairs.append(("svi", "svi (base prior)"))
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
                        "verdict": verdict(comparison),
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
    write_json(cfg.results / "config.json", provenance(cfg) | {"stage_seconds": seconds})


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
    "score": stage_score,
}


def main() -> None:
    """Parse the command line, run one stage and record where it came from."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--origin", type=int, choices=CONFIGS, required=True)
    arguments = parser.parse_args()
    cfg = CONFIGS[arguments.origin]
    cfg.results.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    STAGES[arguments.stage](cfg)
    write_json(
        cfg.outputs / "stages" / f"{arguments.stage}.json",
        provenance(cfg) | {"seconds": perf_counter() - start},
    )


if __name__ == "__main__":
    main()
