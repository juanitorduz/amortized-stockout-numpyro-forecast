"""The panel model fitted four ways on the same series, and the fits cached to disk.

- ``kalman``: the level/slope random walk integrated out by dynestyx's Kalman
  filter (the production model);
- ``latent``: the same random walk sampled through its day-by-day
  innovations, as in the ``numpyro_forecast`` example;
- ``kalman_naive``: the filtered fit with availability ignored (the input
  pinned to one), i.e. sales treated as demand: the usual practice the
  applications compare against;
- ``kalman_example_prior``: the filtered fit with the ``numpyro_forecast``
  example's availability-curve prior instead of the one centred near linear
  (`SALES_WEIGHTED_AVAILABILITY`), which the other fits use.

Each fit keeps its loss trace, per-draw static parameters (everything the
filter needs to be re-run), test-window sales forecasts, the recovery of the
generator truth and, for the sampled fit, its level paths.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from amortized_stockout.config import PRESETS, Paths
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel, load_panel
from amortized_stockout.evaluation.recovery import panel_recovery, panel_truth
from amortized_stockout.io import load_npz, save_npz
from amortized_stockout.model.kalman import KalmanBackend
from amortized_stockout.model.panel_fit import (
    SVIConfig,
    draw_panel_posterior,
    fit_panel,
    forecast_panel,
    series_posterior,
)
from amortized_stockout.model.panel_model import (
    SALES_WEIGHTED_AVAILABILITY,
    PanelPath,
    PriorTable,
    make_panel_model,
)

FitName = Literal["kalman", "latent", "kalman_naive", "kalman_example_prior"]
FITS: tuple[FitName, ...] = ("kalman", "latent", "kalman_naive", "kalman_example_prior")

PARAM_SITES: tuple[str, ...] = (
    "init_level",
    "drift_scale",
    "phi_trend",
    "tau_trend",
    "b_avail",
    "floor",
    "sigma",
    "seasonal",
    "b",
)
"""Per-draw static parameters kept from each fit (``seasonal`` is panel-day indexed)."""


@dataclass(frozen=True)
class StudyConfig:
    """Settings of the fits.

    Attributes
    ----------
    svi
        The filtered fits (``kalman``, ``kalman_naive``).
    svi_latent
        The sampled-path fit (cheaper steps, needs more of them).
    num_draws
        Posterior draws kept per fit.
    seed
        PRNG seed of the fits.
    backend
        dynestyx filter backend.
    priors
        Prior overrides of every fit but ``kalman_example_prior``.
    """

    svi: SVIConfig = field(default_factory=lambda: SVIConfig(num_steps=10_000, num_draws=200))
    svi_latent: SVIConfig = field(
        default_factory=lambda: SVIConfig(num_steps=25_000, num_draws=200)
    )
    num_draws: int = 200
    seed: int = 7
    backend: KalmanBackend = "cd_dynamax"
    priors: PriorTable = field(default_factory=lambda: dict(SALES_WEIGHTED_AVAILABILITY))

    def svi_for(self, name: FitName) -> SVIConfig:
        """SVI settings of one fit."""
        return self.svi_latent if name == "latent" else self.svi

    def priors_for(self, name: FitName) -> PriorTable | None:
        """Prior overrides of one fit (none: the example's priors)."""
        return None if name == "kalman_example_prior" else self.priors


SMOKE_STUDY = StudyConfig(
    svi=SVIConfig(num_steps=200, num_draws=20, batch_size=10),
    svi_latent=SVIConfig(num_steps=200, num_draws=20, batch_size=10),
    num_draws=20,
)
"""A study that runs in about a minute (tests, smoke runs)."""


@dataclass(frozen=True)
class PanelFitResult:
    """One fit of the panel model.

    Attributes
    ----------
    name
        ``kalman``, ``latent`` or ``kalman_naive``.
    losses
        Negative-ELBO trace.
    seconds
        Wall clock of the SVI run.
    params
        Per-draw static parameters (`PARAM_SITES`): scalars ``(draws, series)``,
        ``seasonal`` ``(draws, series, 7)``, ``b`` ``(draws, n_cov, series)``.
    forecast_sales
        Test-window sales forecasts in sale units ``(draws, horizon, series)``.
    level_path
        Sampled level paths over the training window ``(draws, t_train,
        series)`` (sampled fit only).
    latent_dimensions
        Scalar latent variables the variational guide approximates.
    """

    name: FitName
    losses: np.ndarray
    seconds: float
    params: dict[str, np.ndarray]
    forecast_sales: np.ndarray
    level_path: np.ndarray | None
    latent_dimensions: int

    @property
    def ms_per_step(self) -> float:
        """Milliseconds per SVI step."""
        return 1000.0 * self.seconds / len(self.losses)


def model_inputs(panel: Panel, feature_names: tuple[str, ...], *, naive: bool = False) -> jax.Array:
    """Model inputs ``(1 + n_cov, duration, series)``; availability pinned to one if ``naive``."""
    covariates = jnp.asarray(panel.inputs(feature_names), dtype=jnp.float32)
    return covariates.at[0].set(1.0) if naive else covariates


def scaled_sales(panel: Panel) -> jax.Array:
    """Training-window sales divided by each series' training mean ``(t_train, series)``."""
    sales = panel.values(schema.COL_SALES)[: panel.t_train] / panel.scale()
    return jnp.asarray(sales, dtype=jnp.float32)


def fit_one(
    name: FitName,
    panel: Panel,
    feature_names: tuple[str, ...],
    cfg: StudyConfig,
) -> PanelFitResult:
    """Fit, draw and forecast one variant."""
    path: PanelPath = "latent" if name == "latent" else "kalman"
    svi_cfg = cfg.svi_for(name)
    model = make_panel_model(
        jnp.asarray(panel.store_index, dtype=jnp.int32),
        panel.n_stores,
        panel.n_series,
        len(feature_names),
        path=path,
        kalman_backend=cfg.backend,
        priors=cfg.priors_for(name),
    )
    covariates = model_inputs(panel, feature_names, naive=name == "kalman_naive")
    y = scaled_sales(panel)
    k_fit, k_draw, k_fc = jax.random.split(jax.random.PRNGKey(cfg.seed), 3)
    t0 = time.perf_counter()
    fit = fit_panel(k_fit, model, covariates[:, : panel.t_train], y, svi_cfg)
    seconds = time.perf_counter() - t0
    posterior = draw_panel_posterior(k_draw, fit, svi_cfg)
    forecast = forecast_panel(k_fc, model, posterior, y, covariates, batch_size=svi_cfg.batch_size)
    scale = panel.scale()
    params = {name_: np.asarray(series_posterior(posterior)[name_]) for name_ in PARAM_SITES}
    level_path = None
    if path == "latent":
        level = (
            np.asarray(posterior["init_level"])[:, None, :]
            + np.cumsum(np.asarray(posterior["drift"]), axis=1)
            + np.cumsum(np.asarray(posterior["slope"]), axis=1)
        )
        level_path = level.astype(np.float32)
    n_latent = sum(int(np.size(v)) for v in fit.params.values()) // 2  # loc and scale per latent
    return PanelFitResult(
        name=name,
        losses=fit.losses,
        seconds=seconds,
        params=params,
        forecast_sales=np.maximum(np.asarray(forecast) * scale[None, None, :], 0.0).astype(
            np.float32
        ),
        level_path=level_path,
        latent_dimensions=n_latent,
    )


@dataclass(frozen=True)
class Study:
    """The fits of one panel, with the panel and the generator truth they refer to."""

    root: Path
    panel: Panel
    fits: dict[str, PanelFitResult]
    recovery: pl.DataFrame | None
    feature_names: tuple[str, ...]

    @staticmethod
    def directory(output_root: Path) -> Path:
        """Where a preset's study lives."""
        return output_root / "applications"

    def save(self) -> None:
        """Write every fit (npz), its recovery (parquet) and the list of fits (json)."""
        self.root.mkdir(parents=True, exist_ok=True)
        for name, fit in self.fits.items():
            arrays: dict[str, np.ndarray] = {
                "losses": fit.losses,
                "seconds": np.asarray(fit.seconds),
                "forecast_sales": fit.forecast_sales,
                "latent_dimensions": np.asarray(fit.latent_dimensions),
                **{f"param|{k}": v for k, v in fit.params.items()},
            }
            if fit.level_path is not None:
                arrays["level_path"] = fit.level_path
            save_npz(self.root / f"fit_{name}.npz", arrays)
            if self.recovery is not None:
                recovery = self.recovery.filter(pl.col("fit") == name)
                if recovery.height:
                    recovery.write_parquet(self.root / f"recovery_{name}.parquet")
        # Fits saved earlier to the same directory stay part of the study.
        meta_path = self.root / "study.json"
        previous = json.loads(meta_path.read_text())["fits"] if meta_path.exists() else []
        names = [name for name in FITS if name in {*previous, *self.fits}]
        meta = {"fits": names, "feature_names": list(self.feature_names)}
        meta_path.write_text(json.dumps(meta, indent=2))

    @classmethod
    def for_preset(cls, preset: str = "final", output_dir: str | Path | None = None) -> Study:
        """Load the study of a finished run (``make applications PRESET=<preset>``).

        ``output_dir`` defaults to ``outputs/`` at the repository root.
        """
        from amortized_stockout.report.results import project_root

        cfg = PRESETS[preset]
        base = Path(output_dir) if output_dir is not None else project_root() / "outputs"
        paths = Paths(root=base / cfg.name)
        return cls.load(cls.directory(paths.root), load_panel(paths.panel("train")))

    @classmethod
    def load(cls, root: Path, panel: Panel) -> Study:
        """Load a study saved with `save` (``panel`` is the panel it was fitted on)."""
        if not (root / "study.json").exists():
            msg = f"No study in {root}: run `make applications` (or `fit_study`)."
            raise FileNotFoundError(msg)
        meta: dict[str, Any] = json.loads((root / "study.json").read_text())
        fits: dict[str, PanelFitResult] = {}
        for name in meta["fits"]:
            data = load_npz(root / f"fit_{name}.npz")
            fits[name] = PanelFitResult(
                name=name,
                losses=data["losses"],
                seconds=float(data["seconds"]),
                params={k.split("|", 1)[1]: v for k, v in data.items() if k.startswith("param|")},
                forecast_sales=data["forecast_sales"],
                level_path=data.get("level_path"),
                latent_dimensions=int(data["latent_dimensions"]),
            )
        recoveries = [
            pl.read_parquet(path)
            for name in meta["fits"]
            if (path := root / f"recovery_{name}.parquet").exists()
        ]
        return cls(
            root=root,
            panel=panel,
            fits=fits,
            recovery=pl.concat(recoveries) if recoveries else None,
            feature_names=tuple(meta["feature_names"]),
        )


def fit_study(
    root: Path,
    panel: Panel,
    feature_names: tuple[str, ...],
    cfg: StudyConfig,
    *,
    truth_frame: pl.DataFrame | None = None,
    fits: tuple[FitName, ...] = FITS,
) -> Study:
    """Fit the variants, check them against the generator truth (if given), save and return them.

    Fits already saved in ``root`` under other names stay part of the study
    (`Study.load` reads them all).
    """
    results: dict[str, PanelFitResult] = {
        name: fit_one(name, panel, feature_names, cfg) for name in fits
    }
    recovery = None
    if truth_frame is not None:
        truth = panel_truth(truth_frame, panel)
        frames = [
            panel_recovery(fit.params, truth, feature_names, dow0=panel.dow0).with_columns(
                pl.lit(name).alias("fit")
            )
            for name, fit in results.items()
        ]
        recovery = pl.concat(frames)
    study = Study(
        root=root, panel=panel, fits=results, recovery=recovery, feature_names=feature_names
    )
    study.save()
    return study
