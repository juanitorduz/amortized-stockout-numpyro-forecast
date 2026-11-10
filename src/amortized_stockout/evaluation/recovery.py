"""Parameter recovery against the synthetic generator's truth.

Synthetic data come with the per-series parameters that generated them
(`amortized_stockout.data.synthetic.generate_synthetic`), so a fit can be
checked directly: for every parameter the posterior mean is regressed on the
truth (slope 1 and correlation 1 is perfect recovery, a slope well below 1 is
shrinkage) and the posterior z-score ``(mean - truth) / sd`` is summarized
(mean 0, sd 1 is calibrated).

The panel lives on the scaled axis (sales divided by the series' training
mean) while the generator's parameters live on its unit axis, so additive
quantities (level, seasonal profile, coefficients, innovation scales) are
converted with the ratio ``generator scale / training mean`` before the
comparison; dimensionless ones (``phi_trend``) are compared as they are.
A cold series' posterior (`amortizer_recovery`) is compared in sale units,
where the generator's parameters and the inferred ones share an axis.
Series whose training mean is below `MIN_RECOVERY_SCALE` sale units are left
out: their ratio is huge (a product that died in the training window) and a
handful of them would dominate every regression; the rank correlation is
reported next to the slope for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from jaxtyping import Float, Int
from scipy.stats import spearmanr

from amortized_stockout.amortized.dataset import split_targets
from amortized_stockout.data import schema
from amortized_stockout.data.panel import Panel
from amortized_stockout.model.series import SEASON_PERIOD, unconstrained_to_params
from amortized_stockout.typing import typechecked

MIN_RECOVERY_SCALE: float = 1.0
"""Series with a training mean below this many sale units are excluded from recovery."""

SCALED_PARAMETERS: tuple[str, ...] = (
    "init_level",
    "drift_scale",
    "tau_trend",
    "b_discount_magnitude",
    "b_activity_flag",
    "b_holiday_flag",
    "b_post_ramp",
    "seasonal_amplitude",
)
"""Generator parameters that live on the unit axis and are rescaled to the panel's axis."""


@dataclass(frozen=True)
class RecoveryRow:
    """Recovery summary of one parameter."""

    parameter: str
    n: int
    slope: float
    correlation: float
    rank_correlation: float
    z_mean: float
    z_sd: float
    coverage_90: float
    truth_mean: float
    posterior_mean: float


@typechecked
def recovery_summary(
    truth: Float[np.ndarray, " n"],
    posterior_mean: Float[np.ndarray, " n"],
    posterior_sd: Float[np.ndarray, " n"],
    name: str,
) -> RecoveryRow:
    """Regression slope, correlations, z-score summary and Normal 90% coverage of one parameter."""
    tol = 1e-6 * max(1.0, float(np.abs(posterior_mean).max()))
    spread = truth.std() > 0 and posterior_mean.std() > tol
    slope = float(np.polyfit(truth, posterior_mean, 1)[0]) if spread else float("nan")
    corr = float(np.corrcoef(truth, posterior_mean)[0, 1]) if spread else float("nan")
    rank = float(spearmanr(truth, posterior_mean)[0]) if spread else float("nan")
    z = (posterior_mean - truth) / np.maximum(posterior_sd, 1e-9)
    return RecoveryRow(
        parameter=name,
        n=int(truth.shape[0]),
        slope=slope,
        correlation=corr,
        rank_correlation=rank,
        z_mean=float(np.median(z)),
        z_sd=float(1.4826 * np.median(np.abs(z - np.median(z)))),
        coverage_90=float((np.abs(z) < 1.645).mean()),
        truth_mean=float(truth.mean()),
        posterior_mean=float(posterior_mean.mean()),
    )


def panel_truth(truth_frame: pl.DataFrame, panel: Panel) -> dict[str, np.ndarray]:
    """The generator truth of a panel's series, in the panel's series order and on its scaled axis.

    Parameters
    ----------
    truth_frame
        The truth frame of the synthetic generator.
    panel
        The panel whose series and scale define the axis.

    Returns
    -------
    dict[str, np.ndarray]
        Arrays ``(n_series,)`` for every parameter in `SCALED_PARAMETERS`
        (rescaled), ``phi_trend`` and ``scale_ratio`` (generator scale over
        training mean), plus ``seasonal`` ``(n_series, 7)`` in weekday order.
    """
    rows = truth_frame.filter(pl.col(schema.COL_UNIQUE_ID).is_in(panel.series_ids))
    order = {sid: i for i, sid in enumerate(rows[schema.COL_UNIQUE_ID].to_list())}
    idx = np.array([order[sid] for sid in panel.series_ids])
    ratio = rows["scale"].to_numpy()[idx] / panel.scale()
    seasonal = np.stack([rows[f"seasonal_{d}"].to_numpy()[idx] for d in range(7)], axis=1)
    out: dict[str, np.ndarray] = {
        "scale_ratio": ratio,
        "keep": panel.scale() >= MIN_RECOVERY_SCALE,
        "phi_trend": rows["phi_trend"].to_numpy()[idx],
        "seasonal": seasonal * ratio[:, None],
        "seasonal_amplitude": seasonal.std(axis=1) * ratio,
    }
    for name in ("init_level", "drift_scale", "tau_trend"):
        out[name] = rows[name].to_numpy()[idx] * ratio
    for name in schema.PANEL_FEATURE_NAMES:
        out[f"b_{name}"] = rows[f"b_{name}"].to_numpy()[idx] * ratio
    return out


def panel_recovery(
    series_posterior: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    feature_names: tuple[str, ...],
    *,
    dow0: int,
) -> pl.DataFrame:
    """Recovery table of the panel fit against the generator truth.

    Parameters
    ----------
    series_posterior
        Per-series posterior draws (`amortized_stockout.model.panel_fit.series_posterior`).
    truth
        Output of `panel_truth` for the same panel.
    feature_names
        The panel's regression features (order of ``series_posterior["b"]``).
    dow0
        Weekday of the panel's first training day (the panel's profile is
        panel-day indexed; the truth is in weekday order).

    Returns
    -------
    pl.DataFrame
        One `RecoveryRow` per parameter, plus ``seasonal_profile_correlation``
        (mean over series of the correlation between posterior-mean profile and
        the true profile).
    """
    keep = truth["keep"]
    rows: list[RecoveryRow] = []
    for name in ("init_level", "drift_scale", "tau_trend", "phi_trend"):
        draws = series_posterior[name][:, keep]
        rows.append(recovery_summary(truth[name][keep], draws.mean(0), draws.std(0), name))
    for i, name in enumerate(feature_names):
        draws = series_posterior["b"][:, i, keep]
        rows.append(
            recovery_summary(truth[f"b_{name}"][keep], draws.mean(0), draws.std(0), f"b_{name}")
        )
    seasonal = np.roll(series_posterior["seasonal"][:, keep], dow0, axis=-1)  # to weekday order
    amplitude = seasonal.std(axis=-1)
    rows.append(
        recovery_summary(
            truth["seasonal_amplitude"][keep],
            amplitude.mean(0),
            amplitude.std(0),
            "seasonal_amplitude",
        )
    )
    profile = seasonal.mean(0)
    true_profile = truth["seasonal"][keep]
    corr = np.array(
        [
            np.corrcoef(profile[s], true_profile[s])[0, 1]
            if true_profile[s].std() > 0 and profile[s].std() > 0
            else np.nan
            for s in range(profile.shape[0])
        ]
    )
    frame = pl.DataFrame([row.__dict__ for row in rows])
    return frame.with_columns(pl.lit(float(np.nanmean(corr))).alias("seasonal_profile_correlation"))


def amortizer_recovery(
    theta: Float[np.ndarray, " n_series n_samples n_targets"],
    series_ids: list[str],
    training_scale: Float[np.ndarray, " n_series"],
    demand_origin: Float[np.ndarray, " n_series"],
    cov_origin: Float[np.ndarray, " n_series n_inputs"],
    dow_origin: Int[np.ndarray, " n_series"],
    truth_frame: pl.DataFrame,
    feature_names: tuple[str, ...],
) -> pl.DataFrame:
    """Check a cold series' posterior (inference-vector draws) against the generator truth.

    Parameters
    ----------
    theta
        Posterior draws of the inference vector.
    series_ids
        Series labels (order of ``theta``).
    training_scale
        Training-window mean sales (series below `MIN_RECOVERY_SCALE` are left out).
    demand_origin
        Hidden true expected demand (sale units) on the last context day.
    cov_origin, dow_origin
        Inputs (availability first) and weekday of the last context day.
    truth_frame
        The generator's truth frame.
    feature_names
        Single-series regression features (order of the inferred ``b``).

    Returns
    -------
    pl.DataFrame
        One `RecoveryRow` per quantity: ``log_demand_origin`` (the inferred
        expected demand on the last context day, ``scale (level_last +
        seasonal + b x)``, against the true one),
        ``phi_trend``, ``seasonal_amplitude_units`` and ``b_<feature>_units``.
    """
    keep = training_scale >= MIN_RECOVERY_SCALE
    rows = truth_frame.filter(pl.col(schema.COL_UNIQUE_ID).is_in(series_ids))
    order = {sid: i for i, sid in enumerate(rows[schema.COL_UNIQUE_ID].to_list())}
    idx = np.array([order[sid] for sid in series_ids])[keep]
    scale_true = rows["scale"].to_numpy()[idx]
    static, state = split_targets(theta[keep])
    params = unconstrained_to_params(static)
    scale = np.exp(np.asarray(params.log_scale))
    true_profile = np.stack(
        [rows[f"seasonal_{d}"].to_numpy()[idx] for d in range(SEASON_PERIOD)], axis=1
    )
    seasonal = np.asarray(params.seasonal)  # (n_keep, n_samples, 7)
    day = np.broadcast_to(dow_origin[keep][:, None, None], (*seasonal.shape[:2], 1))
    mu_origin = (
        np.asarray(state.level)
        + np.take_along_axis(seasonal, day, axis=-1)[..., 0]
        + np.einsum("nsc,nc->ns", np.asarray(params.b), cov_origin[keep, 1:])
    )
    checks: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "log_demand_origin": (
            np.log(np.maximum(scale * mu_origin, 1e-3)),
            np.log(np.maximum(demand_origin[keep], 1e-3)),
        ),
        "phi_trend": (np.asarray(params.phi_trend), rows["phi_trend"].to_numpy()[idx]),
        "seasonal_amplitude_units": (
            seasonal.std(axis=-1) * scale,
            true_profile.std(axis=1) * scale_true,
        ),
    }
    for i, name in enumerate(feature_names):
        checks[f"b_{name}_units"] = (
            np.asarray(params.b)[..., i] * scale,
            rows[f"b_{name}"].to_numpy()[idx] * scale_true,
        )
    summaries = [
        recovery_summary(truth, draws.mean(axis=1), draws.std(axis=1), name)
        for name, (draws, truth) in checks.items()
    ]
    return pl.DataFrame([row.__dict__ for row in summaries])
