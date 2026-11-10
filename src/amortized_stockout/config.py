"""Experiment configuration and output paths.

One frozen `Config` drives every script. ``final`` is the preset behind the
reported results (`PLAN_FINAL.md`, every knob fixed before the run);
``smoke`` runs the same pipeline end to end in a few minutes (tests and
smoke runs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from amortized_stockout.amortized.dataset import SimulationConfig
from amortized_stockout.amortized.estimator import EstimatorConfig
from amortized_stockout.data import schema
from amortized_stockout.data.synthetic import SyntheticConfig
from amortized_stockout.model.kalman import KalmanBackend
from amortized_stockout.model.panel_fit import SVIConfig
from amortized_stockout.model.priors import PriorKind
from amortized_stockout.model.reference_vi import ReferenceConfig

SPLITS: tuple[str, ...] = ("cold_known", "cold_new")
"""The cold-start splits: series of stores the panel knows, and of stores it never saw."""


@dataclass(frozen=True)
class Config:
    """All experiment settings.

    Attributes
    ----------
    name
        Preset name (also the output sub-directory).
    seed
        Master seed (data splits, fits, simulations).
    source
        ``synthetic`` or ``huggingface``.
    synthetic
        Synthetic generator settings (ignored for ``huggingface``).
    n_series_panel
        Series kept (ranked by training-window sales).
    t_train
        Training days; the rest is the test window.
    launch_date
        ISO date of the panel-wide launch step.
    new_store_count
        Stores held out entirely (``cold_new``).
    known_store_share
        Share of the remaining series held out per store, always leaving a
        sibling in the panel (``cold_known``).
    feature_names
        Regression features of the single-series model.
    panel_feature_names
        Regression features of the panel model.
    kalman_backend
        dynestyx filter backend (`amortized_stockout.model.kalman`).
    svi
        Panel fit (path filtered).
    svi_latent
        Comparison fit with the path sampled; ``None`` skips it.
    mixture_components
        Components of the mixture-prior ablation.
    simulation
        Simulated training set of the amortizer (variable context length).
    estimator
        Amortizer architecture and training.
    n_replicates
        Independently trained amortizers pooled into the final ensemble.
    n_sim_test
        Held-out simulated windows per context length (simulation-based checks).
    reference
        The per-series reference VI.
    eval_contexts
        Context lengths ``k`` of the evaluation (day 0 is always added).
    headline_context
        The context length of the pre-registered headline comparison.
    n_forecast_samples
        Posterior and forecast draws per series.
    n_bootstrap
        Bootstrap replicates of the paired comparisons.
    """

    name: str = "final"
    seed: int = 42
    source: Literal["synthetic", "huggingface"] = "synthetic"
    synthetic: SyntheticConfig = field(
        default_factory=lambda: SyntheticConfig(n_series=600, n_stores=150)
    )
    n_series_panel: int = 600
    t_train: int = 76
    launch_date: str | None = "2024-04-27"
    new_store_count: int = 15
    known_store_share: float = 0.4
    feature_names: tuple[str, ...] = schema.FEATURE_NAMES
    panel_feature_names: tuple[str, ...] = schema.PANEL_FEATURE_NAMES
    kalman_backend: KalmanBackend = "cd_dynamax"
    svi: SVIConfig = field(default_factory=SVIConfig)
    svi_latent: SVIConfig | None = field(
        default_factory=lambda: SVIConfig(num_steps=25_000, peak_learning_rate=5e-3)
    )
    mixture_components: int = 4
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    n_replicates: int = 2
    n_sim_test: int = 1_000
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    eval_contexts: tuple[int, ...] = (7, 14, 28)
    headline_context: int = 14
    n_forecast_samples: int = 500
    n_bootstrap: int = 2_000

    def __post_init__(self) -> None:
        """Check that the settings describe one consistent experiment."""
        sim = self.simulation
        if sim.burn_in != self.t_train - sim.k_max:
            msg = (
                f"simulation.burn_in={sim.burn_in} must be t_train - k_max = "
                f"{self.t_train - sim.k_max}: the simulated window must end on the forecast origin."
            )
            raise ValueError(msg)
        if max(self.eval_contexts) > sim.k_max or min(self.eval_contexts) < sim.k_min:
            msg = f"eval_contexts {self.eval_contexts} outside [{sim.k_min}, {sim.k_max}]."
            raise ValueError(msg)
        if self.headline_context not in self.eval_contexts:
            msg = f"headline_context={self.headline_context} not in {self.eval_contexts}."
            raise ValueError(msg)

    @property
    def n_cov(self) -> int:
        """Number of regression features of the single-series model."""
        return len(self.feature_names)

    @property
    def covariate_index(self) -> list[int]:
        """Positions of ``feature_names`` inside ``panel_feature_names``."""
        return [self.panel_feature_names.index(name) for name in self.feature_names]

    @property
    def level_offset_index(self) -> list[int]:
        """Panel features folded into the new-series level (the launch step)."""
        return [
            i
            for i, name in enumerate(self.panel_feature_names)
            if name == schema.COL_POST_RAMP and self.launch_date is not None
        ]

    @property
    def k_max(self) -> int:
        """The amortizer's padded context length."""
        return self.simulation.k_max


FINAL = Config()
"""The preset behind the reported results (`PLAN_FINAL.md`)."""

SMOKE = Config(
    name="smoke",
    synthetic=SyntheticConfig(n_series=80, n_stores=20, duration=60),
    n_series_panel=80,
    t_train=46,
    new_store_count=3,
    known_store_share=0.3,
    svi=SVIConfig(num_steps=300, num_draws=50, batch_size=25),
    svi_latent=SVIConfig(num_steps=300, num_draws=50, batch_size=25),
    mixture_components=1,
    simulation=SimulationConfig(n_sim=1_024, k_min=1, k_max=14, burn_in=32),
    estimator=EstimatorConfig(
        epochs=1, batch_size=128, flow_depth=2, flow_width=32, recurrent_dim=16, summary_dim=8
    ),
    n_sim_test=64,
    reference=ReferenceConfig(svi_steps=200, num_draws=50),
    eval_contexts=(7, 14),
    headline_context=14,
    n_forecast_samples=50,
    n_bootstrap=100,
)
"""The same pipeline, small enough to run end to end in a few minutes."""

PRESETS: dict[str, Config] = {"final": FINAL, "smoke": SMOKE}


@dataclass(frozen=True)
class Paths:
    """Output file locations of one preset."""

    root: Path

    @classmethod
    def for_config(cls, cfg: Config, output_dir: str | Path = "outputs") -> Paths:
        """Output directory ``<output_dir>/<preset name>``, created on demand."""
        root = Path(output_dir) / cfg.name
        root.mkdir(parents=True, exist_ok=True)
        return cls(root=root)

    # --- data (01) ---
    @property
    def long_frame(self) -> Path:
        """The long data frame (parquet)."""
        return self.root / "long_frame.parquet"

    @property
    def truth_frame(self) -> Path:
        """The synthetic generator's per-series truth (parquet, written next to the frame)."""
        return self.root / "long_frame_truth.parquet"

    def panel(self, split: str) -> Path:
        """A saved panel (``train``, ``cold_known``, ``cold_new``)."""
        return self.root / f"panel_{split}.npz"

    @property
    def data_summary(self) -> Path:
        """Sizes of the panel and the splits (json)."""
        return self.root / "data_summary.json"

    # --- panel fit (02) ---
    @property
    def panel_posterior(self) -> Path:
        """Per-series posterior draws of the panel fit (npz)."""
        return self.root / "panel_posterior.npz"

    @property
    def hyperposterior(self) -> Path:
        """Global posterior draws a new series' prior is built from (npz)."""
        return self.root / "panel_hyperposterior.npz"

    @property
    def panel_losses(self) -> Path:
        """ELBO traces of the filtered and the sampled-path fits (npz)."""
        return self.root / "panel_losses.npz"

    @property
    def panel_recovery(self) -> Path:
        """Recovery of the filtered fit against the generator truth (parquet)."""
        return self.root / "panel_recovery.parquet"

    @property
    def path_comparison(self) -> Path:
        """Filtered vs sampled path: cost, ELBO, recovery, test scores (json)."""
        return self.root / "path_comparison.json"

    # --- priors (03) ---
    def prior(self, kind: PriorKind) -> Path:
        """A new-series prior (npz)."""
        return self.root / f"prior_{kind}.npz"

    @property
    def prior_check(self) -> Path:
        """Prior predictive vs panel summary statistics (json)."""
        return self.root / "prior_check.json"

    # --- amortizers (04) ---
    def estimator(self, kind: PriorKind, replicate: int) -> Path:
        """A trained amortizer."""
        return self.root / f"estimator_{kind}_r{replicate}.keras"

    def estimator_meta(self, kind: PriorKind, replicate: int) -> Path:
        """An amortizer's sidecar (layout, training history, timings; json)."""
        return self.root / f"estimator_{kind}_r{replicate}.json"

    # --- evaluation (05, 06) ---
    @property
    def scores(self) -> Path:
        """Daily scores of every method, split and context length (npz)."""
        return self.root / "scores.npz"

    @property
    def scores_table(self) -> Path:
        """Stratified summary of every method, split and context length (parquet)."""
        return self.root / "scores_table.parquet"

    @property
    def by_availability(self) -> Path:
        """Scores by test-day availability bucket (parquet)."""
        return self.root / "scores_by_availability.parquet"

    @property
    def bootstrap(self) -> Path:
        """Paired bootstraps against the final system (parquet)."""
        return self.root / "bootstrap.parquet"

    @property
    def amortizer_recovery(self) -> Path:
        """Posterior of the cold series vs their generator truth (parquet)."""
        return self.root / "amortizer_recovery.parquet"

    def forecasts(self, split: str, k: int) -> Path:
        """Forecast samples of every method on one split and context length (npz)."""
        return self.root / f"forecasts_{split}_k{k}.npz"

    @property
    def evaluation_meta(self) -> Path:
        """Timings, sizes and the success criteria (json)."""
        return self.root / "evaluation.json"

    @property
    def sbc(self) -> Path:
        """Simulation-based checks of the amortizers per context length (json)."""
        return self.root / "sbc.json"

    # --- report (07, 08) ---
    @property
    def summary(self) -> Path:
        """The generated summary (markdown)."""
        return self.root / "summary.md"

    @property
    def figures(self) -> Path:
        """Figure directory."""
        path = self.root / "figures"
        path.mkdir(exist_ok=True)
        return path


REFERENCES = Path("outputs/references")
"""The frozen v1 and v2 forecasts' daily scores (`amortized_stockout.evaluation.scoring`)."""
