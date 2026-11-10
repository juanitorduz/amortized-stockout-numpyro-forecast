"""The whole pipeline (scripts 01-08) end to end on the ``smoke`` preset.

Marked ``slow`` (a few minutes on a 2-core CPU): ``pytest -m slow``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from amortized_stockout.config import SMOKE, SPLITS, Paths
from amortized_stockout.evaluation.scoring import load_scores

ROOT = Path(__file__).resolve().parents[1]
STEPS: tuple[tuple[str, ...], ...] = (
    ("01_make_data.py",),
    ("02_fit_panel.py",),
    ("03_build_priors.py",),
    ("04_train_amortizer.py", "--prior", "hierarchical", "--replicate", "0"),
    ("04_train_amortizer.py", "--prior", "hierarchical", "--replicate", "1"),
    ("04_train_amortizer.py", "--prior", "mixture", "--replicate", "0"),
    ("05_sbc.py",),
    ("06_evaluate.py",),
    ("07_figures.py",),
    ("08_summary.py",),
)


@pytest.mark.slow
def test_smoke_pipeline(tmp_path: Path) -> None:
    env = {**os.environ, "KERAS_BACKEND": "jax"}
    for script, *args in STEPS:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / script),
                "--preset",
                "smoke",
                "--output-dir",
                str(tmp_path),
                *args,
            ],
            check=True,
            cwd=ROOT,
            env=env,
        )
    paths = Paths(root=tmp_path / SMOKE.name)
    scores = load_scores(paths.scores)
    for split in SPLITS:
        for k in (*SMOKE.eval_contexts, 0):
            methods = {key.split("/")[-1] for key in scores if key.startswith(f"{split}/k{k}/")}
            expected = (
                {"final", "mixture_prior", "store_siblings"}
                if k == 0
                else {
                    "final",
                    "final_r0",
                    "final_r1",
                    "mixture_prior",
                    "reference_vi",
                    "seasonal_naive",
                    "seasonal_naive_adjusted",
                }
            )
            assert expected <= methods, (split, k)
    table = pl.read_parquet(paths.scores_table)
    assert np.isfinite(table.filter(pl.col("stratum") == "all")["crps_scaled"].to_numpy()).all()
    criteria = json.loads(paths.evaluation_meta.read_text())["criteria"]
    assert {"3_coverage_in_range", "4_beats_reference_and_baselines"} <= set(criteria)
    assert paths.summary.read_text().startswith("# Generated summary")
    assert (paths.figures / "scores_by_context.png").exists()
