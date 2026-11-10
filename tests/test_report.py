"""The reporting layer (tables, figures, the notebook) on a finished run's outputs.

Skipped when ``outputs/final`` has not been produced (``make all``); the
end-to-end smoke pipeline (``pytest -m slow``) exercises the same functions
through scripts 07 and 08.
"""

from __future__ import annotations

import os
import runpy
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from amortized_stockout.report import figures, tables
from amortized_stockout.report.results import Results, project_root

ROOT = Path(__file__).resolve().parents[1]
FINISHED = (ROOT / "outputs" / "final" / "evaluation.json").exists()
pytestmark = pytest.mark.skipif(not FINISHED, reason="no finished run in outputs/final")


@pytest.fixture(scope="module")
def results() -> Results:
    return Results.load("final", ROOT / "outputs")


def test_project_root_is_found_from_a_subdirectory() -> None:
    assert project_root(ROOT / "notebooks") == ROOT


def test_every_table_renders(results: Results) -> None:
    k = results.cfg.headline_context
    frames = [
        tables.data_overview(results),
        tables.path_comparison(results),
        tables.scores(results, k),
        tables.scores(results, 0),
        tables.scores_by_context(results),
        tables.strata(results, k),
        tables.by_availability(results, k),
        tables.bootstrap(results, k=k),
        tables.criteria(results),
        tables.sbc(results),
        tables.prior_check(results),
        tables.training(results),
        tables.recovery(results, k),
    ]
    for frame in frames:
        assert frame.height > 0
        text = tables.markdown(frame)
        assert text.count("\n") == frame.height + 1
    scores = tables.scores(results, k)
    assert scores["method"][0] == "final"  # the fixed method order, within each split


def test_every_figure_draws(results: Results) -> None:
    k = results.cfg.headline_context
    drawn = [draw(results) for draw in figures.ALL_FIGURES.values()]
    drawn += [
        figures.panel_examples(results.panel("cold_known")),
        figures.sbc_overview(results, k),
        figures.bootstrap_forest(results, k),
        figures.scores_by_availability(results, k),
        figures.example_forecasts(results, "cold_known", k),
    ]
    for fig in drawn:
        assert isinstance(fig, Figure)
        assert fig.axes


def test_the_notebook_source_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The jupytext source is a plain script; it must run top to bottom."""
    monkeypatch.chdir(ROOT / "notebooks")
    monkeypatch.setitem(os.environ, "MPLBACKEND", "Agg")
    namespace = runpy.run_path(str(ROOT / "notebooks" / "cold_start_walkthrough.py"))
    assert isinstance(namespace["results"], Results)
