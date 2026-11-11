"""Tests that the import hook type-checks the functions of every module at call time."""

from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl
import pytest
from jaxtyping import TypeCheckError

from src import amortizer, benchmarks, data, evaluation, inference, model


def _data() -> None:
    data.context_window(pl.DataFrame(), date(2024, 5, 1), "7")  # ty: ignore[invalid-argument-type]


def _model() -> None:
    model.base_prior(log_scale="wide")  # ty: ignore[invalid-argument-type]


def _inference() -> None:
    inference.svi_optimizer(num_steps="many")  # ty: ignore[invalid-argument-type]


def _amortizer() -> None:
    sales, inputs = np.zeros((2, 3), np.float32), np.zeros((4, 2, 3), np.float32)
    amortizer.network_inputs(sales, inputs, k_max=5.5)  # ty: ignore[invalid-argument-type]


def _evaluation() -> None:
    comparison = evaluation.Comparison(0.0, 0.0, 0.0, 1.0)
    evaluation.verdict(comparison, margin="2%")  # ty: ignore[invalid-argument-type]


def _benchmarks() -> None:
    benchmarks.statsforecast_quantiles(pl.DataFrame(), horizon="14")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("call", [_data, _model, _inference, _amortizer, _evaluation, _benchmarks])
def test_a_wrong_argument_type_is_rejected_at_call_time(call: Callable[[], None]) -> None:
    with pytest.raises(TypeCheckError):
        call()


def test_array_shapes_are_checked_against_each_other() -> None:
    sales = np.zeros((3, 2), dtype=np.float32)
    inputs_of_another_window = np.zeros((4, 5, 2), dtype=np.float32)
    with pytest.raises(TypeCheckError):
        amortizer.network_inputs(sales, inputs_of_another_window, k_max=6)
