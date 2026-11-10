"""Tests for the quantile reduction, the scores and the paired comparisons."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from numpyro_forecast.metrics import crps_empirical

from src.data import QUANTILE_COLUMNS, QUANTILES
from src.evaluation import (
    Comparison,
    paired_bootstrap,
    quantile_forecast,
    score_forecasts,
    verdict,
)

DAYS = [date(2024, 6, 1) + timedelta(days=d) for d in range(3)]


def _point_forecast(value: float, unique_id: str = "a", method: str = "m") -> pl.DataFrame:
    draws = np.full((10, 1, 1), value)
    return quantile_forecast(draws, [unique_id], DAYS[:1], method)


def _actuals(y: float, unique_id: str = "a") -> pl.DataFrame:
    return pl.DataFrame({"unique_id": [unique_id], "ds": DAYS[:1], "y": [y]})


def test_quantile_forecast_lays_out_series_then_days_and_clips_at_zero() -> None:
    draws = np.zeros((50, 3, 2))
    draws[:, :, 0] = np.array([1.0, 2.0, 3.0])
    draws[:, :, 1] = np.array([10.0, 20.0, -5.0])
    frame = quantile_forecast(draws, ["a", "b"], DAYS, "m")

    assert frame["unique_id"].to_list() == ["a"] * 3 + ["b"] * 3
    assert frame["ds"].to_list() == DAYS * 2
    assert frame["q50"].to_list() == [1.0, 2.0, 3.0, 10.0, 20.0, 0.0]


def test_quantile_forecast_takes_the_quantiles_over_the_draws() -> None:
    draws = np.linspace(0.0, 100.0, 1_001)[:, None, None]
    frame = quantile_forecast(draws, ["a"], DAYS[:1], "m")
    np.testing.assert_allclose(
        frame.select(QUANTILE_COLUMNS).row(0), 100.0 * np.asarray(QUANTILES), atol=1e-6
    )


@pytest.mark.parametrize(("forecast", "y"), [(4.0, 4.0), (4.0, 9.5), (4.0, 0.0)])
def test_the_score_of_a_point_forecast_is_its_absolute_error(forecast: float, y: float) -> None:
    scores = score_forecasts(_point_forecast(forecast), _actuals(y))
    assert scores["crps"].item() == pytest.approx(abs(forecast - y))


def test_the_score_tracks_the_sample_crps_of_normal_draws() -> None:
    rng = np.random.default_rng(0)
    draws = rng.normal(50.0, 5.0, size=(20_000, 1, 1))
    observed = np.linspace(40.0, 60.0, 9)
    ratios = []
    for y in observed:
        approximate = score_forecasts(quantile_forecast(draws, ["a"], DAYS[:1], "m"), _actuals(y))
        exact = float(crps_empirical(draws[:, 0, 0], np.asarray(y, dtype=np.float32)))
        ratios.append(approximate["crps"].item() / exact)

    assert 1.0 < np.mean(ratios) < 1.10


@pytest.mark.parametrize(
    ("y", "covered", "pit"),
    [(0.0, False, 0), (5.0, True, 0), (51.0, True, 10), (95.0, True, 18), (99.0, False, 19)],
)
def test_coverage_and_pit_count_the_levels_below_the_sales(
    y: float, covered: bool, pit: int
) -> None:
    draws = np.linspace(0.0, 100.0, 1_001)[:, None, None]
    scores = score_forecasts(quantile_forecast(draws, ["a"], DAYS[:1], "m"), _actuals(y))
    assert (scores["covered"].item(), scores["pit"].item()) == (covered, pit)


def test_sales_at_zero_tie_with_the_quantiles_clipped_at_zero() -> None:
    draws = np.linspace(-50.0, 50.0, 1_001)[:, None, None]
    scores = score_forecasts(quantile_forecast(draws, ["a"], DAYS[:1], "m"), _actuals(0.0))
    assert (scores["pit"].item(), scores["pit_ties"].item()) == (0, 10)
    positive = score_forecasts(quantile_forecast(draws, ["a"], DAYS[:1], "m"), _actuals(1.0))
    assert (positive["pit"].item(), positive["pit_ties"].item()) == (10, 0)


def test_score_forecasts_rejects_a_forecast_without_observed_sales() -> None:
    with pytest.raises(ValueError, match="observed sales"):
        score_forecasts(_point_forecast(1.0, unique_id="a"), _actuals(1.0, unique_id="b"))


def _scores(values: dict[str, np.ndarray], num_products: int = 4) -> pl.DataFrame:
    num_cells = len(next(iter(values.values())))
    cells = np.arange(num_cells)
    return pl.concat(
        pl.DataFrame(
            {
                "method": method,
                "unique_id": [f"s{i}" for i in cells],
                "product_id": cells % num_products,
                "ds": DAYS[0],
                "crps": crps,
            }
        )
        for method, crps in values.items()
    )


def test_identical_scores_give_a_zero_interval() -> None:
    crps = np.random.default_rng(0).uniform(1.0, 2.0, 40)
    comparison = paired_bootstrap(_scores({"a": crps, "b": crps}), "a", "b", n_resamples=500)
    assert (comparison.difference, comparison.low, comparison.high) == (0.0, 0.0, 0.0)
    assert comparison.reference == pytest.approx(crps.mean())


@pytest.mark.parametrize(("shift", "expected"), [(0.3, "worse"), (-0.3, "better")])
def test_a_shifted_score_is_detected(shift: float, expected: str) -> None:
    rng = np.random.default_rng(1)
    reference = rng.uniform(1.0, 2.0, 60)
    scores = _scores({"a": reference + shift + rng.normal(0.0, 0.05, 60), "b": reference})
    comparison = paired_bootstrap(scores, "a", "b", n_resamples=2_000)

    assert comparison.difference == pytest.approx(shift, abs=0.03)
    assert comparison.low < comparison.difference < comparison.high
    assert verdict(comparison) == expected


def test_the_interval_does_not_depend_on_the_order_of_the_rows() -> None:
    rng = np.random.default_rng(3)
    scores = _scores({"a": rng.uniform(1.0, 2.0, 60), "b": rng.uniform(1.0, 2.0, 60)})
    shuffled = scores.sample(fraction=1.0, shuffle=True, seed=4)
    assert paired_bootstrap(shuffled, "a", "b", n_resamples=500) == paired_bootstrap(
        scores, "a", "b", n_resamples=500
    )


def test_only_cells_scored_for_both_methods_are_compared() -> None:
    scores = _scores({"a": np.array([1.0, 1.0, 9.0]), "b": np.array([2.0, 2.0, 2.0])})
    shared = scores.filter(~((pl.col("method") == "b") & (pl.col("unique_id") == "s2")))
    comparison = paired_bootstrap(shared, "a", "b", n_resamples=200)
    assert comparison.difference == pytest.approx(-1.0)

    with pytest.raises(ValueError, match="share no scored cell"):
        paired_bootstrap(scores.filter(pl.col("method") == "a"), "a", "b")


def test_a_single_cluster_cannot_be_resampled() -> None:
    scores = _scores({"a": np.ones(5), "b": np.ones(5)}, num_products=1)
    with pytest.raises(ValueError, match="at least two values of 'product_id'"):
        paired_bootstrap(scores, "a", "b", cluster="product_id")


def test_resampling_products_widens_the_interval_when_their_series_move_together() -> None:
    rng = np.random.default_rng(2)
    product_effect = np.repeat(rng.normal(0.0, 1.0, 6), 20)
    reference = np.full(120, 5.0)
    scores = _scores(
        {"a": reference + product_effect, "b": reference}, num_products=1
    ).with_columns((pl.int_range(pl.len()).over("method") // 20).alias("product_id"))
    by_series = paired_bootstrap(scores, "a", "b", n_resamples=2_000)
    by_product = paired_bootstrap(scores, "a", "b", cluster="product_id", n_resamples=2_000)

    assert by_product.difference == pytest.approx(by_series.difference)
    assert by_product.high - by_product.low > 2.0 * (by_series.high - by_series.low)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (-0.5, -0.1, "better"),
        (0.3, 0.5, "worse"),
        (-0.1, 0.1, "not worse"),
        (0.05, 0.15, "not worse"),
        (-0.1, 0.3, "undecided"),
    ],
)
def test_verdict_follows_the_rule_with_a_two_percent_margin(
    low: float, high: float, expected: str
) -> None:
    comparison = Comparison(difference=(low + high) / 2, low=low, high=high, reference=10.0)
    assert verdict(comparison) == expected
