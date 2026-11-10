"""Step 6 (not run here): a time-series foundation-model baseline on the cold-test series.

The sandbox this repository was built in cannot download model weights, so
this script is a documented stub. It scores a zero-shot foundation model on
the same cold-test context windows and realized covariates as step 4, so the
honest comparison can be added where downloads work:

1. Load ``outputs/<preset>/coldstart_forecasts.npz`` (``y_context``,
   ``availability_context``, ``y_test``, ``availability_test``).
2. Run a covariate-aware zero-shot forecaster on each series, for example
   Chronos-2 (past and future covariates) or Chronos-Bolt (univariate), with
   ``availability`` as a known future covariate where supported.
3. Collect ``(n_series, n_samples, horizon)`` sales samples, score them with
   `amortized_stockout.evaluation.metrics.summarize` and the paired bootstrap
   in `amortized_stockout.evaluation.coldstart`, and append a row to
   ``coldstart_scores.parquet``.

What a foundation model will not return, whatever its score: a posterior
over the availability floor and saturation rate, the uncensored demand level,
or a counterfactual full-availability demand forecast derived from a
mechanism. That is the comparison this repository is about; the score on
censored sales is a separate question that this stub leaves open.
"""

from __future__ import annotations


def main() -> None:
    """Explain that the baseline was not run."""
    msg = (
        "The foundation-model baseline is a stub: it needs model weights that the build "
        "environment could not download. See the module docstring for the recipe."
    )
    raise SystemExit(msg)


if __name__ == "__main__":
    main()
