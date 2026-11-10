"""Step 0: build the panel and split it into panel-training and cold-start series.

Reads the long frame (synthetic by default, ``--source huggingface`` for the
public dataset), engineers the features, keeps the top-N series ranked on the
training window, and holds out a share of series the panel model never sees
(split again into cold-validation and cold-test).
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl

from amortized_stockout.data import features, schema
from amortized_stockout.data.loaders import load_fresh_retail_lazyframe, load_synthetic_lazyframe
from amortized_stockout.data.panel import build_panel, save_panel, split_series
from common import parse, setup, write_json

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 0."""
    args = parse(
        "Build the modeling panel.",
        extra=[("--source", {"choices": ["synthetic", "huggingface"], "default": None})],
    )
    cfg, paths = setup(args)
    source = args.source or cfg.source
    if source == "huggingface":
        lf = load_fresh_retail_lazyframe()
    else:
        lf = load_synthetic_lazyframe(cfg.synthetic, cache=paths.long_frame)
    log.info("source=%s rows=%d", source, lf.select(pl.len()).collect().item())

    # The hourly profile is computed on the training window only (no test leakage).
    date_col = pl.col(schema.COL_DATE).str.to_date()
    train_window = lf.filter(date_col < date_col.min() + pl.duration(days=cfg.t_train))
    weights = features.hourly_sales_weights(train_window)
    panel = build_panel(
        lf,
        n_series=cfg.n_series_panel,
        t_train=cfg.t_train,
        launch_date=cfg.launch_date,
        hourly_weights=weights,
    )
    train, cold = split_series(panel, cold_share=cfg.cold_share, seed=cfg.seed)
    cold_val, cold_test = split_series(
        cold, cold_share=1 - cfg.cold_validation_share, seed=cfg.seed + 1
    )
    for name, part in [("train", train), ("cold_validation", cold_val), ("cold_test", cold_test)]:
        save_panel(part, paths.panel(name))
        log.info("%s: %d series, %d stores", name, part.n_series, part.n_stores)
    availability = panel.values(schema.COL_AVAILABILITY)
    write_json(
        paths.root / "data_summary.json",
        {
            "source": source,
            "n_series_panel": panel.n_series,
            "n_stores": panel.n_stores,
            "duration": panel.duration,
            "t_train": panel.t_train,
            "n_train": train.n_series,
            "n_cold_validation": cold_val.n_series,
            "n_cold_test": cold_test.n_series,
            "scale_median": float(np.median(panel.scale())),
            "scale_min": float(panel.scale().min()),
            "scale_max": float(panel.scale().max()),
            "share_days_zero_availability": float((availability == 0).mean()),
            "share_days_availability_above_0_99": float((availability >= 0.99).mean()),
            "hourly_weights_6_22_share": float(weights[6:22].sum()),
            "has_true_demand": panel.has_true_demand,
        },
    )


if __name__ == "__main__":
    main()
