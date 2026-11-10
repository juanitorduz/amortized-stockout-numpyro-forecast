"""Step 1: the panel and the two cold-start splits.

Every series of ``new_store_count`` stores is held out entirely
(``cold_new``: stores the panel never saw); of the remaining series a share
is held out per store, always leaving a sibling in the panel (``cold_known``);
the rest is the panel-training set. Synthetic data keep the generator's
per-series truth next to the long frame.
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl

from amortized_stockout.data import features, schema
from amortized_stockout.data.loaders import load_fresh_retail_lazyframe, load_synthetic_lazyframe
from amortized_stockout.data.panel import (
    build_panel,
    save_panel,
    split_by_store,
    split_series_keep_siblings,
)
from common import parse, setup, write_json

log = logging.getLogger(__name__)


def main() -> None:
    """Run step 1."""
    cfg, paths = setup(parse("Build the panel and the cold-start splits."))
    if cfg.source == "huggingface":
        lf = load_fresh_retail_lazyframe()
    else:
        lf = load_synthetic_lazyframe(cfg.synthetic, cache=paths.long_frame)
    date_col = pl.col(schema.COL_DATE).str.to_date()
    train_window = lf.filter(date_col < date_col.min() + pl.duration(days=cfg.t_train))
    panel = build_panel(
        lf,
        n_series=cfg.n_series_panel,
        t_train=cfg.t_train,
        launch_date=cfg.launch_date,
        hourly_weights=features.hourly_sales_weights(train_window),
    )
    rest, cold_new = split_by_store(panel, n_stores=cfg.new_store_count, seed=cfg.seed)
    train, cold_known = split_series_keep_siblings(
        rest, cold_share=cfg.known_store_share, seed=cfg.seed
    )
    for name, part in [("train", train), ("cold_known", cold_known), ("cold_new", cold_new)]:
        save_panel(part, paths.panel(name))
        log.info("%s: %d series, %d stores", name, part.n_series, part.n_stores)
    train_stores = np.asarray([train.store_ids[i] for i in train.store_index])
    known_stores = np.asarray([cold_known.store_ids[i] for i in cold_known.store_index])
    siblings = np.asarray([(train_stores == s).sum() for s in known_stores])
    availability = panel.values(schema.COL_AVAILABILITY)
    write_json(
        paths.data_summary,
        {
            "source": cfg.source,
            "n_series_panel": panel.n_series,
            "n_stores": panel.n_stores,
            "duration": panel.duration,
            "t_train": panel.t_train,
            "horizon": panel.horizon,
            "n_train": train.n_series,
            "n_train_stores": train.n_stores,
            "n_cold_known": cold_known.n_series,
            "n_cold_new": cold_new.n_series,
            "n_cold_new_stores": cold_new.n_stores,
            "cold_known_siblings_median": float(np.median(siblings)),
            "scale_median": float(np.median(panel.scale())),
            "share_days_severe_stockout": float((availability < 0.5).mean()),
            "share_days_in_stock": float((availability >= 0.9).mean()),
            "has_true_demand": panel.has_true_demand,
        },
    )


if __name__ == "__main__":
    main()
