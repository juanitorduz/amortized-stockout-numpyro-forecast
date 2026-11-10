"""v2 step 0: panel plus the two cold-start splits (known store, new store).

Every series of ``new_store_count`` stores is held out entirely (new-store
cold start); of the remaining series a share is held out per store as
known-store cold start, always leaving at least one sibling of the store in
the panel; the rest is the panel-training set. The synthetic truth is kept
next to the data.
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
    """Run v2 step 0."""
    args = parse(
        "Build the v2 panel and cold-start splits.",
        extra=[("--source", {"choices": ["synthetic", "huggingface"], "default": None})],
    )
    cfg, paths = setup(args)
    source = args.source or cfg.source
    if source == "huggingface":
        lf = load_fresh_retail_lazyframe()
    else:
        lf = load_synthetic_lazyframe(cfg.synthetic, cache=paths.long_frame)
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
    rest, cold_new = split_by_store(panel, n_stores=cfg.new_store_count, seed=cfg.seed)
    train, cold_known = split_series_keep_siblings(
        rest, cold_share=cfg.known_store_share, seed=cfg.seed
    )
    for name, part in [("train", train), ("cold_known", cold_known), ("cold_new", cold_new)]:
        save_panel(part, paths.panel(name))
        log.info("%s: %d series, %d stores", name, part.n_series, part.n_stores)
    cold_stores = np.asarray([cold_known.store_ids[i] for i in cold_known.store_index])
    known_in_train = np.isin(cold_stores, train.store_ids).mean()
    train_stores = np.asarray([train.store_ids[i] for i in train.store_index])
    siblings = np.asarray([(train_stores == s).sum() for s in cold_stores])
    write_json(
        paths.root / "data_summary.json",
        {
            "source": source,
            "n_series_panel": panel.n_series,
            "n_stores": panel.n_stores,
            "duration": panel.duration,
            "t_train": panel.t_train,
            "n_train": train.n_series,
            "n_train_stores": train.n_stores,
            "n_cold_known": cold_known.n_series,
            "share_cold_known_in_train_store": float(known_in_train),
            "cold_known_siblings_histogram": {
                str(k): int(v)
                for k, v in zip(*np.unique(siblings, return_counts=True), strict=True)
            },
            "n_cold_new": cold_new.n_series,
            "n_cold_new_stores": cold_new.n_stores,
            "scale_median": float(np.median(panel.scale())),
            "has_true_demand": panel.has_true_demand,
        },
    )


if __name__ == "__main__":
    main()
