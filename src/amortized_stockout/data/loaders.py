"""Sources of the long frame: the public dataset or the synthetic stand-in."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from amortized_stockout.data.synthetic import SyntheticConfig, generate_synthetic

HF_REPO_ID: str = "Dingdong-Inc/FreshRetailNet-50K"
HF_FILENAME: str = "data/train.parquet"


def load_fresh_retail_lazyframe() -> pl.LazyFrame:
    """Download (or reuse the cached) FreshRetailNet-50K training split and scan it lazily.

    Returns
    -------
    pl.LazyFrame
        The 4.5M-row long frame, scanned lazily so aggregations stream.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, repo_type="dataset")
    return pl.scan_parquet(path)


def truth_path(cache: str | Path) -> Path:
    """Path of the per-series truth frame cached next to the long frame."""
    cache = Path(cache)
    return cache.with_name(cache.stem + "_truth.parquet")


def load_synthetic_lazyframe(cfg: SyntheticConfig, cache: str | Path | None = None) -> pl.LazyFrame:
    """Generate the synthetic long frame (optionally caching it, and its truth, as parquet).

    Parameters
    ----------
    cfg
        Generator settings.
    cache
        Parquet path to write the frame to (and to reuse when it exists); the
        per-series truth is written next to it (see `truth_path`).

    Returns
    -------
    pl.LazyFrame
        The synthetic long frame.
    """
    if cache is not None and Path(cache).exists():
        return pl.scan_parquet(cache)
    frame, truth = generate_synthetic(cfg)
    if cache is not None:
        frame.write_parquet(cache)
        truth.write_parquet(truth_path(cache))
    return frame.lazy()
