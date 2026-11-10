"""Small file helpers shared by the scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    """Save named arrays to a compressed ``.npz`` file.

    Parameters
    ----------
    path
        Destination file.
    arrays
        Arrays keyed by the name they are stored under.
    """
    # ``savez_compressed`` takes the arrays as keyword arguments; the type
    # checker cannot rule out a key named like one of its own parameters.
    np.savez_compressed(path, **arrays)  # ty: ignore[invalid-argument-type]


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load every array of an ``.npz`` file into a dict."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}
