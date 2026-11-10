"""Shared command-line plumbing for the scripts."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "jax")

from amortized_stockout.config import PRESETS, Config, Paths


def parse(
    description: str, *, extra: list[tuple[str, dict[str, Any]]] | None = None
) -> argparse.Namespace:
    """Parse the common arguments (``--preset``, ``--output-dir``) plus any extras."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="final")
    parser.add_argument("--output-dir", default="outputs")
    for flag, kwargs in extra or []:
        parser.add_argument(flag, **kwargs)
    return parser.parse_args()


def setup(args: argparse.Namespace) -> tuple[Config, Paths]:
    """Resolve the preset and its output paths; configure logging."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("jax").setLevel(logging.WARNING)
    cfg = PRESETS[args.preset]
    return cfg, Paths.for_config(cfg, args.output_dir)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with indentation."""
    path.write_text(json.dumps(payload, indent=2, default=float))


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file."""
    return json.loads(path.read_text())
