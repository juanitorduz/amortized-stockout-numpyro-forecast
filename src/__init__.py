"""Amortized cold-start forecasts of retail demand under stockouts."""

import os

# BayesFlow runs on Keras, and Keras reads its backend once, at its first import.
os.environ.setdefault("KERAS_BACKEND", "jax")

from jaxtyping import install_import_hook

with install_import_hook("src", "src.typecheck.typechecker"):
    # First inside the block: the hook resolves its typechecker by attribute access on the
    # package when the first function is defined.
    import src.typecheck  # noqa: F401

    # isort: split
    # A module is only type-checked at runtime if it is imported inside this block.
    from src import (  # noqa: F401
        amortizer,
        benchmarks,
        data,
        evaluation,
        inference,
        model,
        names,
        schemas,
        types,
    )
