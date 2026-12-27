"""Amortized cold-start forecasts of retail demand under stockouts."""

import os

# BayesFlow runs on Keras, and Keras reads its backend once, at its first import.
os.environ.setdefault("KERAS_BACKEND", "jax")

from beartype import BeartypeConf, beartype
from jaxtyping import install_import_hook

typechecker = beartype(conf=BeartypeConf(is_pep484_tower=True))
"""The decorator that the import hook applies to every function of the package.

It turns on the PEP 484 numeric tower, as ``numpyro_forecast`` does: an ``int`` satisfies a
``float`` hint, and a ``float`` never satisfies an ``int`` hint.
"""

# The hook reads `typechecker` from the package at the first function, so it is defined above.
with install_import_hook("src", "src.typechecker"):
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
