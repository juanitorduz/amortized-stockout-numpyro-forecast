"""Small custom amortized models for cold-start retail forecasting under stockouts.

Importing the package selects the JAX backend for Keras (BayesFlow) before
Keras is imported anywhere else in the process.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

__version__ = "0.1.0"
