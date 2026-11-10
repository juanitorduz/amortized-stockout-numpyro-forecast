"""Shared type aliases and the runtime type-checking decorator.

Every public function that touches arrays is decorated with `typechecked`,
which combines `jaxtyping.jaxtyped` (shape and dtype annotations such as
``Float[Array, " time series"]``) with `beartype` (plain Python annotations).
Dimension names are checked for consistency within one call, so a function
annotated with ``" duration n_series"`` on two arguments fails loudly when the
two disagree.
"""

from collections.abc import Callable

import jax
import numpy as np
from beartype import beartype
from jaxtyping import jaxtyped

Array = jax.Array
"""A JAX array (including tracers under ``jit`` / ``vmap``)."""

ArrayLike = jax.Array | np.ndarray
"""A JAX or NumPy array; used where host-side NumPy inputs are accepted."""

Key = jax.Array
"""A JAX PRNG key (``jax.random.key`` or legacy ``PRNGKey``)."""


def typechecked[F: Callable[..., object]](fn: F) -> F:
    """Enable jaxtyping shape checks and beartype runtime checks on ``fn``.

    Parameters
    ----------
    fn
        The function to decorate.

    Returns
    -------
    F
        The same function wrapped with ``jaxtyped(typechecker=beartype)``.
    """
    return jaxtyped(typechecker=beartype)(fn)
