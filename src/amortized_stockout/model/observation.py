"""The observation model shared by the panel model and the single-series simulator.

Sales on the scaled axis are ``f_t (level_t + c_t) + eps_t`` with the floored
saturating availability factor ``f_t`` (`availability_factor`) and noise sd
``f_t sigma + BASAL_NOISE`` (`noise_sd`): proportional to the availability
factor, so a sold-out day is not forced to look like a noisy normal day, plus
a small constant floor. Both models import these definitions, so the panel
fit and the simulator cannot drift apart.
"""

import jax.numpy as jnp
from jaxtyping import Float

from amortized_stockout.typing import Array, ArrayLike, typechecked

BASAL_NOISE: float = 0.02
"""Constant part of the observation noise sd on the scaled axis."""


@typechecked
def availability_factor(
    availability: Float[ArrayLike, "..."] | float,
    b_avail: Float[ArrayLike, "..."] | float,
    floor: Float[ArrayLike, "..."] | float,
) -> Float[Array, "..."]:
    r"""Multiplicative availability factor with a floor and unit value at full availability.

    .. math::

        f(a) = \phi + (1 - \phi) \frac{1 - e^{-b a}}{1 - e^{-b}}

    The factor equals ``floor`` at zero availability and exactly ``1`` at
    availability ``1``; ``b_avail`` sets the curvature (the purchase-opportunity
    intensity of a random-encounter model). The ratio is computed with
    ``expm1`` to avoid cancellation for small ``b_avail``. Inputs broadcast
    together under NumPy rules.

    Parameters
    ----------
    availability
        Sales-weighted availability in ``[0, 1]``.
    b_avail
        Positive saturation rate.
    floor
        Factor at zero availability, in ``(0, 1)``.

    Returns
    -------
    Float[Array, "..."]
        The availability factor, broadcast shape of the inputs.
    """
    saturation = jnp.expm1(-b_avail * availability) / jnp.expm1(-b_avail)
    return jnp.asarray(floor + (1.0 - floor) * saturation)


def noise_sd(
    factor: Float[ArrayLike, "..."], sigma: Float[ArrayLike, "..."] | float
) -> Float[Array, "..."]:
    """Observation noise sd ``factor * sigma + BASAL_NOISE``."""
    return jnp.asarray(factor) * sigma + BASAL_NOISE
