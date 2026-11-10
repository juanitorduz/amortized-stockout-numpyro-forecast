"""Runtime type-checker configuration for the package's jaxtyping import hook.

``src/__init__.py`` installs the jaxtyping import hook with `typechecker`, so
beartype checks every package function at call time and no function needs a
decorator. The configuration turns on the PEP 484 numeric tower, as in
``numpyro_forecast``: an ``int`` satisfies a ``float`` hint, and a ``float``
never satisfies an ``int`` hint.

Keep this module free of function definitions: the hook resolves
``src.typecheck.typechecker`` when the first package function is defined, and
it would try to decorate a function defined here with the typechecker it is
still loading.
"""

from beartype import BeartypeConf, beartype

BEARTYPE_CONF = BeartypeConf(is_pep484_tower=True)
"""The beartype configuration of the package's runtime type checks."""

typechecker = beartype(conf=BEARTYPE_CONF)
"""The decorator the jaxtyping import hook applies to every package function."""
