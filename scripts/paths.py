"""Paths of the project.

`pyprojroot.here` finds the root from the working directory: the first folder
at or above it with a marker such as ``pyproject.toml``. That is the repository
on the local machine, and ``/project`` in the Modal container.
"""

from pyprojroot import here

ROOT = here()
"""Root of the project."""
