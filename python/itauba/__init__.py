"""Signal correction, unmixing and uncertainty through Itauba's native C API.

Vectors are interpreted as one-row matrices. Matrices have observations in rows
and variables in columns. Inputs are copied, numerical work releases the GIL,
and results are immutable owned :class:`Array` objects supporting the buffer
protocol. Use ``result.tolist()`` or, optionally, ``numpy.asarray(result)``.

Numerical errors raise :class:`Error`. :class:`ConvergenceError` retains any
valid final iterate in ``error.result`` and stopping information in
``error.report``. A completed MCMC schedule does not establish convergence.

See ``docs/python.md`` for option dictionaries, dimensions and full examples.
"""

from ._native import *
from enum import IntEnum as _IntEnum

__version__ = "0.1.0"


class Status(_IntEnum):
    """Recoverable C status values, also available as ``error.status``."""

    OK = 0
    INVALID = 1
    ALLOC = 2
    OVERFLOW = 3
    RANK = 4
    NUMERIC = 5
    CONVERGENCE = 6
    INCREASE = 7


class StopReason(_IntEnum):
    """Algorithm-specific stopping reasons in report dictionaries."""

    NONE = 0
    ABSOLUTE = 1
    RELATIVE = 2
    LIMIT = 3
    NUMERIC = 4
    INCREASE = 5
    DIRECT = 6


def get_include():
    """Return the native C header directory shipped with the installed wheel."""
    from pathlib import Path

    return str(Path(__file__).resolve().parent / "native" / "include")


def get_cmake_prefix():
    """Return the wheel's CMake search prefix containing Itauba and Curupixa."""
    from pathlib import Path

    return str(Path(__file__).resolve().parent / "native")
