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

from . import _native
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


_available_models = frozenset(model_methods())
_baselines = frozenset(("asls", "arpls", "airpls", "polynomial", "rubberband", "opening"))
_extractors = frozenset(("nfindr", "atgp", "ppi"))
_fixed_fits = frozenset(("ucls", "nnls", "fcls"))
_model_aliases = {
    "spline": "spline_fit",
    "kalman": "kalman_filter",
    "bayes": "bayes_fit",
    "bayes_extended": "bayes_extended_fit",
}


def _run_baseline(method, x, /, *, axis=None, options=None, estimate=False):
    if options is not None and not isinstance(options, dict):
        raise TypeError("options must be a dict or None")
    if options is not None and "method" in options:
        raise TypeError("choose the baseline method in run_model's first argument")
    settings = dict(options or {}, method=method)
    operation = baseline if estimate else baseline_correct
    return operation(x, axis=axis, options=settings)


def run_model(method, /, x, **options):
    """Run a correction, extraction, calibration or fit on observation rows.

    ``model_methods()`` lists the selectors in this build. Pass method-specific
    parameters by keyword using the corresponding native function's signature.
    Baseline selectors return corrected signals by default. Pass ``estimate=True``
    to return the fitted baselines. For FIPPI, ``components`` sets the initial
    candidate count. Results and retained iterates follow the native function's
    contract.
    """
    if not isinstance(method, str):
        raise TypeError("method must be a name from model_methods()")
    if method not in _available_models:
        raise ValueError(f"model {method!r} is unavailable. See model_methods().")
    if method in _baselines:
        return _run_baseline(method, x, **options)
    if method in _extractors:
        return extract(x, method=method, **options)
    if method in _fixed_fits:
        return fit(x, method=method, **options)
    if method == "fippi" and "components" in options:
        return fippi(x, initial_components=options.pop("components"), **options)
    operation = getattr(_native, _model_aliases.get(method, method))
    return operation(x, **options)


def get_include():
    """Return the native C header directory shipped with the installed wheel."""
    from pathlib import Path

    return str(Path(__file__).resolve().parent / "native" / "include")


def get_cmake_prefix():
    """Return the wheel's CMake search prefix containing Itauba and Curupixa."""
    from pathlib import Path

    return str(Path(__file__).resolve().parent / "native")
