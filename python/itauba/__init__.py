"""Signal correction, unmixing and calibration on observation rows.

Use ``model_methods()`` to find available methods and ``run_model()`` to run one.
See ``docs/python.md`` for array conventions and examples.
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

    Pass the selected method's arguments by keyword. Baselines return corrected
    signals, or the fitted baseline if ``estimate=True``. For FIPPI,
    ``components`` sets the initial candidate count.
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
