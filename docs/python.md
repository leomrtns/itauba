# Native Python interface

`import itauba` loads an extension written with the CPython C API. It calls the
same public C functions as a C application; there is no second numerical
implementation, Python-level solver or `ctypes` loader in this package.
Python 3.10 or later is required. NumPy is optional.

## Installation and the C-only alternative

From the source root:

```sh
python -m pip install .
python -m unittest discover -s tests -p 'test_python*.py'
```

Source installation needs a C17 toolchain and Python development headers. Git
is also needed when fetching the Curupixa dependency. The build backend obtains
CMake 3.21 or later when necessary. Wheels build the current Curupixa
`origin/main` so the extension, native dependency and C development files can be
packaged together. CMake prefix builds can explicitly select an installed core
with `-DITAUBA_USE_SYSTEM_CURUPIXA=ON`. To build a wheel with an existing checkout:

```sh
python -m pip install . -Ccmake.define.CURUPIXA_SOURCE_DIR=/path/to/curupixa
```

Build isolation may still need access to the Python build tools. Fully offline
installation requires those tools to be available beforehand. A wheel installs
without compiling or fetching numerical dependencies; the default wheel links
the native libraries statically into the extension. This repository does not
automatically publish wheels to PyPI.

The normal CMake build includes the C library and Python extension. To build
only C, without finding Python or requiring its development headers:

```sh
cmake -S . -B build/c-only -DITAUBA_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF
cmake --build build/c-only --parallel
cmake --install build/c-only --prefix /your/prefix
```

`-DITAUBA_WITH_BAYES=OFF` independently omits the three Bayesian sampler
families. Kalman inference, deterministic fitting and supplied-draw uncertainty
operations remain available. Check `itauba.WITH_BAYES` before using a sampler
in a deliberately reduced Python build.

## Input shapes and storage

Numerical inputs accept rectangular lists/tuples or compatible numerical
buffers. A one-dimensional vector denotes **one observation with several
variables**, so ordinary signal output has shape `(1, p)`. A scalar time series
for Kalman filtering, autocorrelation or block averaging instead has shape
`(n, 1)`: use `[[y0], [y1], ...]`.

Matrices are observation-by-variable and row-major. Buffer inputs can be
strided; supported native integer, single-precision and double-precision
formats are converted to doubles. Inputs are copied before numerical work
releases the GIL. This costs memory but prevents subsequent Python mutations
from changing a running calculation. Applications using threads outside Python
must still synchronise mutation while that initial copy is being made.

Each returned `itauba.Array` owns independent, read-only double storage. `Matrix`
is an alias for this type. It exposes `.shape`, `.tolist()`, scalar tuple
indexing and the buffer protocol. Compound calculations return dictionaries of
arrays, metadata and reports. Array dimensions for posterior draws are explicit;
they are not silently averaged or aligned.

```python
import itauba

scaled = itauba.normalise([[1, 2, 3], [3, 2, 1]], method="sum")
print(scaled.shape)       # (2, 3)
print(scaled.tolist())    # Independent ordinary Python lists.
view = memoryview(scaled)
assert view.readonly
```

With NumPy installed, `numpy.asarray(scaled)` gives a read-only view that keeps
its owner alive. Use `.copy()` if writable data is needed. Deleting the original
Python result variable does not invalidate a live memoryview or NumPy view.
Never free a Python array's data through the C API.

## Functions and controls

`itauba.run_model(method, /, x, **options)` selects corrections, extraction, unmixing, calibration, Kalman filtering and Bayesian models by name. `itauba.model_methods()` lists the available names in the imported build. Pass the selected convenience function's options as keywords. For example, `itauba.run_model("nnls", x, references=s)` and `itauba.run_model("fcls", x, references=s)` fit the same references with different constraints. See the [model catalogue](models.md) for all selectors.

`help(itauba.function_name)` documents every native function's signature, shapes,
options and return fields. The Python names omit the C `ita_` prefix. For
equations, stopping units and scientific limitations, the corresponding C
guides apply unchanged:

| Python operations | Contract and interpretation |
| --- | --- |
| Normalisation, resampling, differences, SG, baseline/background and spike correction | [Python signals reference](python-signals.md), [signals](signals.md), [smoothing](smoothing.md) |
| PCA, extraction, metrics, fitting, MCR, PLS1 and generic draw operations | [Python analysis reference](python-analysis.md) |
| Kalman filtering/smoothing/paths and all three Bayesian model families | [Python model reference](python-models.md) |
| Storage, QR and seeded local draws | `help(itauba.Array)`, `help(itauba.lstsq)`, native RNG docstrings |

Option dictionaries are model-specific and reject unknown keys. Controls use
`max_iter`, `abs_tol` and `rel_tol`, with the same exact meaning and units as the
C operation. Retained results include stopping reports with integer `reason`,
completed `iterations` and final `objective`. Consult the algorithm guide before
choosing tolerances: an SVD correlation, an RSS and a parameter change are
different quantities.

## Recoverable failures

Argument conversion errors raise ordinary Python exceptions such as `TypeError`
or `ValueError`. Allocation failures raise `MemoryError`. Other C numerical
failures raise `itauba.Error`, carrying `.status`,
`.report` and `.result` where available. `itauba.ConvergenceError` is its
subclass for an iteration limit or an unacceptable objective increase. If the C
algorithm retains a valid final iterate, it is available as `error.result`.
Failure never becomes silent success, and the calling program decides what to
do next:

```python
try:
    result = itauba.fit([[0.4, 0.6]], [[1, 0], [0, 1]], method="fcls")
except itauba.ConvergenceError as error:
    print(error.status, error.report)
    result = error.result  # Inspect before deciding whether it is acceptable.
```

Python propagation callbacks run with the GIL. Their original exceptions abort
the calculation and propagate to the caller; failed draws are not discarded.
Numerical operations do not change logging policy, print a coloured prompt or
terminate the process. Those decisions belong to the application.

## Uncertainty and reproducibility

Bayesian functions return retained draws and model-specific metadata. Running a
schedule does not establish MCMC convergence; use diagnostics and inspect
multiple chains. Free factors require scientifically defensible alignment and
identifiability assumptions before averaging. Selection frequencies from matrix
draws describe the supplied uncertainty model, not probabilities of physical
purity. Credible intervals depend on the likelihood and priors.

Seed arguments initialise local state. Independent calls do not share a hidden
stream. The shared Curupixa SplitMix primitives preserve Itauba's existing seeded
sequences within a fixed numerical environment; cross-platform bitwise equality
of transcendental functions is not guaranteed.

## Calling C from another extension

The Python package complements the documented public C ABI. C/C++ extension
authors can use those headers and link `itauba::itauba`; Python objects never
enter the numerical API. Wheels also install headers, static archives and CMake
metadata below the package's `native` directory:

```sh
python -c 'import itauba; print(itauba.get_include())'
python -c 'import itauba; print(itauba.get_cmake_prefix())'
```

Pass that prefix through `CMAKE_PREFIX_PATH` to an external CMake consumer.
It carries `curupixa::core` transitively. A program using tree algorithms must
also link the appropriate Curupixa domain target. Installed archives are for
the wheel's platform and architecture, not a cross-compilation SDK. The public
C API, rather than private extension symbols or capsules, is the integration
boundary.
