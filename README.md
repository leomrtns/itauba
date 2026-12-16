# Itauba

Itauba is a C99 library for signal correction, unmixing and spectral calibration. Its inputs are ordinary vectors and dense observation-by-variable matrices. A row can be a time series, a spectrum or another measured signal; an image, spatial grid and persistent dataset object are never required.

Itauba offers a C API and a native CPython package. Both use the same numerical
implementation. Shared QR, SVD and explicit-state random primitives come from
the MIT-licensed [Curupixa foundation](https://github.com/leomrtns/curupixa);
Itauba does not link its phylogenetics or species-tree libraries. No BLAS,
LAPACK or ATLAS installation is needed. Bayesian samplers are optional. The
licence is [MIT](LICENSE).

The default build includes Python; a C-only build needs no Python development
installation. See [Python usage and ownership](docs/python.md) and
[the dependency split](docs/architecture.md#shared-foundation).

Start with the [model catalogue](docs/models.md) to compare algorithms, the [spectral tutorial](docs/spectral-tutorial.md) to see a worked example with figures, or the [shared-library guide](docs/dynamic-library.md) to link a C application. The [documentation entry point](docs/README.md) also works as Markdown on GitHub. To browse the Docsify site locally, run `python3 -m http.server --directory docs 8000` and open `http://localhost:8000/`.

## Choose the header for your task

One task needs one header; its common types are already included. Use several
headers only when your program calls several domains, or `<itauba.h>` when you
want every declaration. None of these includes executes or links a sampler.

| What your code does | Include |
| --- | --- |
| Choose a correction, fitting, calibration or posterior model at runtime | `<itauba/model.h>` |
| Matrix storage, QR least squares or local RNG | `<itauba/core.h>` |
| Correct or smooth each row signal, including LOWESS/splines | `<itauba/signal.h>` |
| Integrate/compare signals, PCA, select components, summarise ordered rows | `<itauba/analysis.h>` |
| Fit references or run classical or ridge-regularised MCR | `<itauba/unmix.h>` |
| Predict a labelled response from spectra | `<itauba/calibration.h>` |
| Filter/smooth states over ordered observation rows | `<itauba/kalman.h>` |
| Sample factor, baseline or uncertain-reference posteriors | `<itauba/bayes.h>` |
| Summarise or propagate supplied draws | `<itauba/uncertainty.h>` |

For example, baseline correction alone uses `signal.h`; a correction → component
selection → fitting pipeline uses `signal.h`, `analysis.h` and `unmix.h`.
[`examples/workflow.c`](examples/workflow.c) shows that complete array-based
workflow, ownership and cleanup without Bayesian code or file parsing.
The old extension headers remain compatibility wrappers; new code does not
need to choose among them. See [module choices](docs/architecture.md), the
[complete function index](docs/api-index.md), [call contracts](docs/api.md) and
[cost/reuse guidance](docs/performance.md).

The native package has its own [Python API guide](docs/python.md),
[build and ownership validation](docs/validation-native.md), and a
[standalone Python example](examples/python_native.py).

Public headers live in `include/itauba/`; implementation and private headers
live in `src/`. Split implementations carry their module prefix, such as
`signal_baseline.c` and `analysis_selection.c`. Header/source comments and the
[generated source map](docs/source-map.md) show which files implement each
public interface. The common entry point uses the same specialised solvers.

The [shared C layout guide](docs/c-style.md) explains the wider code/comments,
compact control flow and reproducible formatter command used in both projects.

## Build and install

The default build provides the C library and a native CPython package. It needs
a C17 compiler, CMake 3.21 or later, and Python 3.10 or later with development
headers. Numerical work uses Curupixa's portable core. CMake fetches the current
Curupixa `origin/main` on configure by default. There is no NumPy, SciPy, BLAS or LAPACK
runtime requirement.
Itauba's public C headers remain usable by C99 and C++ callers; Curupixa's
implementation sets the build's compiler requirement.

For Python installation into the active environment:

```sh
python -m pip install .
```

This builds an extension and installs the C headers, static libraries and build
metadata inside the Python package. `itauba.get_include()` and
`itauba.get_cmake_prefix()` locate them for C consumers. Source builds need Git
and network access for the dependency fallback; an existing Curupixa checkout
can be supplied with `-Ccmake.define.CURUPIXA_SOURCE_DIR=/path/to/curupixa`.
Installed wheels need neither a compiler nor a separately installed Curupixa.
Wheels always use static native dependencies; `BUILD_SHARED_LIBS=ON` is supported
by normal CMake prefix builds rather than wheel builds.

For a normal prefix installation, or a C-only build:

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --parallel 2
ctest --test-dir build/cmake --output-on-failure
cmake --install build/cmake --prefix /path/to/prefix

# This configuration requires no Python development files or interpreter.
cmake -S . -B build/c-only -DITAUBA_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF
cmake --build build/c-only --parallel 2
```

A checkout from `git clone --recursive https://github.com/leomrtns/itauba.git`
builds with the same commands. CMake fetches Curupixa separately during
configuration. Run configure again when you want to refresh the dependency in
an existing CMake build. Use `-DCURUPIXA_SOURCE_DIR=/path/to/curupixa` to build
from an existing checkout as supplied. To select an installed core explicitly,
set `-DITAUBA_USE_SYSTEM_CURUPIXA=ON` and add its prefix to `CMAKE_PREFIX_PATH`. Add `-DBUILD_SHARED_LIBS=ON` for shared
libraries; static is the default. POSIX text examples default off on Windows and
can be disabled elsewhere with `-DITAUBA_BUILD_EXAMPLES=OFF`. CMake consumers use
`find_package(itauba CONFIG REQUIRED)` and link `itauba::itauba`; the exported
target supplies the required Curupixa core dependency.

The GNU Make frontend is intended for Unix systems with an ELF linker. It uses
CMake to prepare the same Curupixa core and, by default, the Python extension.
Make checks for a new upstream commit when building linked targets.

```sh
make -j2
make check
make check-install
make sanitize
```

Use `make WITH_PYTHON=0` for a C-only build, and pass
`CURUPIXA_SOURCE_DIR=/path/to/curupixa` for an offline dependency checkout.
`build/libitauba.a` and `build/libitauba.so` are the static and shared libraries.
`make check-install` builds external C/C++ consumers against a local installation.
`make check` also checks headers, compatibility includes and minimal static
dependencies. The sanitizer target uses a separate build directory. C++ is
needed only for C++ consumer checks. Python is used for `make check-docs`;
the independent numerical reference checks additionally use NumPy and SciPy:

```sh
python3 -m pip install numpy scipy
make check-python
```

Choose the installation prefix explicitly when the system default is unsuitable:

```sh
make install PREFIX=/path/to/prefix
PKG_CONFIG_PATH=/path/to/prefix/lib/pkgconfig pkg-config --cflags --libs itauba
```

`DESTDIR` is supported for staged installations. A C executable using shared
libraries still needs the platform's usual loader configuration or a run path.
Python wheels use static native dependencies and need no loader configuration.
Linux builds are verified in the cloud; Windows and macOS builds are exercised
by CI and should be assessed using their actual results.

To omit the Bayesian sampler implementations, use `make BUILD=build/deterministic WITH_BAYES=0`, or configure CMake with `-DITAUBA_WITH_BAYES=OFF`. Deterministic corrections, factorisation, Kalman operations and generic draw propagation remain available. [The module guide](docs/architecture.md) describes include dependencies, static linking and the checks selected by each build.

## Use the library

Use [the common model API](docs/models.md#run-a-model-in-c) or Python
`itauba.run_model` to switch among algorithms. The following specialised call
shows the matrix ownership convention for a small C program.

```c
#include <itauba/signal.h>

int main(void)
{
  const double signal[] = {2, 3, 4, 3, 2};
  ita_matrix *normalised = NULL;
  ita_status status = ita_normalise(signal, 1, 5, ITA_NORM_SUM, NULL,
                                   &normalised);
  if (status != ITA_OK) return 1;
  /* normalised->data is an independently owned row-major 1-by-5 matrix. */
  ita_matrix_free(normalised);
  return 0;
}
```

For a source file named `example.c`:

```sh
cc -std=c99 -Iinclude example.c build/libitauba.a build/foundation-installed/lib/libcurupixa_core.a -lm -o example
python3 examples/python_api.py build/libitauba.so
```

Each function documents its dimensions, constraints and output ownership in [the public headers](include/itauba.h). Include an individual module header for a narrow interface, or `<itauba.h>` for all declarations. No include starts or requires Bayesian inference. The [API guide](docs/api.md) explains matrix layout, failure handling, borrowed input storage and posterior draw layout. Functions with an `_into` suffix accept caller-owned output arrays where supported.

Headers have a task introduction and an adjacent contract for every public
function. C implementations also explain the algorithmic steps and private
helper roles. `_into` avoids allocating the returned object; it does not promise
that internal solver work is allocation-free.

## Standalone examples

The file-based examples read finite rectangular whitespace-delimited matrices:
no header, coordinate column, comments or missing-value markers. Blank lines are
ignored; outputs use 17 significant digits. Baseline/MCR rows are observations
with ordered channels, whereas Kalman rows are time steps with simultaneous
variables. The numerical library performs no file I/O. The two self-contained
examples below embed small arrays. [The examples guide](docs/examples.md)
explains every program, its headers and output meaning.

```sh
# No input files: inspect the three-domain calling/ownership sequence.
build/itauba-workflow

# AsLS uses channel indices for its second-difference penalty.
build/itauba-baseline examples/matrix.txt build/corrected.txt build/baseline.txt 100000 0.01

# X is n-by-p; the output factors are A n-by-k and S k-by-p.
build/itauba-mcr examples/matrix.txt 2 build/A.txt build/S.txt build/residual.txt nonnegative 42

# Rows are ordered measurements; independent random-walk states per variable.
build/itauba-kalman examples/matrix.txt build/state_mean.txt build/state_variance.txt 0.1 0.01 smooth

# Self-contained synthetic example: joint inference and subsequent NNLS sensitivity.
build/itauba-bayes_uncertainty
```

MCR also accepts `signed` or `closure` as its constraint argument. Standard error reports stopping reasons, iteration counts and objectives. Exit code 0 means the numerical call completed successfully; 1 means an invalid invocation, I/O or other failure; 2 means final iterates were written after an optimisation limit or unacceptable increase. Output files are replaced when explicitly named on the command line.

## Numerical and scientific scope

The implementation covers normalisation, linear resampling, Savitzky–Golay filtering and derivatives, LOWESS, natural cubic smoothing splines, six baseline methods (AsLS, arPLS, airPLS, polynomial, rubberband and opening), spike repair with a mask, percentile and local background subtraction, EMSC and median polish. Low-rank and unmixing methods include PCA, UCLS/NNLS/FCLS, classical and ridge-regularised MCR-ALS, N-FINDR, ATGP, PPI, VCA and a documented iterative FIPPI variant. PLS1 predicts a labelled scalar response from a spectrum. A linear Gaussian state module provides Kalman filtering, RTS smoothing and correlated posterior trajectory draws.

Optional Bayesian modules provide non-negative fixed-reference/free-factor Gibbs sampling, proper Gaussian or asymmetric smooth-baseline sampling, and a separate model for Gaussian reference uncertainty, acquisition-level effects and Student-t observation errors. They retain draws for uncertainty propagation. The generic uncertainty module applies caller-supplied transformations draw by draw, summarises the results and forms extraction ensembles; it does not depend on a Bayesian sampler. Each model's restrictions and interpretation are documented separately.

The dense backend targets small to moderate matrices. Allocation, memory layout, conditioning and convergence can matter more than language choice; no general speed advantage over NumPy/SciPy is claimed. AsLS, arPLS and airPLS exploit a pentadiagonal system. Polynomial and EMSC fits use pivoted QR. PCA and N-FINDR use a dense Jacobi SVD. See the mathematical and operational details:

- [Signal transformations and corrections](docs/signals.md)
- [Module organisation and portability](docs/architecture.md)
- [LOWESS and cubic splines](docs/smoothing.md)
- [PCA, extraction and supporting diagnostics](docs/analysis.md)
- [VCA and iterative purity extraction](docs/extraction.md)
- [Constrained fitting and MCR-ALS](docs/unmixing.md)
- [Kalman filtering, smoothing and path draws](docs/kalman.md)
- [Bayesian models, full conditionals and interpretation](docs/bayesian.md)
- [Bayesian smoothing models and draws](docs/bayesian-smoothing.md)
- [Generic uncertainty propagation](docs/uncertainty.md)
- [Uncertain references, acquisition hierarchy and robust errors](docs/bayesian-extensions.md)
- [Independent validation and its limits](docs/validation.md)
- [All public functions](docs/api-index.md)
- [Maintaining comments and module boundaries](docs/development.md)
- [Specimage coverage and future work](docs/coverage.md)
- [References, licences and implementation provenance](docs/provenance.md)

Baseline subtraction preserves signed residuals. Non-negative MCR therefore needs scientifically justified non-negative input or an explicit choice of signed fitting. FCLS enforces closure inside optimisation, but closure has a compositional interpretation and is not a generic amplitude constraint. MCR has local optima and factorisation ambiguities. PCA truncation removes variance components and does not identify physical background. Bayesian intervals depend on the specified likelihood and priors; small reconstruction error does not establish MCMC convergence or identify free factors.
