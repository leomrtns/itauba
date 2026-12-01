# Itauba

Itauba is a C99 library for signal correction, low-rank analysis and Bayesian unmixing. Its inputs are ordinary vectors and dense observation-by-variable matrices. A row can be a time series, a spectrum or another measured signal; an image, spatial grid and persistent dataset object are never required.

The numerical library depends only on C99 and standard mathematical functions (`libm` on Unix). BLAS, LAPACK, ATLAS and Python are not required. Bayesian samplers are optional. Python can call the shared library through `ctypes`, CFFI or an extension. The licence is [MIT](LICENSE).

## Choose the header for your task

One task needs one header; its common types are already included. Use several
headers only when your program calls several domains, or `<itauba.h>` when you
want every declaration. None of these includes executes or links a sampler.

| What your code does | Include |
| --- | --- |
| Matrix storage, QR least squares or local RNG | `<itauba/core.h>` |
| Correct or smooth each row signal, including LOWESS/splines | `<itauba/signal.h>` |
| Integrate/compare signals, PCA, select components, summarise ordered rows | `<itauba/analysis.h>` |
| Fit references or run deterministic MCR | `<itauba/unmix.h>` |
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

## Build and install

On Linux, install a C99 compiler, GNU Make and binutils, then run:

```sh
make -j2
make check
make check-install
make sanitize
```

`build/libitauba.a` and `build/libitauba.so` are the static and shared libraries.
`make check-install` builds external C/C++ consumers against a local installation.
`make check` also checks headers, compatibility includes and minimal static
dependencies. The sanitizer target uses a separate build directory. C++ is
needed only for C++ consumer checks. Python is optional for `make check-docs`;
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

`DESTDIR` is supported for staged installations. The shared-library loader must be able to find the installed `libitauba.so`; use your platform's normal loader configuration or an executable's run path. The short Makefile targets Unix systems with GNU-compatible tools and an ELF linker. For portable static/shared builds, installation and an exported CMake package:

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake --parallel 2
ctest --test-dir build/cmake --output-on-failure
cmake --install build/cmake --prefix /path/to/prefix
```

CMake 3.18 or later is an optional build tool, not a runtime dependency. Add `-DBUILD_SHARED_LIBS=ON` for a shared library or `-DBUILD_TESTING=OFF` to build without tests. POSIX text examples default off on Windows and can be disabled elsewhere with `-DITAUBA_BUILD_EXAMPLES=OFF`. The numerical library uses standard C99; Linux is verified in the cloud, while other platform results depend on their native toolchain/CI. Installed CMake consumers use `find_package(itauba CONFIG REQUIRED)` and `target_link_libraries(my_program PRIVATE itauba::itauba)`.

To omit the Bayesian sampler implementations, use `make BUILD=build/deterministic WITH_BAYES=0`, or configure CMake with `-DITAUBA_WITH_BAYES=OFF`. Deterministic corrections, factorisation, Kalman operations and generic draw propagation remain available. [The module guide](docs/architecture.md) describes include dependencies, static linking and the checks selected by each build.

## Use the library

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
cc -std=c99 -Iinclude example.c build/libitauba.a -lm -o example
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

The implementation covers normalisation, linear resampling, Savitzky–Golay filtering and derivatives, LOWESS, natural cubic smoothing splines, four baseline methods, spike repair with a mask, percentile and local background subtraction, EMSC and median polish. Low-rank and unmixing methods include PCA, UCLS/NNLS/FCLS, signed or non-negative MCR-ALS, N-FINDR, ATGP, PPI, VCA and a documented iterative FIPPI variant. A linear Gaussian state module provides Kalman filtering, RTS smoothing and correlated posterior trajectory draws.

Optional Bayesian modules provide non-negative fixed-reference/free-factor Gibbs sampling, proper Gaussian or asymmetric smooth-baseline sampling, and a separate model for Gaussian reference uncertainty, acquisition-level effects and Student-t observation errors. They retain draws for uncertainty propagation. The generic uncertainty module applies caller-supplied transformations draw by draw, summarises the results and forms extraction ensembles; it does not depend on a Bayesian sampler. Each model's restrictions and interpretation are documented separately.

The dense backend targets small to moderate matrices. Allocation, memory layout, conditioning and convergence can matter more than language choice; no general speed advantage over NumPy/SciPy is claimed. AsLS exploits its pentadiagonal system. Polynomial and EMSC fits use pivoted QR. PCA and N-FINDR use a dense Jacobi SVD. See the mathematical and operational details:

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
