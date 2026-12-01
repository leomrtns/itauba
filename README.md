# Itauba

Itauba is a C99 library for signal correction, low-rank analysis and Bayesian unmixing. Its inputs are ordinary vectors and dense observation-by-variable matrices. A row can be a time series, a spectrum or another measured signal; an image, spatial grid and persistent dataset object are never required.

The numerical library depends only on the C standard library and `libm`. It provides static and shared libraries, C++ compatible public headers and two small command-line examples. Python can call the same shared library through `ctypes`, CFFI or a compiled extension. The licence is [MIT](LICENSE).

## Build and install

On Linux, install a C99 compiler, GNU Make and binutils, then run:

```sh
make -j2
make check
make check-install
make sanitize
```

`build/libitauba.a` and `build/libitauba.so` are the static and shared libraries. `make check-install` installs into `build/installed`, then compiles and runs separate C and C++ consumers against the installed headers and shared library. The sanitiser target uses AddressSanitizer and UndefinedBehaviourSanitizer in a separate build directory. A C++ compiler is needed only for the C++ consumer check. The numerical tests use C; the independent reference checks additionally require Python, NumPy and SciPy:

```sh
python3 -m pip install numpy scipy
make check-python
```

Choose the installation prefix explicitly when the system default is unsuitable:

```sh
make install PREFIX=/path/to/prefix
PKG_CONFIG_PATH=/path/to/prefix/lib/pkgconfig pkg-config --cflags --libs itauba
```

`DESTDIR` is supported for staged installations. The shared-library loader must be able to find the installed `libitauba.so`; use your platform's normal loader configuration or an executable's run path. This initial Makefile targets Unix systems with GNU-compatible tools and an ELF linker. There is no Windows build or LAPACK backend in this release.

## Use the library

```c
#include <itauba.h>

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

Each function documents its dimensions, constraints and output ownership in [the public headers](include/itauba.h). The [API guide](docs/api.md) explains matrix layout, failure handling, borrowed input storage and Bayesian draw layout. Functions with an `_into` suffix accept caller-owned output arrays where supported.

## Standalone examples

The example programs read finite rectangular whitespace-delimited text matrices. There is no header, coordinate column, comment syntax or missing-value marker. Blank lines are ignored. Rows are observations and columns are variables. Outputs use 17 significant digits; the numerical library itself performs no file I/O.

```sh
# AsLS uses channel indices for its second-difference penalty.
build/itauba-baseline examples/matrix.txt build/corrected.txt build/baseline.txt 100000 0.01

# X is n-by-p; the output factors are A n-by-k and S k-by-p.
build/itauba-mcr examples/matrix.txt 2 build/A.txt build/S.txt build/residual.txt nonnegative 42
```

MCR also accepts `signed` or `closure` as its constraint argument. Standard error reports stopping reasons, iteration counts and objectives. Exit code 0 means the numerical call completed successfully; 1 means an invalid invocation, I/O or other failure; 2 means final iterates were written after an optimisation limit or unacceptable increase. Output files are replaced when explicitly named on the command line.

## Numerical and scientific scope

The implementation covers normalisation, linear resampling, Savitzky–Golay filtering and derivatives, four baseline methods, spike repair with a mask, percentile and local background subtraction, EMSC and median polish. Low-rank and unmixing methods include PCA, UCLS/NNLS/FCLS, signed or non-negative MCR-ALS, N-FINDR, ATGP and PPI. Gibbs samplers implement fixed-reference fitting and free or partially fixed non-negative factorisation, optionally with a jointly estimated smooth signed baseline. Bayesian outputs retain posterior draws rather than returning only a point estimate.

The dense backend targets small to moderate matrices. Allocation, memory layout, conditioning and convergence can matter more than language choice; no general speed advantage over NumPy/SciPy is claimed. AsLS exploits its pentadiagonal system. Polynomial and EMSC fits use pivoted QR. PCA and N-FINDR use a dense Jacobi SVD. See the mathematical and operational details:

- [Signal transformations and corrections](docs/signals.md)
- [PCA, extraction and supporting diagnostics](docs/analysis.md)
- [Constrained fitting and MCR-ALS](docs/unmixing.md)
- [Bayesian models, full conditionals and interpretation](docs/bayesian.md)
- [Independent validation and its limits](docs/validation.md)
- [Specimage coverage and future work](docs/coverage.md)
- [References, licences and implementation provenance](docs/provenance.md)

Baseline subtraction preserves signed residuals. Non-negative MCR therefore needs scientifically justified non-negative input or an explicit choice of signed fitting. FCLS enforces closure inside optimisation, but closure has a compositional interpretation and is not a generic amplitude constraint. MCR has local optima and factorisation ambiguities. PCA truncation removes variance components and does not identify physical background. Bayesian intervals depend on the specified likelihood and priors; small reconstruction error does not establish MCMC convergence or identify free factors.
