# Modules, dependencies and portable builds

Itauba's mathematical core uses C99 and the standard mathematical library. It does not require BLAS, LAPACK, ATLAS, a sparse matrix package, Python or a Bayesian runtime. The portable CMake build discovers no numerical packages and downloads nothing. On Unix it links `libm`; on platforms where mathematics is supplied by the C runtime, it does not add `-lm`.

The dense QR and Jacobi SVD backend is deliberately suited to small and moderate matrices. AsLS, spline fitting and the index-based Gaussian baseline conditional exploit band structure. A LAPACK backend could be useful for larger dense workloads, but none is required or provided. Build tools and optional independent validation packages are distinct from runtime dependencies.

## Public include structure

Include the smallest public header that provides the operations you use. Every public header can be included first, by itself, in either C or C++. An include only declares interfaces; it allocates no storage, starts no sampler and imposes no link dependency on unused functions. `<itauba.h>` is a convenience umbrella with the modules ordered from basic operations through modelling and optional inference.

| Header | Purpose | Public prerequisite |
| --- | --- | --- |
| `itauba/core.h` | Status, iteration reports, owned matrix storage, local RNG and least squares | C standard headers |
| `itauba/signal.h` | Normalisation, resampling, SG, baseline and background correction | Core |
| `itauba/smoothing.h` | LOWESS and natural cubic interpolation/smoothing splines | Core |
| `itauba/analysis.h` | PCA, N-FINDR/ATGP/PPI, integration, distances and ordered summaries | Core |
| `itauba/extraction.h` | VCA and a documented iterative FIPPI variant | Analysis |
| `itauba/unmix.h` | Fixed-reference fitting and MCR-ALS | Core |
| `itauba/kalman.h` | Linear Gaussian state filtering, smoothing and trajectory draws | Core |
| `itauba/uncertainty.h` | Generic draw propagation, summaries and extraction ensembles | Analysis |
| `itauba/bayes.h` | Non-negative factor Gibbs sampling and chain diagnostics | Core |
| `itauba/bayes_smoothing.h` | Proper Gaussian or asymmetric baseline posterior sampling | Core |
| `itauba/bayes_extended.h` | Uncertain references, acquisition hierarchy and robust errors | Bayesian option/result types |

Implementation dependencies flow from common numerical primitives towards specialised clients:

```mermaid
flowchart LR
  core[Core C numerical primitives] --> signal[Signal correction]
  core --> smoothing[LOWESS and splines]
  core --> analysis[PCA and matrix analysis]
  core --> unmix[UCLS NNLS FCLS MCR]
  core --> kalman[Kalman filter RTS and path draws]
  core --> bayes[Non-negative Gibbs sampler]
  analysis --> extraction[VCA and iterative FIPPI]
  analysis --> uncertainty[Generic draw propagation and selection ensembles]
  smoothing --> bayes_smoothing[Bayesian smoothing]
  bayes --> bayes_extended[Extended Bayesian models]
```

Arrows denote a numerical prerequisite, not an automatic execution sequence. There is no dependency from deterministic correction or factorisation to a Bayesian sampler. The uncertainty module accepts supplied draws and a caller's transformation callback; their origin can be a posterior sampler, a bootstrap, an external simulation or a sensitivity ensemble. It does not infer or attach a probability interpretation to arbitrary perturbations.

With the full static archive, the linker ordinarily pulls only the object files needed by the requested symbols. A program using only `ita_normalise` links signal and core implementation objects, without Bayesian symbols. The test suite compiles such a program against the archive and checks its symbols with `nm` where available. Shared libraries contain every selected module, which is why an explicit build selection is also supplied.

## Building without Bayesian sampling

The GNU Make build accepts:

```sh
make BUILD=build/deterministic WITH_BAYES=0
make BUILD=build/deterministic WITH_BAYES=0 check
```

The corresponding CMake selection is:

```sh
cmake -S . -B build/deterministic-cmake -DITAUBA_WITH_BAYES=OFF
cmake --build build/deterministic-cmake --parallel 2
ctest --test-dir build/deterministic-cmake --output-on-failure
```

This excludes `bayes*.c` and their C tests. Normalisation, corrections, smoothers, PCA, extraction, deterministic unmixing, Kalman operations and generic uncertainty propagation remain available. Kalman trajectory simulation is a self-contained linear Gaussian operation and does not call a Gibbs sampler. The full-library allocation sweeps and complete Python posterior-reference suite require the full build and are not run by this selection; deterministic C tests, header independence and static linking checks still execute.

Headers for unselected modules remain installed so that other translation units may describe their types. Calling their functions requires a library built with those modules. The installed CMake package reports `ITAUBA_WITH_BAYES`; it does not silently locate or initialise another runtime. The Make build tracks module changes and replaces the archive when selection changes, avoiding stale excluded archive members. Separate build directories make the selection clear and keep variants available together.

The broad module selection is intentional. Applications with stricter footprint requirements can compile only the needed implementation sources. For example, basic signal correction needs `src/core.c` and `src/signal.c`, the public include directory and `src/internal.h`. The internal header is private to compilation and is not a public API. Curupixa integration can reuse this source organisation without requiring the Bayesian modules.

## Portability and build validation

GNU Make remains a short Linux/ELF convenience build. The CMake build supports static or shared libraries, installation, exported `itauba::itauba` targets and ordinary CMake toolchains. `BUILD_SHARED_LIBS=ON` selects a shared library; the default is static. On Windows, CMake enables automatic symbol exports for a shared build. The command-line examples use POSIX `getline`, so CMake defaults them off on Windows and can disable them elsewhere with `ITAUBA_BUILD_EXAMPLES=OFF`. The numerical library itself uses standard C interfaces.

The CMake tests keep assertions active in release builds, compile every public header independently in C and, when available, C++, and build consumers through the public library target. A missing C++ compiler does not prevent building the C library. GNU linker allocation-injection tests are enabled only when supported and when the build is static. Their absence on another platform is an unrun optional test, not a numerical success.

Linux GCC builds, both full and without Bayesian modules, are exercised in the cloud. CI configuration also requests a Windows CMake build with POSIX examples disabled; a successful local Linux build does not itself establish a Windows result. Recheck CI or run the chosen native toolchain before claiming that platform has been validated.
