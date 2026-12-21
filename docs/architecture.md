# Architecture
## Shared foundation
```text
Python package ──> Itauba C library ──> Curupixa core
C or C++ code ───> Itauba C library
```

Itauba implements the spectral and statistical models. Curupixa supplies shared QR, SVD, random primitives and optional [error diagnostics](api.md#error-diagnostics) through its core target. C and C++ callers use Itauba headers directly. There is no NumPy, SciPy, BLAS or LAPACK runtime dependency. The [build guide](dynamic-library.md) covers the upstream dependency and optional Python and Bayesian builds.

## Headers
Use qualified includes such as `<curupixa/numerics.h>` for Curupixa functions. Link against `curupixa::core` in CMake to obtain the required include paths and library.

Include `<itauba/model.h>` to [select models at runtime](models.md). Each task header can also be included on its own. The [public function index](api-index.md) groups declarations by header, and the [source map](source-map.md) shows the implementing files. `<itauba.h>` includes the public task headers. The older `smoothing.h`, `extraction.h`, `bayes_smoothing.h` and `bayes_extended.h` continue to forward to their task headers.

## Linking
Static linkers select object files as needed. Direct calls through a task header let small programs link just the needed solver objects, while the dispatcher can link every enabled solver. Shared builds include all enabled solver objects. Builds with `ITAUBA_WITH_BAYES=OFF` omit the Bayesian samplers and mark their selectors unavailable. Kalman inference and generic draw propagation remain available.

See [performance](performance.md) for work and storage costs and [validation](validation.md) for the tests that check installed headers and static dependencies.
