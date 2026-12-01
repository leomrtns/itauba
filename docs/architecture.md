# Choosing headers and implementation modules

Choose a header by the task, not by an individual algorithm. Each primary
header includes its prerequisites and can be included first in C or C++.
You never need to include `core.h` separately to make another header compile.
Including a header declares interfaces; it does not run a method or cause the
linker to include every declared function.

| Your task | Include | What it supplies |
| --- | --- | --- |
| Own matrices, solve a small regression, manage random state | `<itauba/core.h>` | Storage, status, controls, QR, explicit local RNG |
| Transform, smooth or correct each row signal | `<itauba/signal.h>` | Normalisation, resampling, SG, LOWESS, splines, baselines, spikes, backgrounds |
| Summarise a matrix, fit PCA or select observed components | `<itauba/analysis.h>` | Integration, distances, entropy, PCA, N-FINDR/ATGP/PPI/VCA/FIPPI, row-lag summaries |
| Fit known references or estimate factors | `<itauba/unmix.h>` | UCLS/NNLS/FCLS and MCR-ALS |
| Infer states over ordered observation rows | `<itauba/kalman.h>` | Filtering, RTS smoothing and posterior trajectories |
| Fit a posterior factor, baseline or reference model | `<itauba/bayes.h>` | The three explicitly different Bayesian models and chain diagnostics |
| Summarise or transform supplied draws | `<itauba/uncertainty.h>` | Intervals, threshold fractions, callbacks and selection ensembles |

`<itauba.h>` is an optional umbrella for applications using most domains.
The older `smoothing.h`, `extraction.h`, `bayes_smoothing.h` and
`bayes_extended.h` names remain compatibility wrappers around their parent
task headers. Existing code continues to compile. New code needs none of them.
Their contents have been consolidated; there is no second competing interface.

## One header, or several?

Baseline correction alone needs `signal.h`. Fixed-reference fitting alone needs
`unmix.h`. Applying both steps in the same translation unit needs both headers.
Getting references by N-FINDR adds `analysis.h`. This is a choice of operations,
not a required startup sequence:

```c
#include <itauba/signal.h>   /* Correct rows; owns corrected output. */
#include <itauba/analysis.h> /* Select original corrected rows as references. */
#include <itauba/unmix.h>    /* Fit contributions against those references. */
```

[`examples/workflow.c`](../examples/workflow.c) implements this complete
sequence, including dimensions, error handling and destruction. Its numerical
inputs are ordinary arrays. File parsing is not needed.

Posterior sampling alone needs `bayes.h`. A program calling the generic summary
helper as well adds `uncertainty.h`. If a propagation callback calls NNLS, that
callback's translation unit includes `unmix.h`. Conversely, a callback computing
only a ratio needs no numerical-method header beyond `uncertainty.h`.

## Declaration dependencies versus linked code

All six specialised task headers use `core.h`. `uncertainty.h` also includes
`analysis.h` because the ensemble signature names its selector/options types.
This does not make generic summaries call PCA or extraction. Bayesian
declarations depend only on core types; the standalone spline posterior's
implementation uses the deterministic curvature kernel internally.

Static libraries are selected at object-file granularity. The implementation
has therefore been divided along computational boundaries, independently of
the smaller public header set:

| Implementation files | Responsibility |
| --- | --- |
| `core.c`, `linalg.c`, `svd.c`, `random.c` | Storage/validation/quantiles, QR, SVD, distributions; independently linkable |
| `signal.c`, `baseline.c`, `background.c`, `smoothing.c` | Row transforms, baseline methods, background decompositions, LOWESS/splines |
| `analysis.c`, `metrics.c`, `timeseries.c` | PCA, vector/integration summaries, ordered-row summaries |
| `selection.c`, `extraction.c` | N-FINDR/ATGP/PPI and VCA/FIPPI |
| `unmix.c`, `kalman.c` | Constrained factor fits and state-space inference |
| `uncertainty.c`, `selection_ensemble.c` | Generic draw operations and extraction-dependent ensembles |
| `bayes.c`, `bayes_smoothing.c`, `bayes_extended.c` | Separate probabilistic models |

This removes unnecessary object dependencies: storage does not pull random
generators; QR does not pull SVD; a band integral does not pull PCA; a draw
summary does not pull extraction. Tests compile small consumers and inspect
their symbols, as well as checking each public header independently.

The archive normally selects required objects automatically. For embedding a
subset of sources, retain `src/internal.h` privately and include the public
directory. For example, a draw-summary-only executable can compile `core.c`
and `uncertainty.c`; a band-integral executable can compile `core.c` and
`metrics.c`. Normalisation/interpolation share `signal.c` with SG and therefore
also require `linalg.c`, but not `svd.c` or any sampler. This is a real source
dependency, not something an additional include can resolve.

Shared libraries contain all selected objects. To exclude Bayesian sampler
implementations explicitly:

```sh
make BUILD=build/basic WITH_BAYES=0
make BUILD=build/basic WITH_BAYES=0 check
# Or:
cmake -S . -B build/basic-cmake -DITAUBA_WITH_BAYES=OFF
cmake --build build/basic-cmake --parallel 2
ctest --test-dir build/basic-cmake --output-on-failure
```

Their declarations remain installed, but calling an excluded function requires
a full build. Make tracks the selection and replaces the archive to avoid stale
members. No deterministic method calls a Bayesian sampler. Kalman inference
and generic draw propagation remain available in the basic build.

## Cost, dependencies and portability

The runtime uses standard C99 and mathematical functions only. There is no
BLAS/LAPACK/ATLAS, Python or sparse-library requirement, no package discovery
and no download during compilation. CMake links `libm` on Unix and the platform
C runtime elsewhere. Make is the Linux/ELF convenience build; CMake provides
portable static/shared targets, installation and `itauba::itauba` exports.
With `BUILD_TESTING=OFF`, no C++ compiler is needed. POSIX text examples default
off on Windows; the numerical library uses standard C interfaces.

The dense backend targets small/moderate matrices. Header choice does not
change numerical complexity. See [performance and reuse](performance.md) before
putting a method in a tight loop. In particular, `_into` avoids returned matrix
allocation but does not promise that every solver is allocation-free.

Linux builds, full and basic, are tested in the cloud. Native Windows execution
is not established by those tests; CI requests a Windows CMake build separately.
GNU linker allocation injection and symbol inspection are optional facilities
where their toolchains support them, not runtime requirements.
