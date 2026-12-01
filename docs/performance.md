# Computational cost and reuse

Itauba favours explicit dense arrays and simple local solvers. It does not claim
to outperform optimised NumPy/SciPy, BLAS or LAPACK. Choose and measure an
algorithm for the actual dimensions; a narrow header reduces interface exposure,
not arithmetic. Separate implementation objects reduce unused static code.

For `n` observations, `p` variables, `k` components and a width `w`:

| Operation | Main work/storage and reuse |
| --- | --- |
| Normalisation / adjacent differences / interpolation | Linear in input/output size. `ita_normalise_into` reuses caller output without a result allocation. |
| AsLS | Linear work/storage in `p` per iteration per row through a pentadiagonal system. It still allocates a row workspace for each baseline call/row. |
| Polynomial / EMSC / SG | Pivoted QR allocates working copies. SG currently repeats local fits for each sample and row; it does not cache convolution coefficients or factorizations. Wide windows/high degrees can be expensive. |
| Opening / despike / percentiles | Direct windows or sorting; large widths/row counts can dominate. No deque or general selection workspace is promised. |
| LOWESS | Repeated local windows per row and robust pass; no global one-pass interpretation. |
| Cubic splines | Banded fit linear in knots per row. Retain `ita_spline` and call `ita_spline_evaluate` for repeated evaluations. `ita_spline_penalty` instead materialises a quadratic dense matrix. |
| PCA | Dense Jacobi SVD with bounded sweeps and thin factor storage. Fit once, reuse `ita_pca_transform` or `ita_pca_reconstruct` rather than refitting. |
| Fixed fitting / MCR | Active-set QR subproblems allocate working storage. `ita_fit_into` avoids owned result/residual copies but still allocates solver work. MCR additionally retains factors and complete outer-iteration RSS history. |
| N-FINDR / VCA / FIPPI | Repeated dense projections/decompositions or simplex comparisons; observation count, components, starts and bounds all affect cost. Keep scientific rank requirements. |
| Kalman | Dense state/measurement solves at every time step; retains time-indexed covariances for smoothing and FFBS. Reuse one filter for smoothing and repeated trajectory draws. |
| Gibbs inference | Every requested sweep revisits factor arrays. Retained storage grows with chains*samples and matrix sizes; no streaming draw callback is provided. |
| Generic propagation | Serial callback per complete draw. Callback allocations/solves remain their real cost; no automatic memoisation or parallel worker pool. |

Inputs must be finite and contiguous row-major arrays. Validation reads these
arrays, so repeated calls on very small problems can be dominated by validation
and allocation rather than floating-point arithmetic. `_into` buffers must not
overlap inputs and may contain partial work after errors. Model/PCA/spline
results can be inspected, but do not change shape/pointer metadata before reuse.

Prepare coordinates, fixed references and transformations outside inner loops.
Use the retained-model APIs where available. For a workload needing a reusable
QR/NNLS workspace or cached SG coefficients, those would be explicit future
APIs with ownership and thread-safety rules; the current API does not pretend
to provide that optimisation. Measure wall time, peak memory, allocations and
convergence together before choosing a backend or increasing parallelism.

No routine starts threads. Independent calls can execute concurrently with
independent mutable results and RNG states. Callers must serialise mutation of
the same random state, output buffer or result. A faster build does not remove
conditioning, posterior mixing or local-optimum limitations.
