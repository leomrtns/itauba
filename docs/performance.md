# Computational cost and reuse
| Workload | Main cost |
| --- | --- |
| AsLS, arPLS and airPLS | A banded solve linear in channel count for each row and iteration. |
| Cubic smoothing splines | Banded fits linear in knot count per row. The explicit curvature matrix from `ita_spline_penalty` uses quadratic storage. |
| Savitzky–Golay, polynomial baseline and EMSC | QR work. Savitzky–Golay repeats local fits at each sample and row. |
| LOWESS, opening and despiking | Local work per sample. Window size affects the cost. |
| PCA, extraction and mixture fitting | Dense decompositions or repeated fitting. Components, starts and iteration bounds affect work. |
| Kalman and Bayesian inference | Dense state solves or repeated Gibbs sweeps. Retaining time-indexed state covariances or all posterior draws can dominate memory. |

Reuse fitted objects for PCA transforms, PLS1 predictions, spline evaluation and Kalman smoothing or trajectory sampling. An `_into` call can avoid allocating the output, though its solver may still allocate workspace. For call-level buffer rules, see [C ownership](api.md#ownership).
