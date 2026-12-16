# Independent extension tests
`tests/extension_checks.py` calls the public C ABI and compares against NumPy, SciPy or independent calculations. For invocation and the base suite, see [validation](validation.md).

| Method | Oracle |
| --- | --- |
| Cubic splines | SciPy fits on uneven axes for several smoothing weights and at zero penalty. Integrating products of natural cardinal-spline derivatives checks the roughness matrix and its affine null space. |
| LOWESS | Weighted local linear fits using the documented tricube neighbours. C tests exercise robust reweighting and stopping. |
| VCA and FIPPI | Synthetic simplex vertices and noisy observations exercise VCA branches. FIPPI checks include distinct candidates and invariance under uniform amplitude scaling or reordering variables. |
| Kalman, RTS and FFBS | A block Gaussian prior conditioned in one dense solve gives filtered and smoothed means, likelihood and full path covariance, including cross-time correlations. |
| Bayesian smoothing | An analytic Gaussian posterior checks spline smoothing. Scalar quadrature checks the two-piece-normal likelihood at zero smoothing. |
| Uncertain references | A tractable hierarchical Gaussian posterior checks joint moments of global and grouped references. Predicted reconstructions are checked with each draw's group allocations. |
| Student-t inference | Analytic Gamma precision posteriors and scalar likelihood quadrature check latent and marginal quantities. Replications check fresh noise. |
| Draw propagation | NumPy summaries, direct callback calculations and a failing callback check retained values and cleanup. |

The C allocation test `tests/check_allocation_extensions.c` simulates failure along spline, extraction, state-space and Bayesian paths. It checks error propagation and ownership after incomplete calls. Monte Carlo tests use fixed seeds and tolerances matched to sampling variability.
