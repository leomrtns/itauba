# Validation of smoothing, extraction and inference extensions

`make check-python` runs `tests/extension_checks.py` after the principal
independent reference suite. These checks use NumPy and SciPy as optional
test dependencies; they call the compiled public C ABI directly. They do
not import or copy implementation code from the reference repositories.

## Smoothing and component extraction

Weighted natural cubic smoothing splines are compared with SciPy's
`make_smoothing_spline` on uneven physical coordinates for smoothing
parameters 0.01, 1 and 1000. The zero-penalty limit is compared with natural
`CubicSpline` interpolation. Evaluated values and derivatives through order
three are checked, including endpoints. The curvature matrix is checked by
integrating products of second derivatives of SciPy's natural cubic cardinal
functions. Two-point Gauss–Legendre integration is exact on each interval
because those products are quadratic. Constant and linear null spaces are
checked explicitly.

LOWESS's non-robust pass is compared with separate weighted linear
least-squares fits using the specified tricube neighbourhood. The robust
passes additionally have C tests for stopping and outlier behaviour. No
claim of equivalence to every LOWESS package's tie handling or default
neighbourhood selection is made.

VCA is tested on a known simplex with pure observed vertices, using both
explicit projection branches and automatic high-SNR selection. A noisy
matrix exercises automatic low-SNR selection, checking distinct observed
rows without claiming those noisy extremes are pure. Seeds reproduce
selection. The deterministic FIPPI variant is checked for distinct output
candidates and invariance under uniform amplitude scaling and variable
permutation. These are geometric tests, not evidence of universal material
identifiability or equivalence to a different FIPPI variant.

## Gaussian state-space inference

The Kalman oracle constructs the full block Gaussian prior of a multivariate
latent trajectory, then conditions it with a single dense Gaussian solve.
The test uses correlated process and measurement errors, a time-varying
transition, partially observed rows and a completely missing row.
Filtered moments are compared with the appropriate prefixes of the batch
conditioning problem; RTS smoothed moments and the total log likelihood
are compared with the full batch posterior. Fifty thousand FFBS draws are
checked against the full trajectory mean and covariance, including
cross-time covariance. This establishes correlated posterior sampling on
the test model rather than only correct marginal uncertainty at each time.

## Bayesian smoothing and unmixing extensions

Gaussian Bayesian spline smoothing is checked against an analytic
multivariate posterior using a curvature matrix obtained independently
from SciPy cardinal splines. An asymmetric two-piece-normal likelihood is
checked in the zero-smoothing, independent-coordinate limit by numerical
quadrature of the proper scalar posterior. Means, variances and posterior
quantiles are checked; a MAP estimate or a low residual cannot satisfy these
tests by itself.

With known contributions, the hierarchical Gaussian reference model has a
tractable joint Gaussian posterior over each global reference and its group
references. Eighty thousand retained draws are checked against the full
joint posterior mean and covariance. Propagated reconstructions are checked
draw by draw with the correct acquisition identities.

The robust Student-t model is checked at two levels. Fixed factors give
analytic Gamma posterior distributions for latent observation precisions.
Free non-negative amplitudes with fixed references give a scalar posterior
whose Student-t likelihood can be integrated numerically after the
precisions are marginalised. The sampled amplitude's moments and quantiles
are compared with that independent integral. Replicated observations are
also checked to use fresh noise precisions, rather than treating fitted
training precisions as the noise law for new observations.

These comparisons allow Monte Carlo error and use fixed seeds for
repeatability. They validate the specified models on tractable examples;
they do not demonstrate mixing or scientific suitability for an arbitrary
new acquisition. Diagnostics, priors, identifiability and observation-model
checks remain necessary when interpreting posterior intervals.

## Uncertainty propagation and failure paths

Draw summaries are compared with NumPy means, sample standard deviations,
interpolated quantiles and threshold-exceedance frequencies. Nonlinear
callback calculations are checked draw by draw. A callback failure must
abort with null output, retaining no selective subset of successful draws.

`tests/check_allocation_extensions.c` fails each allocation in turn along
25 extension API paths. The current paths exercise 449 injected allocation
failures, including both spline priors, asymmetric sampling, hierarchical
and robust inference, posterior prediction, Kalman filtering/smoothing/FFBS,
VCA branches, FIPPI, summaries and extraction ensembles. Outputs and owned
intermediates must remain safely destructible, `ITA_ALLOC` is propagated,
and no wrapped allocation may remain live after cleanup. The sweep passes
both normally and under AddressSanitizer/UndefinedBehaviourSanitizer.
