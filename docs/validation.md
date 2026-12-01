# Numerical validation

## Interface and source organisation checks

The documentation check covers all 75 public function contracts, their named
parameters, file introductions and adjacent implementation comments. It also
checks that the generated [API index](api-index.md) is current. This guards
coverage; mathematical correctness and readable explanations still require
review against the source.

Every public header, including compatibility wrappers, compiles alone in C and
C++. Compatibility consumers include parent/wrapper headers in both orders.
Small signal, metrics and generic draw-summary executables link against the
full archive; symbol inspection rejects unrelated PCA, extraction, SVD, random,
Kalman and Bayesian symbols. Separate direct-source consumers demonstrate that
metrics and draw summaries can compile with `core.c` and their own object alone.
These are module-boundary tests, not a claim that all methods have equal cost
or that `_into` functions are allocation-free. See [performance.md](performance.md).

## Numerical and memory checks

The C test programs exercise the numerical API, allocation and destruction,
invalid arguments, stopping controls and representative scientific cases.
`make check` runs them against the current build. The optional independent
suite requires NumPy and SciPy:

```sh
python3 tests/reference_checks.py build/libitauba.so
```

The independent suite calls the compiled public C ABI through `ctypes`; it
does not import Specimage or translate Itauba's C routines into Python. Its
oracles use established implementations or explicit calculations of the
mathematical target. NumPy and SciPy are test dependencies, not runtime
dependencies of the C library.

## What the checks establish

Householder least squares is compared with NumPy's SVD-based `lstsq` on random
rectangular and square matrices and a deliberately poorly scaled design.
Rank-deficient designs must fail with `ITA_RANK`. Inputs containing non-finite
values or invalid dimensions must fail without modifying input storage.

The independent Python suite compares all seven normalisations with direct
NumPy calculations, linear resampling with `numpy.interp`, and
Savitzky–Golay smoothing and first/second derivatives with
`scipy.signal.savgol_filter`, including boundary interpolation and physical
spacing. AsLS is compared after exactly 15 reweighting solves with SciPy's
general sparse solver. Its signed correction is checked separately. Opening
uses a SciPy morphology oracle; polynomial and EMSC fits use independent
least-squares targets, with a rank-deficient EMSC reference rejected.

PCA singular values and truncated/full reconstructions are compared with
NumPy's SVD on tall, wide and square matrices. Fixed-reference fits use NumPy
least squares, SciPy NNLS and a separate SLSQP constrained optimisation for
FCLS. The FCLS examples check feasibility and objective values and include
an analytic case where normalising the NNLS answer gives a different result.

For Bayesian fitting, 60,000 retained draws are compared with SciPy's
truncated-normal posterior mean, variance and quantiles in a scalar model
with known noise variance. A zero reference makes the smooth-baseline
posterior a tractable multivariate Gaussian; its mean and covariance are
checked against the independently inverted precision matrix. Fixed seeds
make the checks repeatable; tolerances allow Monte Carlo variation and are
not claims of deterministic accuracy for posterior estimates.

A further joint amplitude/baseline test uses a nonzero fixed reference and
120,000 retained draws. Integrating out the Gaussian baseline gives an
analytic truncated-normal marginal posterior for the amplitude. Its mean,
variance and quantiles are checked independently, together with the
baseline's marginal mean/covariance and its negative cross-covariance with
the amplitude. This checks the uncertainty coupling introduced by jointly
estimating a baseline, rather than only testing the two conditional updates
in isolation.

Deterministic regression tests compare calculated values, constraints and
reconstruction errors with independent targets. Agreement on these examples
does not prove all matrices are well conditioned. In particular, MCR and
N-FINDR are local searches, so a low residual or a reproducible seed does not
establish uniqueness or recovery of physically pure signals.

Bayesian tests use analytically tractable posterior distributions. A sampler
producing finite values or a small reconstruction residual is not evidence
of posterior correctness or convergence. Diagnostic statistics must be
interpreted together with trace inspection, initialisation sensitivity,
effective sample sizes and scientific checks on the observation model.
Intervals describe uncertainty conditional on the likelihood and priors.

Sanitiser tests complement numerical tests by detecting memory errors and
undefined behaviour. An installed external C consumer checks headers,
linking and ownership at the same boundary downstream software uses.
Neither type of test establishes performance relative to NumPy/SciPy;
performance depends on dimensions, allocations and the numerical backend.

`tests/check_allocation.c` uses GNU-compatible linker wrappers to fail each
allocation in turn along 34 public-API paths, including nested QR/SVD
solvers, all extraction methods, MCR and Bayesian inference. It checks
`ITA_ALLOC`, null failed outputs, destructibility of completed intermediates
and zero outstanding allocations after cleanup. The current tested paths
exercise 923 distinct allocation failures. `make check` includes this test;
`make sanitize` runs it with AddressSanitizer and UndefinedBehaviourSanitizer.
The wrapper mechanism is a build-time test facility and is absent from
the installed library.
