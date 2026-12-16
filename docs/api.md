# C API, storage and failures

Use [the common model entry point](models.md) for runtime selection, or choose a [task header](architecture.md) for direct calls. `signal.h` includes
all deterministic row correction and smoothing; `analysis.h` includes every
observed-component selector; `bayes.h` includes all three posterior models.
The older method-specific headers are compatibility wrappers. Include multiple
task headers when you actually call multiple domains, or `<itauba.h>` for all
declarations. [The function index](api-index.md) links every public function to
its adjacent header contract, including defaults and destruction functions.

Every public header compiles independently and contains C++ linkage guards. Deterministic headers do not include Bayesian headers. Including the umbrella supplies declarations and creates no execution or link requirement for an unused sampler. [The architecture guide](architecture.md) gives the dependency order and shows how to build without Bayesian modules. The library does not start threads, alter a process-wide random generator or retain process-global mutable analysis state. Different calls can run concurrently when callers provide independent mutable outputs and random states.

## Dimensions and coordinate conventions

Dense arrays are contiguous, row-major `double` values. For `X` with `n` observations and `p` variables, element `(i,j)` is `x[i*p+j]`. A vector is a one-row matrix for transformations. Components are rows of `S`, so `X = A S + R`, with `A` n-by-k, `S` k-by-p and `R` n-by-p. Dimensions are `size_t`, must be positive and must fit the implementation's size calculations. NaN and infinite inputs are rejected unless a particular function explicitly defines another rule.

Axes are separate arrays. A physical axis must be finite and strictly increasing. It can represent time, wavelength, frequency or any other ordered coordinate; the library does not assume a particular unit. Where `NULL` is documented, an index axis `0,1,...,p-1` is used. Area normalisation and integration carry axis units. Adjacent differences are unscaled sample differences. Savitzky–Golay derivatives require uniform spacing and are in intensity per axis-unit to the derivative order. AsLS, arPLS, airPLS and the Bayesian second-difference baseline prior act on channel indices even if another operation uses physical coordinates. Resample first when a uniform-grid model is scientifically intended.

Local background correction has either supplied neighbour indices and non-negative weights, or general Euclidean coordinates with any positive dimension and an explicit background-selection mask. It has no image-coordinate convention. Coordinate units and scaling determine which neighbours are close.

## Allocation and ownership

Input arrays are borrowed read-only for the duration of a call. The library never assumes ownership of a caller's arrays. Option pointers such as `fixed`, `initial_s` and `references` follow the same rule; retain their storage while the call executes.

Convenience transformations return an allocated `ita_matrix *`. Its `rows`, `cols` and `data` fields describe independently owned storage. Release the complete object with `ita_matrix_free`; do not free `data` separately. `ita_matrix_free(NULL)` is allowed. `ita_matrix_copy` copies the values; modifying the result never modifies the input. Arrays supplied to `_into` calls belong to the caller and must have the documented capacity. Inputs and outputs must not overlap unless a function explicitly permits it.

Compound results own their nested allocations. Destroy an `ita_unmix_result` with `ita_unmix_result_free`, an `ita_polish` with `ita_polish_free`, PCA and extraction results with their documented destruction functions, and an `ita_bayes_result` with `ita_bayes_result_free`. Spline, Kalman, extended posterior and draw-summary results also have dedicated destructors named in their headers. The despiking mask is a separate byte array released with `ita_free`. Never mix a compound result's destructor with manual destruction of its fields.

Allocation-returning calls initialise their result pointer to `NULL` before validation. `ita_model_result_free` destroys any result returned through `ita_model_run`, including its typed payload and auxiliary diagnostics. Optimisation interfaces explicitly document exceptions where `ITA_CONVERGENCE` or `ITA_INCREASE` returns an owned final iterate. Inspect the status before using the result, and destroy every non-NULL result, including these diagnostic iterates. A caller-owned output may contain partial work on error and should be disregarded unless the interface states otherwise.

## Recoverable status and stopping controls

`ita_status` distinguishes invalid arguments, allocation failure, size overflow, rank deficiency, numerical failure, non-convergence and an unacceptable objective increase. `ita_status_string` gives a static human-readable description. Status is returned to the caller; numerical routines do not print an error or terminate the process.

`ita_control` contains a finite `max_iter`, an optional absolute threshold `abs_tol`, and an optional relative threshold `rel_tol`. Zero disables an optional threshold. Both tolerances must be finite and non-negative. Each iterative method documents its objective and threshold units in its module guide: a residual sum of squares, a parameter change and an L1 residual are different quantities. Inner constrained solves in MCR have their own controls. Reaching an iteration limit is a diagnostic failure, not convergence. An objective increase outside the algorithm's roundoff allowance receives its own stopping reason.

The optional thresholds do not disable required stationarity checks or a
decomposition's machine-precision correlation floor. In particular, SVD reports
a dimensionless column-correlation quantity, not RSS. Read the selected method's
contract instead of reusing one tolerance numerically across all methods.

`ita_report` records `reason`, completed `iterations` and final `objective`. Direct methods report `ITA_STOP_DIRECT`. Use the named enum values rather than depending on their integer representations. `ITA_OK` with a relative stopping reason means only the documented numerical criterion was met; it does not prove a global optimum, physically correct factors or an appropriate data model.

```c
const double X[] = {1, 2, 3, 4};     /* n=2, p=2 */
const double S[] = {1, 0, 0, 1};     /* k=2, p=2 */
ita_control controls = ita_control_default();
ita_unmix_result *fit = NULL;
ita_status status = ita_fit(X, 2, 2, S, 2, ITA_NNLS, &controls, &fit);
if (status == ITA_OK) {
  /* fit->a is 2-by-2; fit->s and fit->residual are owned copies. */
}
ita_unmix_result_free(fit);
```

## Random state and Bayesian draws

`ita_rng` is an explicit local state. Initialising two states with the same seed reproduces their stream within this implementation. Randomised extraction, MCR and Bayesian options accept an explicit seed. Results are reproducible with the same build and arithmetic environment; bitwise equivalence across platforms and future versions is not promised. No routine uses C's process-global `rand` state.

Bayesian samplers expose warm-up, retained samples, thinning and independent chains. They return contiguous arrays whose outer dimensions are `[chain][retained sample]`; the final dimensions are `A[n][k]`, `S[k][p]`, optional `B[n][p]` and one noise variance per draw. For example, abundance `(i,r)` in retained draw `d` of chain `c` is:

```c
result->a[((c * result->samples + d) * result->observations + i)
          * result->components + r]
```

All fixed reference signals are retained in every `S` draw at their exact supplied values. A `NULL` baseline array means that the baseline model was disabled. Extract one scalar parameter across draws into `[chain][sample]` before calling `ita_bayes_diagnose`. It requires at least two chains and reports ordinary split R-hat, an autocorrelation-based ESS and Monte Carlo standard error. Completion of requested sweeps is not a convergence claim. See [the model guide](bayesian.md) before summarising free factors.

## Calling from Python

[`examples/python_api.py`](../examples/python_api.py) is a runnable standard-library `ctypes` example. Declare `argtypes` and `restype` for every used symbol. NumPy inputs should be finite, C-contiguous arrays of dtype `float64`, with their owner kept alive until the call returns. Use `np.ctypeslib.as_array` to view a C result, then `.copy()` before its destructor runs. A view into freed C memory is invalid. Python's allocator must never free Itauba's buffers.

The supported Python package now calls the C API through a native CPython
extension. It owns result storage and exposes the buffer protocol, so NumPy is
optional. Prefer that interface for new Python programs; the `ctypes` example
remains a useful illustration of the raw ABI. See [Python contracts](python.md)
for shapes, copying, exceptions and installation. The ABI may evolve before a
stable version.

## Propagating uncertainty through a calculation

`ita_draw_propagate` accepts a collection of same-shaped matrices, a callback and caller-owned context. The callback receives one borrowed input draw and output storage. It can invoke deterministic Itauba functions, write a scientific summary, and destroy any temporary result it creates. It must not retain or free the borrowed buffers. A callback error aborts the collection instead of dropping that draw. The returned matrix has one row per successful input draw and one column per requested summary value.

`ita_draw_summarise` computes marginal means, sample standard deviations, interpolated quantiles and optional positive-threshold exceedance frequencies from these outputs. It does not diagnose MCMC mixing, align free factors or provide a point-mass absence probability. `ita_extract_ensemble` reruns N-FINDR, ATGP or PPI on each supplied input draw and reports observed-row selection frequencies. Those frequencies reflect the supplied draw law and algorithm, not calibrated physical purity. See [the uncertainty guide](uncertainty.md) for posterior-specific examples and limits.
