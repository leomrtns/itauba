# Native Python analysis and uncertainty reference

These functions are compiled CPython adapters to the numerical C API. They use
the same algorithms and constraints as the C routines; they do not reimplement
the calculations in Python. Start with [Python installation and common array
rules](python.md). The [C API index](api-index.md) describes the corresponding
lower-level entry points and ownership variants.

Every vector represents **one observation**, with its entries as variables.
An ordinary matrix has observations in rows and variables in columns. Supply
`[[0], [1], [2]]` when the three numbers are consecutive scalar observations.
Inputs are copied before numerical work, and every returned `itauba.Array`
owns independent storage. Use `.shape`, `.tolist()`, a `memoryview`, or optional
`numpy.asarray(array)` to inspect results. Arrays returned here are immutable.

Numerical work releases the GIL except when calling a Python function through
`draw_propagate`. Options are dictionaries; unknown names raise an exception.
Nested stopping controls contain `max_iter`, `abs_tol` and `rel_tol`. A finite
iteration limit always remains in force, even when both tolerances are zero.

## PCA and reconstruction

```python
import itauba

x = [[12, 20], [8, 20], [10, 21], [10, 19]]
fit = itauba.pca(x, 1)
denoised = itauba.pca_reconstruct(fit)
new_scores = itauba.pca_transform(fit, [[11, 20]])
```

| Function | Parameters and result |
|---|---|
| `pca(x, components, control=None)` | Centre `x[n,p]` and retain `k=components`, where `1<=k<=min(n,p)`. Return a dictionary with `mean[1,p]`, `singular_values[1,k]`, `scores[n,k]`, `loadings[k,p]`, `variance_ratio[1,k]` and `report`. Variance ratios use the full singular spectrum as denominator. |
| `pca_transform(fit, x)` | Project `x[n,p]` using a PCA result's retained loadings and training mean. Return `scores[n,k]`; no SVD is repeated. |
| `pca_reconstruct(fit, scores=None)` | Return `x[n,p]` from supplied `scores[n,k]`; omitted scores reconstruct the training observations. The training mean is restored. |

PCA controls default to `{max_iter: 100, abs_tol: 0, rel_tol: 8*DBL_EPSILON}`.
The report objective is the maximum dimensionless correlation between working
non-null SVD columns, not reconstruction RSS. An exhausted decomposition raises
`ConvergenceError` with `result=None` and an inspectable `report`.

PCA results are dictionaries for inspection and serialisation. If constructing
one manually, preserve the relationship between mean, loadings and scores;
projection/reconstruction validate their dimensions and finite entries. There
is no assumption that discarded components represent physical background.
See [PCA and analysis](analysis.md).

## Observed-component extraction

| Function | Parameters and result |
|---|---|
| `extract(x, components, method='nfindr', options=None)` | Select observed rows of `x[n,p]`. `method` is `nfindr`, `atgp` or `ppi` (or its C enum integer). Return `signals[k,p]`, exact zero-based `indices[k]`, optional per-observation integer `counts[n]`, and `report`. |
| `vca(x, components, options=None)` | Select `k` observed rows using VCA. Return the same fields plus `diagnostics`, containing `snr_db`, `threshold_db`, integer `branch` and `svd_report`. |
| `fippi(x, initial_components, control=None)` | Seed with ATGP and grow the deterministic iterative-skewer candidate set. The final number of signal rows can exceed `initial_components`. Return signals, indices, counts and report. |

`extract` accepts the following option keys:

| Key | Default and interpretation |
|---|---|
| `starts` | `4` independent N-FINDR starts. |
| `projections` | `1000` PPI random directions. |
| `seed` | `0`, a reproducible local unsigned 64-bit seed. ATGP is deterministic. |
| `control` | N-FINDR whole-sweep controls, default `{max_iter: 100, abs_tol: 0, rel_tol: 1e-12}`. Absolute tolerance measures log-volume gain; relative tolerance measures fractional volume gain. |
| `svd_control` | Projection SVD controls, default `{max_iter: 100, abs_tol: 0, rel_tol: 8*DBL_EPSILON}`; these bound dimensionless column correlation. |

`vca` accepts `seed=0`, `branch='auto'` and `svd_control` with the same SVD
defaults. Branch can also be `'low'` or `'high'` for sensitivity analysis; the
diagnostics encode auto/low/high as `0/1/2`. `fippi` controls default to
`{max_iter: 1000, abs_tol: 0, rel_tol: 0}`. Its absolute tolerance measures added
candidate count and its relative tolerance added/previous candidate count.

All selectors return original observed rows. N-FINDR performs a local simplex
search; none establishes that an extreme observation is physically pure.
An exhausted N-FINDR exchange search or FIPPI sweep retains its current set in
`ConvergenceError.result`. An exhausted projection SVD retains no selected set.
See [component extraction](extraction.md) and [N-FINDR details](analysis.md).

## Integration, distances and ordered observations

| Function | Dimensions, units and edge cases |
|---|---|
| `band_integral(axis, x, lower, upper, subtract_line=False)` | Integrate each `x[n,p]` row over increasing physical `axis[p]`, with bounds inside its domain. Piecewise-linear interpolation gives output `[n,1]` in amplitude × coordinate units. `subtract_line=True` removes the chord through interpolated endpoints before integration. |
| `distance(first, second, method='euclidean')` | Compare equal-length vectors. Methods: `euclidean`, `sam` (radians), `cosine`, `correlation`, `sid`. Zero norms and constant correlations fail. SID requires nonnegative inputs and can return infinity for disjoint support. Output is a Python float. |
| `entropy(x)` | Return Shannon composition entropy `[n,1]` in nats for nonnegative `x[n,k]`; rows are normalised internally. A zero-total row gives NaN. This does not measure posterior uncertainty. |
| `block_average(x, block_size, drop=False)` | Average consecutive observation rows of `x[n,p]`, returning `[floor(n/block_size),p]`. Reject an incomplete final block unless `drop=True`. |
| `autocorrelation(x, max_lag)` | Return biased ACF `[(max_lag+1),p]` over ordered rows, starting with lag zero. Require `0<=max_lag<n`. Constant columns give NaN. |
| `lag_distances(x, max_lag, method='euclidean')` | Return mean row distances `[max_lag,1]` for lags `1..max_lag`, with `1<=max_lag<n`. Supported methods here are `euclidean`, `cosine` and `correlation`. Undefined pairs fail the call; they are never silently omitted. |

Ordered-row operations use row order; they do not infer missing time points or
irregular time intervals. Their mathematical conventions are in
[analysis](analysis.md).

## Fixed-reference fitting and MCR-ALS

```python
references = [[1, 0], [0, 2]]
fit = itauba.fit([[2, 2]], references, method='fcls')
assert abs(fit['a'][0, 0] - 0.4) < 1e-12
```

`fit(x, references, method='nnls', control=None)` models
`x[n,p] = a[n,k] @ references[k,p] + residual[n,p]`. The reference rows must
have full numerical rank and `1<=k<=p`. Supported methods are `'ucls'`, `'nnls'`
and `'fcls'`. FCLS enforces nonnegative coefficients and sum-to-one during
optimisation; it does not rescale an NNLS solution afterwards.

The result dictionary contains `a[n,k]`, copied `s[k,p]`, signed
`residual[n,p]`, `report`, `inner_report`, and `history=None`. Default controls
are `{max_iter: 1000, abs_tol: 0, rel_tol: 1e-8}`. Absolute tolerance is residual
sum of squares (RSS), and relative tolerance measures nonnegative relative
RSS improvement. Constrained iteration limits raise `ConvergenceError` with
the feasible final result and report attached.

`mcr(x, components, options=None)` estimates both factors. It returns the same
dictionary, with `history[1,h]` containing initial RSS and complete outer-update
RSS values. The outer `report` and latest nested `inner_report` count different
iterations and must not be conflated.

| MCR option | Default and interpretation |
|---|---|
| `nonnegative` | `True`: require nonnegative input and fit nonnegative factors. Set `False` for explicitly signed fitting. |
| `closure` | `False`: optionally constrain each contribution row to sum to one; requires nonnegative fitting. |
| `fixed` | `None`, or a `[fixed_count,p]` matrix holding the first signal rows exactly fixed. The count is inferred from its rows and cannot exceed `components`. |
| `initial_s` | `None`, or all initial `[components,p]` signal rows. |
| `seed` | `1`, used for local initialisation only without `initial_s`. |
| `control` | Outer controls `{max_iter: 200, abs_tol: 1e-16, rel_tol: 1e-8}`. Objective and absolute threshold are total RSS; relative tolerance measures nonnegative relative RSS improvement. |
| `inner` | Per-response constrained controls `{max_iter: 1000, abs_tol: 0, rel_tol: 1e-12}`. Objective and absolute threshold are response RSS. |

MCR iteration-limit and unacceptable-increase exceptions retain diagnostic
factors in `.result`. Numerical and rank failures have no result. Fixed signals
remain exact, and residuals remain signed. Local convergence does not remove
scale, permutation or broader factorisation ambiguity. See
[unmixing and stopping criteria](unmixing.md).

## Ridge MCR and PLS1
`ridge_mcr(x, components, options=None)` has the same options and result structure as `mcr` plus independent, non-negative `lambda_a` and `lambda_s` parameters. Both default to 0.001. `report`, `inner_report` and `history` use the corresponding penalised objective. The residual matrix retains the signed data error. `itauba.run_model("ridge_mcr", x, components=2, options={"lambda_a": 0.01, "lambda_s": 0.01})` selects this fit through the common API. [Ridge MCR](unmixing.md#ridge-regularised-mcr-als)

`pls1(x, y, components)` accepts one labelled response per observation and returns a dictionary with the fitted `model`, `components`, `report`, `mean` and `coefficients` arrays of shape `[1,p]`, and the scalar `intercept` and `response_mean`. `pls1_predict(fit, x)` accepts that dictionary or its retained `model`. The prediction matrix has one column. Fit through the common API with `itauba.run_model("pls1", x, y=y, components=2)`. [Calibration and validation](calibration.md)

## Propagating supplied uncertainty

```python
draws = [[[1, 2]], [[2, 4]], [[3, 6]], [[4, 8]]]
quantity = itauba.draw_propagate(
    draws, draws=4, rows=1, cols=2, output_size=1,
    transform=lambda x: [x[0, 0] + 2*x[0, 1]],
)
summary = itauba.draw_summarise(quantity, thresholds=[10])
```

`draw_summarise(values, lower_probability=0.025, upper_probability=0.975,
thresholds=None)` accepts `[draws,variables]` finite values with `draws>=2`.
Require `0<=lower_probability<=.5<=upper_probability<=1`. It returns `[1,variables]`
arrays `mean`, `standard_deviation`, `lower`, `median`, `upper`, and optional
`exceedance`. Standard deviation uses denominator `draws-1`; exceedance is the
fraction **strictly greater** than each supplied variable threshold. This is
sample SD, not Monte Carlo standard error.

`draw_propagate(values, draws, rows, cols, output_size, transform)` accepts a
flat or nested array with exactly `draws*rows*cols` finite entries in C order.
It calls `transform(matrix)` serially for every complete `[rows,cols]` draw.
The callback returns exactly `output_size` finite numbers, and the result is
`[draws,output_size]`. A callback receives an owned immutable array, which it may
safely retain. Python exceptions propagate unchanged. A failed draw aborts the
whole call; no draws are discarded. The GIL remains held for this operation
because its callback is Python code.

`extract_ensemble(values, draws, observations, variables, components,
method='nfindr', options=None)` accepts complete `[draws,n,p]` matrices with
consistent observation identities. Methods and options follow `extract`. It
returns `signals[draws,k,p]`, flat exact integer `indices[draws*k]` in draw-major
order, `selection_frequency[1,n]`, and a list of per-draw `reports`. A failed or
limited extraction aborts the ensemble rather than dropping a draw.

These operations do not run Bayesian inference, generate a bootstrap, assess
mixing, or align free factors. They propagate whichever joint distribution the
caller supplied. Selection frequencies concern observed-row selection under
that law; they are not probabilities of physical purity. Preserve within-draw
dependence, and align factors where necessary before summaries. See
[uncertainty propagation](uncertainty.md) and [Bayesian interpretation](bayesian.md).

## Failures and retained results

Malformed Python arguments, unknown options and inconsistent wrapper shapes
raise `TypeError` or `ValueError`. Recoverable numerical failures raise
`itauba.Error` with integer `.status`; allocation failure raises `MemoryError`.
`itauba.ConvergenceError` additionally identifies an exhausted bound or an
unacceptable objective increase. Numerical exceptions expose `.result` and
`.report`, which are `None` when no valid object or report exists. A retained
result is independently owned and remains usable after handling the exception.

```python
try:
    fit = itauba.fit([[2, 2]], [[1, 0], [0, 2]],
                     control={'max_iter': 1, 'abs_tol': 0, 'rel_tol': 0})
except itauba.ConvergenceError as error:
    final_feasible_fit = error.result
    stopping_report = error.report
```

Inspect the status and stopping reason before accepting a retained iterate.
A small RSS does not establish MCMC convergence or scientific adequacy.
