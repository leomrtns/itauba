# Python storage, core operations and signal correction

These functions call the native C implementation directly. They do not use
`ctypes`, CFFI or an external executable. The C library itself does not depend on
Python. See [Python installation and interface](python.md) for installation and
[the signal algorithms](signals.md) and [smoothing algorithms](smoothing.md) for
equations, numerical choices and their limitations.

All numerical input arrays are copied before a calculation releases the GIL.
Ordinary lists, tuples, `array.array`, Itauba arrays and native numerical buffers
work without NumPy. NumPy arrays are also accepted, including strided arrays.
Vectors are one-row matrices. Matrix rows are observations/signals, and columns
are variables/ordered samples. Methods working across observations state that
explicitly. Coordinates and reference vectors must match the number of columns.

`itauba.Array(values)` creates an independently owned, immutable numerical array
of up to eight dimensions from a rectangular sequence or a compatible numerical
buffer. `itauba.Matrix` is an alias. Arrays expose `.shape`, integer and full
tuple indexing, ordinary leading-axis slicing, iteration and `.tolist()`. Slices
and partial indices return ordinary independent lists. `memoryview(result)`
exposes a read-only C-double buffer with shape and strides. With NumPy installed,
`numpy.asarray(result)` provides an array view retaining the owner; use `.copy()`
if writable storage is wanted. An output buffer remains alive while a consumer
holds a view, even after the original variable is deleted.

Errors from numerical code raise `itauba.Error`, with `.status` interpretable as
`itauba.Status`, `.report` and `.result` attributes. Allocation failures raise
`MemoryError`. Python argument conversion can raise ordinary `TypeError`,
`ValueError` or `OverflowError`. Iteration limits and unacceptable increases raise
`itauba.ConvergenceError`; inspect `.result` for a retained final iterate and
`.report` for its stopping information. Do not interpret an increase as
convergence. `itauba.StopReason` names report reason values. Reports preserve the
algorithm-specific objective and its units documented in the C algorithm guide.

Option dictionaries reject unknown keys. Iterative options accept a nested
`control={"max_iter": ..., "abs_tol": ..., "rel_tol": ...}` dictionary. These
three keys can alternatively appear directly in the options dictionary. Zero
tolerances disable optional tests; the positive iteration limit remains finite.
When a nested control is supplied, its values take precedence over outer control
keys. Algorithm-specific defaults below are inherited from the C API.

## Core numerical calls

`lstsq(a, y)` takes an observations-by-predictors design and a response with one
value per observation. It returns a one-row coefficient array. The design must
have at least as many rows as columns and full column rank. Pivoted Householder
QR avoids normal equations; rank deficiency raises `Error` with status `RANK`.

`random(seed=0, count=1, distribution="uniform")` returns a one-dimensional array
of local random draws. `distribution="normal"` selects independent standard
normal draws; uniform draws lie strictly between zero and one. Every call starts
a new stream at its explicit unsigned 64-bit seed, including zero. Calls do not
affect Python's or NumPy's random state. Repeated calls with the same seed,
distribution and count reproduce the same sequence. Use model-specific seed
controls for Bayesian inference. This function does not maintain a hidden stream
between calls.

## Transformations

| Function | Arguments and result |
|---|---|
| `normalise(x, method="vector", axis=None)` | Return a same-shape array. Methods are `area`, `sum`, `mean`, `vector`, `range`, `zero`, `zscore`, or their C enum values 0–6. Area requires an increasing physical axis; other methods ignore it. Constant centred rows remain zero; undefined nonzero divisors raise an error. |
| `difference(x)` | Return rows × (columns−1) adjacent differences. These preserve amplitude units; they do not divide by coordinate spacing. |
| `resample(x, axis, new_axis)` | Return rows × len(new_axis) linearly interpolated values. Axes increase strictly and new coordinates must remain inside the original domain. |
| `savgol(x, axis, window=5, order=2, derivative=0)` | Return same-shape smoothed values or derivatives. The physical axis must be uniformly spaced, the window odd and at least three, and `derivative <= order < window`. Units are amplitude/axis^derivative. Boundary windows interpolate locally. |

## Baseline correction and spike repair

`baseline(x, axis=None, options=None)` returns `{"values": Array,
"reports": list}` containing estimated baselines and one report per row.
`baseline_correct` has the same signature and returns signed `x-baseline`
residuals. Neither shifts nor clips negative residuals.

Baseline options are:

| Key | Default and meaning |
|---|---|
| `method` | `"asls"`; alternatives `"polynomial"`, `"rubberband"`, `"opening"`, `"arpls"`, `"airpls"` or C enum codes 0–5. |
| `lambda` | `1e5`, the positive curvature penalty for AsLS, arPLS and airPLS. It acts on channel second differences. |
| `asymmetry` | `.01`, AsLS only. Positive residuals use this weight and the other residuals use `1-p`. |
| `order` | `3`, the polynomial degree, used only by polynomial fitting. |
| `window` | `51`, an odd opening width in samples, used only by opening. It must fit the signal when opening is selected. |
| `control` | `{max_iter:100, abs_tol:0, rel_tol:1e-8}` for AsLS and polynomial fitting. arPLS and airPLS default to `{max_iter:50, abs_tol:0, rel_tol:1e-3}`. [Method-specific stopping quantities](signals.md#penalised-baselines) |

The axis defaults to sample indices. Rubberband and polynomial fitting can use
physical coordinates. The three penalised methods and morphological opening use
channel indices. At least three columns are required. Convergence exceptions
can retain the same dictionary structure as a successful return. With the
common API, `itauba.run_model("arpls", x)` returns the signed correction and
`itauba.run_model("arpls", x, estimate=True)` returns the baseline.

`despike(x, axis=None, window=5, max_width=1, threshold=6)` returns
`{"values": Array, "mask": Array}`. Both arrays have the input shape; the mask
contains numeric zero/one indicators. The algorithm detects narrow positive
interior spikes and interpolates repairs. The odd window must fit the number of
columns, `1 <= max_width < window`, and threshold must be positive. The optional
axis supplies physical interpolation coordinates; otherwise indices are used.

## Background operations

`subtract_percentile(x, q=0)` subtracts each column's quantile **across rows** and
returns signed residuals. `q` is a probability in `[0,1]`; zero subtracts minima.

`emsc(x, axis=None, reference=None, order=2)` fits an additive polynomial and
reference amplitude, removes the polynomial, then divides by the fitted
amplitude. The default reference is the across-row mean signal; the default axis
is sample indices. Require `0 <= order < columns-1`. Confounding/rank deficiency
and zero reference amplitude raise recoverable errors.

`median_polish(x, options=None)` returns `residual`, `row_effects` (rows × 1),
`column_effects` (1 × columns) and `report`. Their additive sum reconstructs the
input; the column effects include the overall level. Default controls are
`max_iter=1000`, `abs_tol=0`, `rel_tol=1e-8`. The absolute test uses removed median
movement; the relative test uses L1 objective improvement. Limits retain results.

`local_background(x, neighbours, weights=None, strength=1)` accepts an
observations-by-k matrix of integer row indices. Optional nonnegative weights
have the same shape; every row needs positive total weight. The result is the
input minus `strength` times its weighted background. Inputs remain unchanged.

`local_background_coords(x, coordinates, background, k=1, weighted=True,
strength=1)` finds neighbours among rows marked nonzero by `background`, which
has one entry per observation. Coordinates are observations × dimensions; a
vector can represent time or any single coordinate. `weighted=True` uses inverse
distance, otherwise equal weights. A marked row can select itself. There must be
at least `k` marked rows. These operations have no image-coordinate assumptions.

## LOWESS and splines

`lowess(x, axis, options=None)` returns `values` and per-row `reports`. The axis
contains increasing physical coordinates. Options are `neighbours` (default zero
selects max(3, ceil(2*columns/3)), capped at columns), `robust=True`, and controls
`max_iter=20`, `abs_tol=0`, `rel_tol=1e-6`. Each iteration is a complete local
linear smoothing pass; robust reweighting uses residual bisquare weights.
Absolute stopping bounds maximum fitted change; relative stopping divides that
change by the previous scale. These are reweighting controls, not a general
least-squares optimisation. Limits retain the final values and reports.

`spline_fit(x, axis, weights=None, lambda_=1)` returns a dictionary with a private
`model` owner plus `fitted`, `axis`, `second_derivatives` and per-row `objective`
arrays. It fits natural cubic smoothing splines with zero endpoint curvature.
`weights` supplies one positive weight per column; omission gives equal weights.
`lambda_ >= 0` multiplies integrated squared physical second derivative. The
objective is weighted RSS plus that penalty. The direct band solve has no
iteration limit. Keep the returned dictionary for repeated evaluation.

`spline_evaluate(spline, new_axis, derivative=0)` accepts that dictionary or its
`model` object and evaluates values/derivatives of order 0–3 inside the fitted
domain. Output units are amplitude/axis^derivative. The opaque model owns its
native memory until its last Python reference disappears; callers do not free it.

`spline_smooth(x, axis, weights=None, lambda_=1)` returns only fitted values at
the original coordinates and discards the reusable model. `spline_penalty(axis)`
returns the dense exact natural-spline roughness matrix, whose constant/linear
null space means it is not a proper baseline prior by itself. The penalty needs
quadratic storage; the ordinary fitter uses the band structure instead.
