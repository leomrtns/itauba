# Correct and smooth signals in Python
Pass one spectrum per row. Use a common set of channels for all rows. [Python array conventions](python.md#arrays-and-options)

## Correct a baseline
```python
import itauba

x = [[2, 2, 2, 7, 2, 2, 2]]
corrected = itauba.run_model("rubberband", x)
baseline = itauba.run_model("rubberband", x, estimate=True)
print(corrected["values"].tolist())  # [[0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]]
```

Choose `asls`, `arpls`, `airpls`, `polynomial`, `rubberband` or `opening`. All six return a dictionary with a `values` array and one report per row in `reports`. A correction gives signed measured-minus-baseline values. Use `estimate=True` for the baseline itself. The typed `baseline` and `baseline_correct` functions take the method name in their `options` dictionary.

| Method | Arguments to change |
| --- | --- |
| AsLS, arPLS, airPLS | `options={"lambda": 1e5}` sets the curvature penalty on channel indices. AsLS also takes `asymmetry` (default .01). |
| Polynomial | `options={"order": 3}` sets the degree. Supply `axis` for physical coordinates. |
| Rubberband | Supply `axis` for physical coordinates. |
| Opening | `options={"window": 51}` sets an odd width in samples. Choose a width that fits the spectrum. |

Each baseline needs at least three channels. AsLS and polynomial default to 100 iterations and a relative tolerance of `1e-8`. arPLS and airPLS default to 50 iterations and `1e-3`. Set `options={"control": {"max_iter": ...}}` to change the limit. A limit can retain the values and reports in `ConvergenceError.result`. [Baseline equations and stopping rules](signals.md)

## Transform or repair a spectrum
The function names below also work as `run_model` selectors. Supply their arguments after `x` as keywords.

| Function | Use and result |
| --- | --- |
| `normalise(x, method="vector", axis=None)` | Scale each row, returning the same shape. Select `area`, `sum`, `mean`, `vector`, `range`, `zero` or `zscore`. Area needs an increasing physical axis. |
| `difference(x)` | Return adjacent differences with one fewer column. Differences have the input amplitude units. |
| `resample(x, axis, new_axis)` | Interpolate rows at increasing coordinates inside the measured domain. |
| `savgol(x, axis, window=5, order=2, derivative=0)` | Smooth or differentiate on an evenly spaced physical axis. Use an odd window of at least three and `derivative <= order < window`. Derivative units are amplitude divided by axis units to the chosen order. |
| `despike(x, axis=None, window=5, max_width=1, threshold=6)` | Repair narrow positive interior spikes by interpolation. Returns `values` and a same-shape zero/one `mask`. Supply physical interpolation coordinates or use channel indices. |

[Signal methods and references](signals.md)

## Remove background or scatter
| Function | Use and result |
| --- | --- |
| `subtract_percentile(x, q=0)` | Subtract a quantile across rows, separately for each channel. Use a probability in `[0,1]`. |
| `emsc(x, axis=None, reference=None, order=2)` | Remove a fitted polynomial and divide by fitted reference amplitude. The default reference is the mean spectrum. |
| `median_polish(x, options=None)` | Return `residual`, `row_effects`, `column_effects` and `report`. Adding the residual and both effects reconstructs the input. |
| `local_background(x, neighbours, weights=None, strength=1)` | Subtract a weighted background of explicitly indexed rows. The indices and optional weights have shape `(rows,k)`. |
| `local_background_coords(x, coordinates, background, k=1, weighted=True, strength=1)` | Choose neighbours among rows marked by `background`. Give one coordinate row per observation. A marked row can select itself. Set `weighted=False` for equal weights. |

[Background and scatter correction](signals.md)

## Fit a smooth curve
`lowess(x, axis, options=None)` returns `values` and one report per row. Supply increasing physical coordinates. Set `neighbours` to select the local sample count or leave it at zero for the default. Set `robust=False` to use the ordinary local-linear fit.

```python
axis = [0., .5, 1.5, 3.]
spline = itauba.run_model("spline", [[1., 2., 2., 4.]], axis=axis, lambda_=2)
values_between_knots = itauba.spline_evaluate(spline, [.25, 1., 2.])
```

The spline returns `fitted`, `axis`, `second_derivatives`, `objective` and a reusable `model`. Pass one positive weight per channel in `weights` to replace the default equal weights. `lambda_` controls curvature in physical units. Evaluate inside the fitted domain. `derivative=0` returns values and orders 1–3 give physical derivatives. The typed `spline_smooth` returns only the fitted rows. `spline_penalty(axis)` returns the dense roughness matrix. [LOWESS and spline equations](smoothing.md)

## Core numerical calls
`lstsq(a, y)` takes one design row and one response per observation and returns coefficients in a single row. The design needs full column rank. `random(seed=0, count=1, distribution="uniform")` draws reproducibly from a local stream. Choose `distribution="normal"` for standard normal draws. Both calls are available through their typed functions.
