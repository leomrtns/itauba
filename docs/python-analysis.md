# Select, unmix and calibrate in Python
Use one observation per row and one variable per column. The shapes below use `n` observations, `p` variables and `k` components. [Python array conventions](python.md#arrays-and-options)

## Select component spectra
```python
import itauba

x = [[1, 0], [0, 2], [.25, 1.5], [.5, 1]]
selected = itauba.run_model("atgp", x, components=2)
print(selected["indices"])
```

Try `nfindr`, `atgp`, `ppi`, `vca` or `fippi` with `components=k`. Results contain `signals[k,p]`, original row `indices` and a `report`. PPI and FIPPI also return per-row `counts`. VCA adds `diagnostics` with the SNR estimate, branch threshold, branch and SVD report. For FIPPI, `components` sets the initial candidate count. The final set can contain more rows.

N-FINDR takes `options={"starts": 4, "seed": 0}` and PPI takes `options={"projections": 1000, "seed": 0}`. VCA takes `options={"branch": "auto", "seed": 0}`. Other branch values are `"low"` and `"high"`. The typed calls are `extract`, `vca` and `fippi`. For `extract`, choose N-FINDR, ATGP or PPI with its `method` argument. Extreme rows can contain mixtures. [Extraction assumptions and options](extraction.md)

## Fit contributions or estimate both factors
```python
fixed_fit = itauba.run_model("nnls", x, references=selected["signals"])
ridge_fit = itauba.run_model(
    "ridge_mcr", x, components=2,
    options={"initial_s": selected["signals"], "lambda_a": .1, "lambda_s": .1},
)
```

Use `ucls` for signed coefficients, `nnls` for nonnegative coefficients and `fcls` for nonnegative coefficients that sum to one per row. All three take `references[k,p]` with full row rank. The typed `fit(x, references, method="nnls", control=None)` accepts the same names.

Use `mcr`, `ridge_mcr`, `huber_mcr` or `smooth_mcr` to estimate both contributions and spectra. Pass `components` and an optional `options` dictionary.

| Option | What it changes |
| --- | --- |
| `nonnegative` | Default true. Set false for signed factors. |
| `closure` | Default false. Set true for contribution rows that sum to one. Requires nonnegative fitting. |
| `fixed` | Reference spectra to hold fixed from the first component onwards. |
| `initial_s` | Starting spectra for all components. If omitted, `seed` sets reproducible initialisation. |
| `control`, `inner` | Stopping controls for outer updates and nested least-squares fits. |
| `lambda_a`, `lambda_s` | Ridge and smooth MCR. Both default to .001. They penalise squared contributions and squared free spectra, respectively. |
| `smoothness` | Smooth MCR. Defaults to 1. Penalises second differences across free spectral channels. Use positive ridge weights when fitting free spectra with positive smoothness. |
| `delta`, `weights`, `observed` | Huber MCR. The positive threshold `delta` defaults to 1. Optional nonnegative `weights` have one value per channel. Supply a 0/1 `observed` mask with the shape of `x` to omit entries. |

Read `a[n,k]`, `s[k,p]` and signed `residual[n,p]` from each result. Huber MCR gives NaN residuals for masked entries and channels with zero weight. Fixed-reference fits return one objective in `history`. MCR also records every complete outer update and reports the latest inner solve in `inner_report`. Ridge and smooth MCR include the penalties in their objectives. A solver limit can retain usable factors. Inspect the report before using them. [Fitting objectives, ambiguities and defaults](unmixing.md)

## Factor count data with Poisson NMF
```python
counts = [[4, 5], [6, 9]]
count_fit = itauba.run_model(
    "poisson_nmf", counts, components=1,
    options={"fixed": [[1, 2]], "background": [2, 1]},
)
```

Pass nonnegative observations in the original count scale. `background` is a known mean count per channel, supplied as one row for all observations or a matrix that matches `counts`. It defaults to zero. `fixed` holds leading spectra exactly, and `initial_s` starts the free spectra. The typed `poisson_nmf` function accepts the same inputs. Half the Poisson deviance is recorded in `report` and `history`. The residual is the observed count minus the fitted mean including background. [Poisson model and assumptions](unmixing.md)

## Calibrate a quantitative response with PLS1
```python
training = [[12, 20], [8, 20], [10, 22], [10, 18]]
calibration = itauba.run_model("pls1", training, y=[11, -1, 1, 9], components=1)
prediction = itauba.pls1_predict(calibration, [[11, 19]])
```

Supply one measured response per training row. The result keeps the model, training predictor `mean[1,p]`, `coefficients[1,p]`, `response_mean`, `intercept`, component count and training residual report. Keep the fit dictionary for prediction. New rows need the same channel order and count. The output has one column. The typed `pls1` function takes the same inputs. [Calibration and selection of component count](calibration.md)

## PCA and reconstruction
```python
fit = itauba.run_model("pca", x, components=1)
scores = itauba.pca_transform(fit, [[.4, 1.2]])
reconstructed = itauba.pca_reconstruct(fit, scores)
```

PCA centres the training columns and returns `scores[n,k]`, `loadings[k,p]`, training `mean[1,p]`, `singular_values[1,k]`, `variance_ratio[1,k]` and `report`. Omit scores in reconstruction to use the training scores. If the projection SVD reaches its iteration limit, the exception retains the report. [PCA and numerical controls](analysis.md)

## Integration and ordered observations
| Function | Result |
| --- | --- |
| `band_integral(axis, x, lower, upper, subtract_line=False)` | One integral per row, in amplitude × coordinate units. Set `subtract_line=True` to remove the line through the interpolated endpoints. |
| `distance(first, second, method="euclidean")` | One distance using equal-length vectors. Other methods are `sam` (radians), `cosine`, `correlation` and `sid`. |
| `entropy(x)` | One Shannon entropy in nats per nonnegative row. A zero-total row gives NaN. |
| `block_average(x, block_size, drop=False)` | Average rows in successive blocks. Set `drop=True` to omit a partial last block. |
| `autocorrelation(x, max_lag)` | Biased autocorrelation for each column at lags zero through `max_lag`. Constant columns give NaN. |
| `lag_distances(x, max_lag, method="euclidean")` | One mean row distance per lag, starting at lag one. Also accepts `cosine` or `correlation`. |

These use the typed functions. Supply time series in chronological row order. [Units and domains](analysis.md)

## Propagate supplied uncertainty
```python
draws = [[[1, 2]], [[2, 4]], [[3, 6]], [[4, 8]]]
values = itauba.draw_propagate(
    draws, draws=4, rows=1, cols=2, output_size=1,
    transform=lambda row: [row[0, 0] + 2 * row[0, 1]],
)
summary = itauba.draw_summarise(values, thresholds=[10])
```

`draw_propagate` calls the Python function on every complete matrix draw. Return exactly `output_size` values per call. A callback exception aborts propagation. `draw_summarise` takes at least two draws and returns means, sample standard deviations, quantiles and optional fractions strictly above the thresholds.

`extract_ensemble(values, draws, observations, variables, components, method="nfindr", options=None)` repeats extraction on matrices with matching row identities. It returns selected spectra, flattened zero-based indices in draw order, per-row selection frequencies and per-draw reports. Failed or limited extractions abort the ensemble. Preserve dependence within each draw. Selection frequencies describe the supplied draw distribution. [Uncertainty propagation and interpretation](uncertainty.md)
