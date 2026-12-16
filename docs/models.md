# Model catalogue and common API
Use `<itauba/model.h>` when an application needs to select models at runtime. Put the observed matrix, its shape and any axis in an `ita_model_request`. The selector chooses the operation. Supply only the relevant options and inspect the matching member of the result. The same dispatcher handles signal correction, extraction, fitting, calibration, state estimation and posterior models.

Inputs are borrowed for the call. Every returned result is independently owned by Itauba and released with `ita_model_result_free`. The operation can retain a diagnostic result after `ITA_CONVERGENCE` or `ITA_INCREASE`. Check the returned status and release any non-null result. Consult the method guide for how to interpret those iterates and reports.

## Run a model in C
The following program fits the same two observations against the same reference spectra using UCLS, NNLS and FCLS. Only the selector changes. The first observation contains more signal than can be represented by a unit-sum combination of the chosen references, so its FCLS coefficients differ.

```c
#include <stdio.h>
#include <itauba/model.h>

int main(void)
{
  const double x[] = {2, 2, 0.4, 1.2};
  const double references[] = {1, 0, 0, 2};
  const ita_model_method methods[] = {ITA_MODEL_UCLS, ITA_MODEL_NNLS, ITA_MODEL_FCLS};

  for (size_t i = 0; i < sizeof methods / sizeof methods[0]; ++i) {
    ita_model_request request = ita_model_request_default(methods[i]);
    request.x = x;
    request.rows = 2;
    request.cols = 2;
    request.components = 2;
    request.options.fit.references = references;

    ita_model_result *result = NULL;
    ita_status status = ita_model_run(&request, &result);
    if (status != ITA_OK) {
      fprintf(stderr, "%s\n", ita_status_string(status));
      ita_model_result_free(result);
      return 1;
    }
    const ita_matrix *a = result->value.unmix->a;
    printf("%.6g %.6g\n", a->data[0], a->data[1]);
    ita_model_result_free(result);
  }
  return 0;
}
```

See [linking the shared library](dynamic-library.md) for standalone build commands. To build a selector in a larger application, call `ita_model_count()` and enumerate `ita_model_get(i)` for indices starting at zero. Each record contains its selector, name, result kind and availability. The availability field reflects the library build. Bayesian methods require `ITAUBA_WITH_BAYES=ON`.

In Python, `itauba.run_model(method, x, **options)` accepts the names below. `itauba.model_methods()` lists the selectors available in the imported build. For example, `itauba.run_model("fcls", x, references=references)` returns the same dictionary as the fixed-reference convenience function. See [Python contracts](python.md).

## Correction and smoothing
C selectors use the prefix `ITA_MODEL_` followed by the upper-case name in the first column. Each group specifies any data in addition to the observed matrix. For baseline selectors, the default matrix is the signed correction. Set `request.options.baseline.estimate = 1` in C or `estimate=True` in Python to return the estimated baseline.

| Selector | Required data and main options | Returned result and method reference |
| --- | --- | --- |
| `normalise` | Transformation, physical axis for area | Matrix. Row scaling and centring. [Signal guide](signals.md) |
| `resample`, `difference` | Two increasing axes for resampling. Differences use adjacent columns | Matrix. [Signal guide](signals.md) |
| `savgol` | Uniform axis, window, order, derivative | Matrix in the requested amplitude or derivative units. [Savitzky–Golay](signals.md#mathematical-references-and-provenance) |
| `lowess` | Increasing axis, neighbourhood and optional robust reweighting | Matrix and row reports. [Cleveland](smoothing.md#validation-and-provenance) |
| `spline` | Increasing axis, curvature penalty, optional common weights | Retained spline with fitted values, axis and second derivatives. Evaluate it on new knots with the typed spline API. [Reinsch](smoothing.md#validation-and-provenance) |
| `asls`, `arpls`, `airpls` | Index-based curvature penalty and method-specific reweighting controls | Matrix and row reports. [Eilers–Boelens, Baek and Zhang](signals.md#penalised-baselines) |
| `polynomial`, `rubberband`, `opening` | Polynomial degree, increasing axis for the hull, or opening window | Matrix and row reports. [Polynomial, hull and morphology sources](signals.md#mathematical-references-and-provenance) |
| `despike` | Window, width and threshold, optional axis | Corrected matrix and byte mask. [Rules and constraints](signals.md) |
| `subtract_percentile` | Across-row quantile | Matrix. [Interpolation rule](signals.md) |
| `emsc` | Degree, optional axis and reference | Matrix corrected for fitted additive background and reference amplitude. [Martens–Stark](signals.md#mathematical-references-and-provenance) |
| `median_polish` | Optional iteration controls | Residuals, additive row and column effects, and a report. [Tukey](signals.md#mathematical-references-and-provenance) |
| `local_background`, `local_background_coords` | Explicit neighbours and weights, or coordinates and a candidate mask | Signed matrix. [Neighbour and weighting rules](signals.md) |

## Mixtures, extraction and calibration
| Selector | Required data and main options | Returned result and method reference |
| --- | --- | --- |
| `pca` | Number of components, optional SVD controls | Centred scores, loadings, variance ratios and training means. [PCA](analysis.md) |
| `nfindr`, `atgp`, `ppi` | Count and, where applicable, random seed or search controls | Observed spectra and original row indices, with extra counts for PPI. [Winter, Ren–Chang and Boardman et al.](analysis.md#references-and-provenance) |
| `vca`, `fippi` | Component count for VCA or starting count for FIPPI | Observed spectra and indices. FIPPI can retain additional candidates. [Extraction guide and references](extraction.md) |
| `ucls`, `nnls`, `fcls` | Fixed reference spectra and their row count | Contributions, copied reference spectra and signed residuals. UCLS is unrestricted, NNLS enforces non-negativity, FCLS also enforces unit sum. [Least-squares fitting](unmixing.md) |
| `mcr`, `ridge_mcr` | Component count, optional initial spectra and fixed prefix, constraints and penalties | Contributions, estimated spectra, residuals and objective history. [MCR and ridge references](unmixing.md) |
| `pls1` | Labelled scalar responses and latent-component count | Training means, regression coefficients, intercept and report. Use `ita_pls1_predict` for new spectra. [Wold et al. and Geladi–Kowalski](calibration.md) |

## State and posterior models
| Selector | Required data and main options | Returned result and method reference |
| --- | --- | --- |
| `kalman` | Time-ordered observations, supplied linear Gaussian model, optional measurement mask | Filtered and predicted moments, innovations and log likelihood. Use the retained filter to smooth or sample paths. [Kalman and Rauch–Tung–Striebel](kalman.md#validation-and-references) |
| `bayes` | Component count, optional fixed/initial spectra, priors and schedule | Draws of non-negative factors, noise and optional signed baselines. [Bayesian factors](bayesian.md#references) |
| `bayes_smooth` | Prior and schedule, physical axis for a spline prior | Standalone baseline draws. [Bayesian smoothing](bayesian-smoothing.md) |
| `bayes_extended` | Reference means, group allocation, priors and schedule | Draws of contributions, uncertain spectra and noise. [Uncertain references and acquisitions](bayesian-extensions.md) |

## C request fields and result members
All rows share `request.x`, `rows` and `cols`. Supply increasing coordinates in `request.axis` when the method calls for them. Set `request.components` for PCA, extraction, unmixing, calibration and Bayesian factor models. The table gives the remaining fields under `request.options` and the active member of `result->value`.

| Selector | Fields under `options` | Member under `value` |
| --- | --- | --- |
| `normalise` | `normalise` (default `ITA_NORM_VECTOR`) | `matrix` |
| `resample`, `difference` | `resample.axis`, `resample.cols` for the new grid. Difference has no extra fields | `matrix` |
| `savgol` | `savgol.window` (5), `savgol.order` (2), `savgol.derivative` (0) | `matrix` |
| Baselines | `baseline.parameters`, `baseline.estimate` (0) | `matrix` |
| `despike` | `despike.window` (5), `despike.max_width` (1), `despike.threshold` (6) | `matrix` |
| `subtract_percentile` | `percentile` (0, which subtracts the minimum) | `matrix` |
| `emsc` | `emsc.reference`, `emsc.order` (2) | `matrix` |
| `median_polish` | `median_polish` control pointer | `polish` |
| `local_background`, `local_background_coords` | `background.neighbours` and `background.weights`, or `background.coordinates`, `background.dimensions`, `background.mask` and `background.weighted` (1). Both use `background.k` (1) and `background.strength` (1) | `matrix` |
| `lowess` | `lowess` options pointer | `matrix` |
| `spline` | `spline.weights`, `spline.lambda` (1) | `spline` |
| `pca` | `pca` control pointer | `pca` |
| `nfindr`, `atgp`, `ppi` | `extract` options pointer | `extraction` |
| `vca`, `fippi` | `vca` or `fippi` options pointer | `extraction` |
| `ucls`, `nnls`, `fcls` | `fit.references`, `fit.control` | `unmix` |
| `mcr`, `ridge_mcr` | `mcr` or `ridge_mcr` options pointer | `unmix` |
| `pls1` | `pls1_response` | `pls1` |
| `kalman` | `kalman.model`, `kalman.observed` | `kalman` |
| `bayes` | `bayes.references`, `bayes.initial_s`, `bayes.fixed_count`, `bayes.parameters` | `bayes` |
| `bayes_smooth` | `bayes_smooth.prior_mean`, `bayes_smooth.parameters` | `bayes_smooth` |
| `bayes_extended` | `bayes_extended.group_ids`, `bayes_extended.groups` (1), `bayes_extended.reference_mean`, `bayes_extended.fixed_a`, `bayes_extended.fixed_count`, `bayes_extended.parameters` | `bayes_extended` |

Null optional parameter pointers select the typed solver's defaults. The baseline selector determines the method even when passing a customised `baseline.parameters` struct. Some defaults require larger matrices, such as a five-channel Savitzky–Golay window or a 51-channel morphological opening. Set a valid window for shorter signals. Keep `result->kind` and `value` intact until destruction. The common result also holds `row_reports` and `row_report_count` for baselines and LOWESS, `mask` for despiking, `vca_diagnostics` for VCA and an aggregate `report` for PCA, extraction, polish, unmixing and PLS1.

The specialised functions also expose operations on a fitted result, including PCA projection and reconstruction, PLS1 prediction, spline evaluation, Kalman smoothing and trajectory sampling, and Bayesian prediction. The [C storage guide](api.md) describes their lifetimes. Integration, distances, generic draw propagation and other supporting operations are indexed in the [public function index](api-index.md).
