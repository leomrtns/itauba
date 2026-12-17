# Model catalogue
To remove a slowly varying baseline, start with AsLS or arPLS. To fit abundances against known spectra, use UCLS, NNLS or FCLS. When some spectra are unknown, MCR estimates them jointly with the contributions. With labelled concentrations, PLS1 predicts a single response. The [spectral tutorial](spectral-tutorial.md) shows a worked example.

[Correction and smoothing](#correction-and-smoothing) · [Mixtures, extraction and calibration](#mixtures-extraction-and-calibration) · [State and posterior models](#state-and-posterior-models)

## Run a model in C
This example fits two observations against the same reference spectra using three constraints. Save it as `compare.c` for the [shared-library guide](dynamic-library.md).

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

Set `request.x`, `rows` and `cols` for every call. Use `request.axis` when the method needs coordinates, and `request.components` for PCA, extraction, unmixing, calibration and Bayesian factor models. Optional parameter pointers default to `NULL`, which selects the typed solver's defaults. Check the status and release every returned result with `ita_model_result_free`, including a retained diagnostic result. Nested pointers are borrowed from the result. [C arrays and errors](api.md)

Install a [diagnostic handler](api.md#error-diagnostics) to send model outcomes to your application's logger.

Call `ita_model_get(i)` for indices below `ita_model_count()` to discover names, result kinds and availability. In Python, `itauba.model_methods()` lists available names, and `itauba.run_model("fcls", x, references=references)` runs the same fit. [Python usage](python.md)

## Correction and smoothing
The tables use lower-case selector names from Python. In C, prefix their upper-case forms with `ITA_MODEL_`. Fields in the middle column are under `request.options` unless listed as top-level fields or members of the extended `parameters` union. The last column shows the member under `result->value`.

| Selector | Inputs and options | C result and guide |
| --- | --- | --- |
| `normalise` | `normalise` (vector by default), top-level `axis` for area | `matrix`. [Normalisation](signals.md#normalisation) |
| `resample`, `difference` | Resampling uses top-level `axis` and `resample.axis`, `resample.cols` for the new grid. Adjacent differences use only the matrix | `matrix`. [Resampling and differences](signals.md) |
| `savgol` | Uniform `axis`, `savgol.window` (5), `savgol.order` (2), `savgol.derivative` (0) | `matrix`. [Savitzky–Golay](signals.md) |
| `lowess`, `spline` | Increasing `axis`. Optional `lowess` controls, or `spline.weights` and `spline.lambda` (1) | `matrix` and row reports for LOWESS, `spline` for a retained spline. [Smoothing](smoothing.md) |
| `asls`, `arpls`, `airpls`, `polynomial`, `rubberband`, `opening` | `baseline.parameters` for smoothness, degree or window as applicable. `baseline.estimate=1` (Python `estimate=True`) returns the estimated baseline | `matrix` with signed corrections by default, plus row reports. [Baselines](signals.md#baselines) |
| `despike` | `despike.window` (5), `despike.max_width` (1), `despike.threshold` (6) | `matrix` and repair `mask`. [Spike repair](signals.md#spike-detection-and-repair) |
| `subtract_percentile`, `emsc`, `median_polish` | `percentile` (0), or `emsc.reference` and `emsc.order` (2), or `median_polish` controls | `matrix` for percentile subtraction or EMSC, `polish` for additive effects and residuals. [Backgrounds](signals.md#background-correction) |
| `local_background`, `local_background_coords` | Fields under `background`. Set `neighbours` and optional `weights`, or `coordinates`, `dimensions`, `mask` and `weighted` (1). Both use `k` (1) and `strength` (1) | `matrix`. [Local backgrounds](signals.md#background-correction) |

## Mixtures, extraction and calibration

To customise a Huber, smooth, Poisson or Student-t fit in C, pass its typed options through `ita_model_parameters`. The options are borrowed during the call. For example, reuse `x` and `references` from the first example to fit with a Huber threshold of 0.2 intensity units.

```c
ita_model_request request = ita_model_request_default(ITA_MODEL_HUBER_MCR);
request.x = x;
request.rows = 2;
request.cols = 2;
request.components = 2;

ita_huber_mcr_options huber = ita_huber_mcr_options_default();
huber.mcr.fixed = references;
huber.mcr.fixed_count = 2;
huber.delta = 0.2;
ita_model_parameters parameters = {.huber_mcr = &huber};

ita_model_result *result = NULL;
ita_status status = ita_model_run_with_parameters(&request, &parameters, &result);
if (status != ITA_OK) fprintf(stderr, "%s\n", ita_status_string(status));
ita_model_result_free(result);
```

`ita_model_run` uses the defaults for these four methods. [Worked comparisons](noisy-measurements.md)

| Selector | Inputs and options | C result and guide |
| --- | --- | --- |
| `pca` | Optional `pca` SVD controls | `pca` with means, scores, loadings and variance ratios. [PCA](analysis.md#principal-components) |
| `nfindr`, `atgp`, `ppi` | Optional `extract` settings | `extraction` with selected observed spectra and original row indices. [Observed components](analysis.md#observed-components) |
| `vca`, `fippi` | Optional `vca` or `fippi` settings. FIPPI uses `components` as its starting count | `extraction`. [VCA and FIPPI](extraction.md) |
| `ucls`, `nnls`, `fcls` | `fit.references`, optional `fit.control`. NNLS enforces non-negativity, FCLS also enforces unit sum | `unmix` with contributions, copied spectra and residuals. [Fixed-reference fitting](unmixing.md) |
| `mcr`, `ridge_mcr` | `mcr` or `ridge_mcr` settings for initial and fixed spectra, constraints and penalties | `unmix` with both factors, residuals and objective history. [MCR](unmixing.md#alternating-factorisation) |
| `huber_mcr` | `parameters.huber_mcr` for threshold, optional channel weights and a mask | `unmix` with a robust loss history. [Huber MCR](unmixing.md#huber-mcr-als) |
| `smooth_mcr` | `parameters.smooth_mcr` for roughness and ridge penalties | `unmix` with regularised spectra and a penalised history. [Smooth MCR](unmixing.md#smooth-mcr-als) |
| `poisson_nmf` | Non-negative counts. `parameters.poisson_nmf` for known background, fixed spectra and controls | `unmix` with count residuals and a half-deviance history. [Poisson factors](unmixing.md#poisson-non-negative-factorisation) |
| `pls1` | `pls1_response`, one label per row | `pls1` with means, coefficients and intercept. [PLS1](calibration.md) |

## State and posterior models
| Selector | Inputs and options | C result and guide |
| --- | --- | --- |
| `kalman` | Time-ordered observations, `kalman.model`, optional `kalman.observed` mask | `kalman` with predicted and filtered moments. [Kalman](kalman.md) |
| `student_t_filter` | Same inputs as `kalman`. `parameters.student_t_filter` controls the tail, particles and seed | `student_t_filter` with particle moment estimates and effective sample sizes. [Student-t filtering](kalman.md#student-t-particle-filtering) |
| `bayes` | Fields under `bayes` for `references`, `initial_s`, `fixed_count` and sampler `parameters` | `bayes` with factor, noise and optional baseline draws. [Bayesian factors](bayesian.md) |
| `bayes_smooth` | `bayes_smooth.prior_mean`, `bayes_smooth.parameters`. Spline priors need a physical `axis` | `bayes_smooth` with baseline draws. [Bayesian baselines](bayesian-smoothing.md) |
| `bayes_extended` | Fields under `bayes_extended` include `reference_mean`, `groups` (1), `group_ids`, `fixed_a`, `fixed_count`, sampler `parameters` | `bayes_extended` with contributions, uncertain spectra and noise draws. [Uncertain references](bayesian-extensions.md) |

Bayesian selectors require a build with `ITAUBA_WITH_BAYES=ON`. Use the [public function index](api-index.md) for follow-on operations such as spline evaluation, PCA projection, PLS1 prediction and Kalman sampling, or for supporting functions such as integration, distances and draw summaries.
