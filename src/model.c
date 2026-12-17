/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file model.c
   \brief Catalogue, default requests and typed dispatch for public model entry points. */
#include "itauba/model.h"
#include "foundation_internal.h"

#ifndef ITAUBA_WITH_BAYES
#define ITAUBA_WITH_BAYES 1
#endif

#define ENTRY(method, name, kind) [ITA_MODEL_##method] = {ITA_MODEL_##method, #name, ITA_MODEL_RESULT_##kind, 1}
#define BAYES_ENTRY(method, name)                                                                                      \
  [ITA_MODEL_##method] = {ITA_MODEL_##method, #name, ITA_MODEL_RESULT_##method, ITAUBA_WITH_BAYES}
static const ita_model_info model_catalogue[] = {
    ENTRY (NORMALISE, normalise, MATRIX),
    ENTRY (RESAMPLE, resample, MATRIX),
    ENTRY (DIFFERENCE, difference, MATRIX),
    ENTRY (SAVGOL, savgol, MATRIX),
    ENTRY (ASLS, asls, MATRIX),
    ENTRY (ARPLS, arpls, MATRIX),
    ENTRY (AIRPLS, airpls, MATRIX),
    ENTRY (POLYNOMIAL, polynomial, MATRIX),
    ENTRY (RUBBERBAND, rubberband, MATRIX),
    ENTRY (OPENING, opening, MATRIX),
    ENTRY (DESPIKE, despike, MATRIX),
    ENTRY (SUBTRACT_PERCENTILE, subtract_percentile, MATRIX),
    ENTRY (EMSC, emsc, MATRIX),
    ENTRY (MEDIAN_POLISH, median_polish, POLISH),
    ENTRY (LOCAL_BACKGROUND, local_background, MATRIX),
    ENTRY (LOCAL_BACKGROUND_COORDS, local_background_coords, MATRIX),
    ENTRY (LOWESS, lowess, MATRIX),
    ENTRY (SPLINE, spline, SPLINE),
    ENTRY (PCA, pca, PCA),
    ENTRY (NFINDR, nfindr, EXTRACTION),
    ENTRY (ATGP, atgp, EXTRACTION),
    ENTRY (PPI, ppi, EXTRACTION),
    ENTRY (VCA, vca, EXTRACTION),
    ENTRY (FIPPI, fippi, EXTRACTION),
    ENTRY (UCLS, ucls, UNMIX),
    ENTRY (NNLS, nnls, UNMIX),
    ENTRY (FCLS, fcls, UNMIX),
    ENTRY (MCR, mcr, UNMIX),
    ENTRY (RIDGE_MCR, ridge_mcr, UNMIX),
    ENTRY (PLS1, pls1, PLS1),
    ENTRY (KALMAN, kalman, KALMAN),
    BAYES_ENTRY (BAYES, bayes),
    BAYES_ENTRY (BAYES_SMOOTH, bayes_smooth),
    BAYES_ENTRY (BAYES_EXTENDED, bayes_extended),
    ENTRY (HUBER_MCR, huber_mcr, UNMIX),
    ENTRY (SMOOTH_MCR, smooth_mcr, UNMIX),
    ENTRY (POISSON_NMF, poisson_nmf, UNMIX),
    ENTRY (STUDENT_T_FILTER, student_t_filter, STUDENT_T_FILTER),
};
#undef ENTRY
#undef BAYES_ENTRY

/* Include disabled methods so clients can show capabilities before accepting a request. */
size_t
ita_model_count (void)
{
  return sizeof (model_catalogue) / sizeof (model_catalogue[0]);
}

/* The catalogue is immutable and has process lifetime. */
const ita_model_info *
ita_model_get (size_t index)
{
  return index < ita_model_count () ? &model_catalogue[index] : NULL;
}

/* The typed solvers supply defaults for each nullable options pointer. */
ita_model_request
ita_model_request_default (ita_model_method method)
{
  ita_model_request request = {0};
  request.method = method;
  request.options.normalise = ITA_NORM_VECTOR;
  request.options.savgol.window = 5;
  request.options.savgol.order = 2;
  request.options.despike.window = 5;
  request.options.despike.max_width = 1;
  request.options.despike.threshold = 6;
  request.options.emsc.order = 2;
  request.options.background.k = 1;
  request.options.background.weighted = 1;
  request.options.background.strength = 1;
  request.options.spline.lambda = 1;
  request.options.bayes_extended.groups = 1;
  return request;
}

/* A model result owns its typed object, including retained iterates on a solver limit. */
void
ita_model_result_free (ita_model_result *result)
{
  if (!result) return;
  switch (result->kind) {
  case ITA_MODEL_RESULT_MATRIX:
    ita_matrix_free (result->value.matrix);
    break;
  case ITA_MODEL_RESULT_POLISH:
    ita_polish_free (result->value.polish);
    break;
  case ITA_MODEL_RESULT_SPLINE:
    ita_spline_free (result->value.spline);
    break;
  case ITA_MODEL_RESULT_PCA:
    ita_pca_free (result->value.pca);
    break;
  case ITA_MODEL_RESULT_EXTRACTION:
    ita_extract_free (result->value.extraction);
    break;
  case ITA_MODEL_RESULT_UNMIX:
    ita_unmix_result_free (result->value.unmix);
    break;
  case ITA_MODEL_RESULT_PLS1:
    ita_pls1_free (result->value.pls1);
    break;
  case ITA_MODEL_RESULT_KALMAN:
    ita_kalman_result_free (result->value.kalman);
    break;
  case ITA_MODEL_RESULT_STUDENT_T_FILTER:
    ita_student_t_filter_result_free (result->value.student_t_filter);
    break;
#if ITAUBA_WITH_BAYES
  case ITA_MODEL_RESULT_BAYES:
    ita_bayes_result_free (result->value.bayes);
    break;
  case ITA_MODEL_RESULT_BAYES_SMOOTH:
    ita_bayes_smooth_free (result->value.bayes_smooth);
    break;
  case ITA_MODEL_RESULT_BAYES_EXTENDED:
    ita_bayes_extended_result_free (result->value.bayes_extended);
    break;
#endif
  default:
    break;
  }
  free (result->row_reports);
  free (result->mask);
  free (result);
}

/* Allocate optional diagnostics once, with one entry per input row. */
static ita_status
row_reports (size_t rows, ita_model_result *result)
{
  if (!ita_product (rows, 1, sizeof (*result->row_reports))) return ITA_OVERFLOW;
  result->row_reports = calloc (rows, sizeof (*result->row_reports));
  if (!result->row_reports) return ITA_ALLOC;
  result->row_report_count = rows;
  return ITA_OK;
}

/* Each selector uses its own defaults while sharing the baseline engine. */
static ita_status
run_baseline (const ita_model_request *q, ita_baseline_method method, ita_model_result *result)
{
  ita_status status = row_reports (q->rows, result);
  if (status != ITA_OK) return status;
  ita_baseline_options options =
      q->options.baseline.parameters ? *q->options.baseline.parameters : ita_baseline_options_for (method);
  options.method = method;
  if (q->options.baseline.estimate)
    return ita_baseline (q->x, q->rows, q->cols, q->axis, &options, &result->value.matrix, result->row_reports);
  return ita_baseline_correct (q->x, q->rows, q->cols, q->axis, &options, &result->value.matrix, result->row_reports);
}

/* Forward the input view without copying or changing any numerical policy. */
static ita_status
run_method (const ita_model_request *q, const ita_model_parameters *parameters, ita_model_result *r)
{
  const double *x = q->x, *axis = q->axis;
  size_t n = q->rows, p = q->cols, k = q->components;
  switch (q->method) {
  case ITA_MODEL_NORMALISE:
    return ita_normalise (x, n, p, q->options.normalise, axis, &r->value.matrix);
  case ITA_MODEL_RESAMPLE:
    return ita_resample (x, n, p, axis, q->options.resample.axis, q->options.resample.cols, &r->value.matrix);
  case ITA_MODEL_DIFFERENCE:
    return ita_difference (x, n, p, &r->value.matrix);
  case ITA_MODEL_SAVGOL:
    return ita_savgol (x, n, p, axis, q->options.savgol.window, q->options.savgol.order, q->options.savgol.derivative,
                       &r->value.matrix);
  case ITA_MODEL_ASLS:
    return run_baseline (q, ITA_BASELINE_ASLS, r);
  case ITA_MODEL_ARPLS:
    return run_baseline (q, ITA_BASELINE_ARPLS, r);
  case ITA_MODEL_AIRPLS:
    return run_baseline (q, ITA_BASELINE_AIRPLS, r);
  case ITA_MODEL_POLYNOMIAL:
    return run_baseline (q, ITA_BASELINE_POLYNOMIAL, r);
  case ITA_MODEL_RUBBERBAND:
    return run_baseline (q, ITA_BASELINE_RUBBERBAND, r);
  case ITA_MODEL_OPENING:
    return run_baseline (q, ITA_BASELINE_OPENING, r);
  case ITA_MODEL_DESPIKE:
    return ita_despike (x, n, p, axis, q->options.despike.window, q->options.despike.max_width,
                        q->options.despike.threshold, &r->value.matrix, &r->mask);
  case ITA_MODEL_SUBTRACT_PERCENTILE:
    return ita_subtract_percentile (x, n, p, q->options.percentile, &r->value.matrix);
  case ITA_MODEL_EMSC:
    return ita_emsc (x, n, p, axis, q->options.emsc.reference, q->options.emsc.order, &r->value.matrix);
  case ITA_MODEL_MEDIAN_POLISH:
    return ita_median_polish (x, n, p, q->options.median_polish, &r->value.polish);
  case ITA_MODEL_LOCAL_BACKGROUND:
    return ita_local_background (x, n, p, q->options.background.neighbours, q->options.background.weights,
                                 q->options.background.k, q->options.background.strength, &r->value.matrix);
  case ITA_MODEL_LOCAL_BACKGROUND_COORDS:
    return ita_local_background_coords (
        x, n, p, q->options.background.coordinates, q->options.background.dimensions, q->options.background.mask,
        q->options.background.k, q->options.background.weighted, q->options.background.strength, &r->value.matrix);
  case ITA_MODEL_LOWESS: {
    ita_status status = row_reports (n, r);
    if (status != ITA_OK) return status;
    return ita_lowess (x, n, p, axis, q->options.lowess, &r->value.matrix, r->row_reports);
  }
  case ITA_MODEL_SPLINE:
    return ita_spline_fit (x, n, p, axis, q->options.spline.weights, q->options.spline.lambda, &r->value.spline);
  case ITA_MODEL_PCA:
    return ita_pca (x, n, p, k, q->options.pca, &r->value.pca, &r->report);
  case ITA_MODEL_NFINDR:
  case ITA_MODEL_ATGP:
  case ITA_MODEL_PPI: {
    ita_extract_method method = q->method == ITA_MODEL_NFINDR ? ITA_NFINDR
                                : q->method == ITA_MODEL_ATGP ? ITA_ATGP
                                                              : ITA_PPI;
    return ita_extract (x, n, p, k, method, q->options.extract, &r->value.extraction);
  }
  case ITA_MODEL_VCA:
    return ita_vca (x, n, p, k, q->options.vca, &r->value.extraction, &r->vca_diagnostics);
  case ITA_MODEL_FIPPI:
    return ita_fippi (x, n, p, k, q->options.fippi, &r->value.extraction);
  case ITA_MODEL_UCLS:
  case ITA_MODEL_NNLS:
  case ITA_MODEL_FCLS: {
    ita_fit_method method = q->method == ITA_MODEL_UCLS ? ITA_UCLS : q->method == ITA_MODEL_NNLS ? ITA_NNLS : ITA_FCLS;
    return ita_fit (x, n, p, q->options.fit.references, k, method, q->options.fit.control, &r->value.unmix);
  }
  case ITA_MODEL_MCR:
    return ita_mcr (x, n, p, k, q->options.mcr, &r->value.unmix);
  case ITA_MODEL_RIDGE_MCR:
    return ita_ridge_mcr (x, n, p, k, q->options.ridge_mcr, &r->value.unmix);
  case ITA_MODEL_HUBER_MCR:
    return ita_huber_mcr (x, n, p, k, parameters ? parameters->huber_mcr : NULL, &r->value.unmix);
  case ITA_MODEL_SMOOTH_MCR:
    return ita_smooth_mcr (x, n, p, k, parameters ? parameters->smooth_mcr : NULL, &r->value.unmix);
  case ITA_MODEL_POISSON_NMF:
    return ita_poisson_nmf (x, n, p, k, parameters ? parameters->poisson_nmf : NULL, &r->value.unmix);
  case ITA_MODEL_PLS1:
    return ita_pls1 (x, q->options.pls1_response, n, p, k, &r->value.pls1);
  case ITA_MODEL_KALMAN:
    return ita_kalman_filter (x, n, p, q->options.kalman.observed, q->options.kalman.model, &r->value.kalman);
  case ITA_MODEL_STUDENT_T_FILTER:
    return ita_student_t_filter (x, n, p, q->options.kalman.observed, q->options.kalman.model,
                                 parameters ? parameters->student_t_filter : NULL, &r->value.student_t_filter);
#if ITAUBA_WITH_BAYES
  case ITA_MODEL_BAYES:
    return ita_bayes_fit (x, n, p, k, q->options.bayes.references, q->options.bayes.fixed_count,
                          q->options.bayes.initial_s, q->options.bayes.parameters, &r->value.bayes);
  case ITA_MODEL_BAYES_SMOOTH:
    return ita_bayes_smooth (x, n, p, axis, q->options.bayes_smooth.prior_mean, q->options.bayes_smooth.parameters,
                             &r->value.bayes_smooth);
  case ITA_MODEL_BAYES_EXTENDED:
    return ita_bayes_extended_fit (x, n, p, k, q->options.bayes_extended.group_ids, q->options.bayes_extended.groups,
                                   q->options.bayes_extended.reference_mean, q->options.bayes_extended.fixed_count,
                                   q->options.bayes_extended.fixed_a, q->options.bayes_extended.parameters,
                                   &r->value.bayes_extended);
#endif
  default:
    return ITA_INVALID;
  }
}

/* Check that the solver returned a usable result and copy any aggregate report. */
static int
keep_result (ita_status status, ita_model_result *result)
{
  if (status != ITA_OK && status != ITA_CONVERGENCE && status != ITA_INCREASE) return 0;
  switch (result->kind) {
  case ITA_MODEL_RESULT_MATRIX:
    return result->value.matrix != NULL;
  case ITA_MODEL_RESULT_POLISH:
    if (!result->value.polish) return 0;
    result->report = result->value.polish->report;
    break;
  case ITA_MODEL_RESULT_EXTRACTION:
    if (!result->value.extraction) return 0;
    result->report = result->value.extraction->report;
    break;
  case ITA_MODEL_RESULT_UNMIX:
    if (!result->value.unmix) return 0;
    result->report = result->value.unmix->report;
    break;
  case ITA_MODEL_RESULT_PLS1:
    if (!result->value.pls1) return 0;
    result->report = result->value.pls1->report;
    break;
  default:
    /* The remaining solvers return a result only on success. */
    return status == ITA_OK;
  }
  return 1;
}

static ita_status
run_request (const ita_model_request *request, const ita_model_parameters *parameters, ita_model_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!request || !request->x || !request->rows || !request->cols) return ITA_INVALID;
  const ita_model_info *info = ita_model_get ((size_t)request->method);
  if (!info || !info->available) return ITA_INVALID;
  if (parameters && request->method < ITA_MODEL_HUBER_MCR) return ITA_INVALID;
  if (!ita_product (request->rows, request->cols, sizeof (double))) return ITA_OVERFLOW;
  ita_model_result *result = calloc (1, sizeof (*result));
  if (!result) return ITA_ALLOC;
  result->method = info->method;
  result->kind = info->kind;
  ita_status status = run_method (request, parameters, result);
  if (!keep_result (status, result)) {
    ita_model_result_free (result);
    return status;
  }
  *out = result;
  return status;
}

ita_status
ita_model_run (const ita_model_request *request, ita_model_result **out)
{
  ita_status status = run_request (request, NULL, out);
  crpx_status_report_completion (ita_to_crpx (status), __FILE__, __LINE__, __func__);
  return status;
}

ita_status
ita_model_run_with_parameters (const ita_model_request *request, const ita_model_parameters *parameters,
                               ita_model_result **out)
{
  ita_status status = run_request (request, parameters, out);
  crpx_status_report_completion (ita_to_crpx (status), __FILE__, __LINE__, __func__);
  return status;
}
