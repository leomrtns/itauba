/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#include "itauba.h"
#include "itauba/extraction.h"
#include "itauba/smoothing.h"
#include "itauba/kalman.h"
#include "itauba/bayes_extended.h"
#include "itauba/bayes_smoothing.h"
#include "itauba/uncertainty.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

void *__real_malloc (size_t size);
void *__real_calloc (size_t count, size_t size);
void __real_free (void *pointer);
static size_t calls, live, fail_at;
static int failed;

void *
__wrap_malloc (size_t size)
{
  if (++calls == fail_at) { failed = 1; return NULL; }
  void *pointer = __real_malloc (size);
  if (pointer) ++live;
  return pointer;
}
void *
__wrap_calloc (size_t count, size_t size)
{
  if (++calls == fail_at) { failed = 1; return NULL; }
  void *pointer = __real_calloc (count, size);
  if (pointer) ++live;
  return pointer;
}
void
__wrap_free (void *pointer)
{
  if (pointer) { assert (live); --live; }
  __real_free (pointer);
}

static ita_status
square_sum (const double *x, size_t rows, size_t cols, void *context, double *out, size_t output_size)
{
  (void)context;
  if (output_size != 1) return ITA_INVALID;
  out[0] = 0;
  for (size_t i = 0; i < rows * cols; ++i) out[0] += x[i] * x[i];
  return ITA_OK;
}

static ita_status
operation (size_t which)
{
  const double axis[] = {0, .3, 1, 1.7, 3};
  const double x[] = {1, 2, 3, 5, 2, 3, 1, 2, 4, 6, 2, 5, 1, 3, 4, 4, 3, 6, 1, 5};
  const double ensemble[] = {3, 0, 0, 0, 4, 0, .5, .7, .1, .2, .3, .2, 4, 0, 0, 0, 3, 0, .6, .8, .2, .3, .4, .3};
  const double thresholds[] = {0, 0, 0, 0, 0};
  ita_matrix *matrix = NULL;
  ita_spline *spline = NULL;
  ita_extract_result *extracted = NULL;
  ita_kalman_result *filtered = NULL;
  ita_kalman_smooth_result *smoothed = NULL;
  ita_bayes_extended_result *posterior = NULL;
  ita_bayes_smooth_result *baseline = NULL;
  ita_draw_summary *summary = NULL;
  ita_selection_ensemble *selected = NULL;
  ita_status status = ITA_OK;
  ita_lowess_options lowess = ita_lowess_default ();
  lowess.neighbours = 5;
  lowess.control.max_iter = 2;
  ita_vca_options vca = ita_vca_options_default ();
  ita_fippi_options fippi = ita_fippi_options_default ();
  ita_extract_options extraction = ita_extract_options_default ();
  extraction.starts = 1;
  extraction.projections = 5;
  const double transition[] = {.9}, observation[] = {1}, process[] = {.2}, measurement[] = {.5};
  const double mean[] = {0}, covariance[] = {1}, y[] = {1, 2, 1};
  ita_kalman_model model = {1, transition, observation, process, measurement, mean, covariance, 0, 0, 0, 0};
  ita_rng rng;
  ita_rng_seed (&rng, 321);
  ita_bayes_extended_options bayes = ita_bayes_extended_options_default ();
  bayes.sampler.warmup = 1;
  bayes.sampler.samples = 2;
  bayes.sampler.thin = 1;
  bayes.sampler.chains = 1;
  bayes.sampler.fixed_variance = .5;
  bayes.reference_variance = 1;
  bayes.group_variance = .3;
  bayes.sampler.baseline_lambda = 1;
  bayes.sampler.baseline_ridge = .5;
  const double references[] = {1, 2, 1, 3, 1};
  const size_t groups[] = {0, 0, 1, 1};
  ita_bayes_smooth_options smooth = ita_bayes_smooth_default ();
  smooth.lambda = 1;
  smooth.ridge = .5;
  smooth.warmup = 1;
  smooth.samples = 2;
  smooth.thin = 1;
  smooth.chains = 1;
  switch (which) {
  case 0:
    status = ita_lowess (x, 4, 5, axis, &lowess, &matrix, NULL);
    break;
  case 1:
    status = ita_spline_fit (x, 4, 5, axis, NULL, 1, &spline);
    break;
  case 2:
    status = ita_spline_smooth (x, 4, 5, axis, NULL, 1, &matrix);
    break;
  case 3:
    status = ita_spline_fit (x, 4, 5, axis, NULL, 0, &spline);
    if (status == ITA_OK) status = ita_spline_evaluate (spline, axis, 5, 2, &matrix);
    break;
  case 4:
    status = ita_spline_penalty (axis, 5, &matrix);
    break;
  case 5:
    status = ita_vca (x, 4, 5, 2, &vca, &extracted, NULL);
    break;
  case 6:
    vca.branch = ITA_VCA_LOW_SNR;
    status = ita_vca (x, 4, 5, 2, &vca, &extracted, NULL);
    break;
  case 7:
    vca.branch = ITA_VCA_HIGH_SNR;
    status = ita_vca (x, 4, 5, 2, &vca, &extracted, NULL);
    break;
  case 8:
    status = ita_fippi (x, 4, 5, 2, &fippi, &extracted);
    break;
  case 9:
    status = ita_kalman_filter (y, 3, 1, NULL, &model, &filtered);
    break;
  case 10:
    status = ita_kalman_filter (y, 3, 1, NULL, &model, &filtered);
    if (status == ITA_OK) status = ita_kalman_smooth (filtered, &smoothed);
    break;
  case 11:
    status = ita_kalman_filter (y, 3, 1, NULL, &model, &filtered);
    if (status == ITA_OK) status = ita_kalman_sample (filtered, 2, &rng, &matrix);
    break;
  case 12:
    status = ita_bayes_extended_fit (x, 4, 5, 1, groups, 2, references, 0, NULL, &bayes, &posterior);
    break;
  case 13:
    bayes.student_df = 4;
    status = ita_bayes_extended_fit (x, 4, 5, 1, groups, 2, references, 0, NULL, &bayes, &posterior);
    break;
  case 14:
  case 15:
    bayes.student_df = 4;
    status = ita_bayes_extended_fit (x, 4, 5, 1, groups, 2, references, 0, NULL, &bayes, &posterior);
    if (status == ITA_OK) status = ita_bayes_extended_predict (posterior, which == 15, 102, &matrix);
    break;
  case 16:
    status = ita_bayes_smooth (x, 4, 5, axis, NULL, &smooth, &baseline);
    break;
  case 17:
    smooth.penalty = ITA_PRIOR_CUBIC_SPLINE;
    status = ita_bayes_smooth (x, 4, 5, axis, NULL, &smooth, &baseline);
    break;
  case 18:
    smooth.asymmetry = .1;
    status = ita_bayes_smooth (x, 4, 5, axis, NULL, &smooth, &baseline);
    break;
  case 19:
    status = ita_draw_summarise (x, 4, 5, .1, .9, thresholds, &summary);
    break;
  case 20:
    status = ita_draw_summarise (x, 4, 5, .1, .9, NULL, &summary);
    break;
  case 21:
    status = ita_draw_propagate (x, 4, 1, 5, 1, square_sum, NULL, &matrix);
    break;
  case 22:
  case 23:
  case 24:
    status = ita_extract_ensemble (ensemble, 2, 4, 3, 2, (ita_extract_method)(which - 22), &extraction, &selected);
    break;
  default:
    assert (0);
  }
  if (status == ITA_ALLOC) {
    assert (!matrix && !extracted && !smoothed && !baseline && !summary && !selected);
    if (which != 3) assert (!spline);
    if (which != 10 && which != 11) assert (!filtered);
    if (which != 14 && which != 15) assert (!posterior);
  }
  ita_matrix_free (matrix);
  ita_spline_free (spline);
  ita_extract_free (extracted);
  ita_kalman_result_free (filtered);
  ita_kalman_smooth_result_free (smoothed);
  ita_bayes_extended_result_free (posterior);
  ita_bayes_smooth_free (baseline);
  ita_draw_summary_free (summary);
  ita_selection_ensemble_free (selected);
  return status;
}

int
main (void)
{
  size_t checked = 0;
  for (size_t which = 0; which < 25; ++which) {
    for (size_t position = 1; position < 10000; ++position) {
      assert (!live);
      calls = 0;
      failed = 0;
      fail_at = position;
      ita_status status = operation (which);
      if (live || (failed && status != ITA_ALLOC))
        fprintf (stderr, "extension path %zu, failure %zu: live=%zu status=%s\n", which, position, live,
                 ita_status_string (status));
      assert (!live);
      assert (!failed || status == ITA_ALLOC);
      if (!failed) { assert (status == ITA_OK || status == ITA_CONVERGENCE); break; }
      ++checked;
      assert (position < 9999);
    }
  }
  fail_at = 0;
  printf ("Extension allocation checks passed: %zu injected failures across 25 API paths\n", checked);
  return 0;
}
