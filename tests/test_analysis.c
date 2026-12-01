/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/analysis.h"
#include <assert.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <string.h>

static void
close_to (double observed, double expected, double tolerance)
{
  assert (isfinite (observed));
  assert (fabs (observed - expected) <= tolerance);
}

static void
pca_checks (void)
{
  /* The centred scatter matrix is diag(8,2): principal axes and singular values follow independently from X'X, without a second SVD. */
  const double x[] = {12, 20, 8, 20, 10, 21, 10, 19};
  ita_pca_result *fit = NULL;
  ita_report report;
  assert (ita_pca (x, 4, 2, 2, NULL, &fit, &report) == ITA_OK);
  close_to (fit->mean[0], 10, 1e-14);
  close_to (fit->mean[1], 20, 1e-14);
  close_to (fit->singular_values[0], sqrt (8), 1e-12);
  close_to (fit->singular_values[1], sqrt (2), 1e-12);
  close_to (fit->variance_ratio[0], .8, 1e-12);
  close_to (fit->variance_ratio[1], .2, 1e-12);
  ita_matrix *reconstructed = NULL, *scores = NULL;
  assert (ita_pca_reconstruct (fit, NULL, 4, &reconstructed) == ITA_OK);
  assert (ita_pca_transform (fit, x, 4, &scores) == ITA_OK);
  for (size_t i = 0; i < 8; i++) {
    close_to (reconstructed->data[i], x[i], 1e-12);
    close_to (scores->data[i], fit->scores[i], 1e-12);
  }
  reconstructed->data[0] = -100;
  assert (x[0] == 12);
  ita_matrix_free (reconstructed);
  ita_matrix_free (scores);
  ita_pca_free (fit);
  assert (ita_pca (x, 4, 2, 1, NULL, &fit, NULL) == ITA_OK);
  assert (ita_pca_reconstruct (fit, NULL, 4, &reconstructed) == ITA_OK);
  double residual = 0;
  for (size_t i = 0; i < 8; i++) residual += pow (reconstructed->data[i] - x[i], 2);
  close_to (residual, 2, 1e-12);
  ita_matrix_free (reconstructed);
  ita_pca_free (fit);
  double constant[] = {5, 6, 5, 6, 5, 6};
  assert (ita_pca (constant, 3, 2, 2, NULL, &fit, NULL) == ITA_OK);
  close_to (fit->variance_ratio[0], 0, 0);
  close_to (fit->variance_ratio[1], 0, 0);
  assert (ita_pca_reconstruct (fit, NULL, 3, &reconstructed) == ITA_OK);
  for (size_t i = 0; i < 6; i++) close_to (reconstructed->data[i], constant[i], 1e-12);
  ita_matrix_free (reconstructed);
  ita_pca_free (fit);
  fit = NULL;
  assert (ita_pca (x, 0, 2, 1, NULL, &fit, NULL) == ITA_INVALID && !fit);
  assert (ita_pca (x, 4, 2, 3, NULL, &fit, NULL) == ITA_INVALID && !fit);
  const double wide[] = {1, 2, 3, 4, 4, 3, 2, 1};
  assert (ita_pca (wide, 2, 4, 2, NULL, &fit, NULL) == ITA_OK);
  assert (ita_pca_reconstruct (fit, NULL, 2, &reconstructed) == ITA_OK);
  for (size_t i = 0; i < 8; i++) close_to (reconstructed->data[i], wide[i], 1e-11);
  ita_matrix_free (reconstructed);
  ita_pca_free (fit);
  const double hard[] = {1, 2, 4, 3, 1, 6, 7, 5, 2, 4, 2, 8};
  ita_control bound = {1, 0, 1e-15};
  fit = NULL;
  assert (ita_pca (hard, 4, 3, 2, &bound, &fit, &report) == ITA_CONVERGENCE && !fit);
  assert (report.reason == ITA_STOP_LIMIT && report.iterations == 1);
  const double overflowing_centre[] = {DBL_MAX, -DBL_MAX, -DBL_MAX};
  fit = NULL;
  assert (ita_pca (overflowing_centre, 3, 1, 1, NULL, &fit, &report) == ITA_NUMERIC && !fit);
  assert (report.reason == ITA_STOP_NUMERIC && report.iterations == 0);
}

static void
extraction_checks (void)
{
  /* Every non-vertex is strictly inside the triangle. The maximal simplex has observed vertices 0,1,2 and area 3, irrespective of PCA
     rotation. */
  const double triangle[] = {0, 0, 3, 0, 0, 2, .5, .5, 1, .5, .2, .3};
  ita_extract_result *result = NULL, *second = NULL;
  ita_extract_options options = ita_extract_options_default ();
  options.seed = 21;
  assert (ita_extract (triangle, 6, 2, 3, ITA_NFINDR, &options, &result) == ITA_OK);
  assert (result->signals->rows == 3 && result->signals->cols == 2);
  for (size_t i = 0; i < 3; i++) {
    assert (result->indices[i] < 3);
    for (size_t j = 0; j < i; j++) assert (result->indices[i] != result->indices[j]);
    for (size_t j = 0; j < 2; j++) close_to (result->signals->data[i * 2 + j], triangle[result->indices[i] * 2 + j], 0);
  }
  close_to (result->report.objective, log (3), 1e-11);
  assert (ita_extract (triangle, 6, 2, 3, ITA_NFINDR, &options, &second) == ITA_OK);
  assert (!memcmp (result->indices, second->indices, 3 * sizeof (size_t)));
  ita_extract_free (second);
  ita_extract_free (result);
  const double line[] = {1, 2, 2, 4, 3, 6, 4, 8};
  result = NULL;
  assert (ita_extract (line, 4, 2, 3, ITA_NFINDR, &options, &result) == ITA_RANK && !result);
  const double mixtures[] = {1, 0, 0, 2, .25, 1.5, .5, 1, .75, .5};
  for (ita_extract_method method = ITA_NFINDR; method <= ITA_PPI; method++) {
    assert (ita_extract (mixtures, 5, 2, 2, method, &options, &result) == ITA_OK);
    assert (result->indices[0] < 2 && result->indices[1] < 2 && result->indices[0] != result->indices[1]);
    if (method == ITA_PPI) {
      size_t count = 0;
      for (size_t i = 0; i < 5; i++) count += result->counts[i];
      assert (count == 2 * options.projections);
    }
    ita_extract_free (result);
  }
  const double zero[] = {0, 0, 0, 0, 0, 0};
  result = NULL;
  assert (ita_extract (zero, 3, 2, 2, ITA_ATGP, &options, &result) == ITA_RANK && !result);
  options.starts = 1;
  options.control = (ita_control){1, 0, 0};
  ita_status status = ita_extract (triangle, 6, 2, 3, ITA_NFINDR, &options, &result);
  assert (status == ITA_OK || status == ITA_CONVERGENCE);
  assert (result && result->report.iterations == 1);
  if (status == ITA_CONVERGENCE) assert (result->report.reason == ITA_STOP_LIMIT);
  ita_extract_free (result);
  /* An exhausted inner SVD has selected no rows: distinguish it from an exhausted exchange search, whose completed best simplex is usable. */
  const double hard[] = {1, 2, 4, 3, 1, 6, 7, 5, 2, 4, 2, 8};
  options = ita_extract_options_default ();
  options.svd_control = (ita_control){1, 0, 1e-15};
  result = NULL;
  assert (ita_extract (hard, 4, 3, 2, ITA_NFINDR, &options, &result) == ITA_CONVERGENCE && !result);
  assert (ita_extract (hard, 4, 3, 2, ITA_PPI, &options, &result) == ITA_CONVERGENCE && !result);
  /* ATGP has no inner SVD and ignores its controls. */
  assert (ita_extract (hard, 4, 3, 2, ITA_ATGP, &options, &result) == ITA_OK && result);
  ita_extract_free (result);
}

static void
summaries (void)
{
  const double axis[] = {0, 1, 3, 6}, linear[] = {1, 3, 7, 13};
  ita_matrix *out = NULL;
  assert (ita_band_integral (axis, linear, 1, 4, .5, 4, 0, &out) == ITA_OK);
  close_to (out->data[0], 19.25, 1e-12);
  ita_matrix_free (out);
  assert (ita_band_integral (axis, linear, 1, 4, .5, 4, 1, &out) == ITA_OK);
  close_to (out->data[0], 0, 1e-12);
  ita_matrix_free (out);
  const double a[] = {1, 0}, b[] = {0, 1};
  double value;
  assert (ita_distance (a, b, 2, ITA_DISTANCE_SAM, &value) == ITA_OK);
  close_to (value, acos (-1) / 2, 1e-14);
  assert (ita_distance (a, b, 2, ITA_DISTANCE_SID, &value) == ITA_OK && isinf (value));
  const double c[] = {1, 2, 3}, d[] = {3, 2, 1};
  assert (ita_distance (c, d, 3, ITA_DISTANCE_CORRELATION, &value) == ITA_OK);
  close_to (value, 2, 1e-14);
  const double constant[] = {2, 2, 2};
  assert (ita_distance (constant, c, 3, ITA_DISTANCE_CORRELATION, &value) == ITA_INVALID);
  const double composition[] = {1, 0, .5, .5, 0, 0};
  assert (ita_entropy (composition, 3, 2, &out) == ITA_OK);
  close_to (out->data[0], 0, 0);
  close_to (out->data[1], log (2), 1e-14);
  assert (isnan (out->data[2]));
  ita_matrix_free (out);
  /* ACF for [0,1,2,3]: centred [-1.5,-.5,.5,1.5], denominator 5. Lag-one product sum = .75-.25+.75=1.25. */
  const double time[] = {0, 1, 2, 3};
  assert (ita_autocorrelation (time, 4, 1, 3, &out) == ITA_OK);
  close_to (out->data[0], 1, 1e-14);
  close_to (out->data[1], .25, 1e-14);
  close_to (out->data[2], -.3, 1e-14);
  close_to (out->data[3], -.45, 1e-14);
  ita_matrix_free (out);
  assert (ita_block_average (time, 4, 1, 2, 0, &out) == ITA_OK);
  close_to (out->data[0], .5, 0);
  close_to (out->data[1], 2.5, 0);
  ita_matrix_free (out);
  assert (ita_block_average (time, 4, 1, 3, 0, &out) == ITA_INVALID && !out);
  assert (ita_block_average (time, 4, 1, 3, 1, &out) == ITA_OK);
  close_to (out->data[0], 1, 0);
  ita_matrix_free (out);
  assert (ita_lag_distances (time, 4, 1, 3, ITA_DISTANCE_EUCLIDEAN, &out) == ITA_OK);
  for (size_t i = 0; i < 3; i++) close_to (out->data[i], i + 1, 1e-14);
  ita_matrix_free (out);
}

int
main (void)
{
  pca_checks ();
  extraction_checks ();
  summaries ();
  puts ("analysis: independent PCA, simplex, rank, units and temporal checks passed");
  return 0;
}
