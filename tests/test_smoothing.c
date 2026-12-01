/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#include "itauba/smoothing.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

static void
close_to (double actual, double expected, double tolerance)
{
  assert (isfinite (actual));
  assert (fabs (actual - expected) <= tolerance);
}

int
main (void)
{
  ita_spline *spline = NULL;
  ita_matrix *z = NULL, *penalty = NULL;
  double axis[] = {0, 1, 2}, peak[] = {0, 1, 0};
  assert (ita_spline_fit (peak, 1, 3, axis, NULL, 0, &spline) == ITA_OK);
  for (size_t j = 0; j < 3; ++j) close_to (spline->fitted[j], peak[j], 0);
  close_to (spline->second_derivatives[0], 0, 0);
  close_to (spline->second_derivatives[1], -3, 1e-14);
  close_to (spline->second_derivatives[2], 0, 0);
  close_to (spline->objective[0], 0, 0);
  double new_axis[] = {.5, 1, 1.5};
  assert (ita_spline_evaluate (spline, new_axis, 3, 0, &z) == ITA_OK);
  close_to (z->data[0], .6875, 1e-14);
  close_to (z->data[1], 1, 1e-14);
  close_to (z->data[2], .6875, 1e-14);
  ita_matrix_free (z);
  assert (ita_spline_evaluate (spline, new_axis, 3, 1, &z) == ITA_OK);
  close_to (z->data[0], 1.125, 1e-14);
  close_to (z->data[1], 0, 1e-14);
  close_to (z->data[2], -1.125, 1e-14);
  ita_matrix_free (z);
  assert (ita_spline_evaluate (spline, new_axis, 3, 2, &z) == ITA_OK);
  close_to (z->data[0], -1.5, 1e-14);
  close_to (z->data[1], -3, 1e-14);
  ita_matrix_free (z);
  assert (ita_spline_evaluate (spline, new_axis, 3, 3, &z) == ITA_OK);
  close_to (z->data[0], -3, 1e-14);
  close_to (z->data[1], 3, 1e-14);
  ita_matrix_free (z);
  double invalid_axis[] = {-1, 1};
  assert (ita_spline_evaluate (spline, invalid_axis, 2, 0, &z) == ITA_INVALID && !z);
  ita_spline_free (spline);
  assert (ita_spline_fit (peak, 1, 3, axis, NULL, 1, &spline) == ITA_OK);
  close_to (spline->fitted[0], .3, 1e-14);
  close_to (spline->fitted[1], .4, 1e-14);
  close_to (spline->fitted[2], .3, 1e-14);
  close_to (spline->objective[0], .6, 1e-14);
  ita_spline_free (spline);
  double weights[] = {1, 2, 1};
  assert (ita_spline_fit (peak, 1, 3, axis, weights, 1, &spline) == ITA_OK);
  close_to (spline->fitted[0], 3. / 7, 1e-14);
  close_to (spline->fitted[1], 4. / 7, 1e-14);
  close_to (spline->fitted[2], 3. / 7, 1e-14);
  close_to (spline->objective[0], 6. / 7, 1e-14);
  ita_spline_free (spline);
  assert (ita_spline_penalty (axis, 3, &penalty) == ITA_OK);
  double known_penalty[] = {1.5, -3, 1.5, -3, 6, -3, 1.5, -3, 1.5};
  for (size_t j = 0; j < 9; ++j) close_to (penalty->data[j], known_penalty[j], 1e-14);
  ita_matrix_free (penalty);
  double uneven_axis[] = {0, .2, 1, 3, 5, 9}, line[12];
  for (size_t j = 0; j < 6; ++j) { line[j] = 2 + 3 * uneven_axis[j]; line[6 + j] = -7 - .5 * uneven_axis[j]; }
  assert (ita_spline_fit (line, 2, 6, uneven_axis, NULL, 123, &spline) == ITA_OK);
  for (size_t j = 0; j < 12; ++j) close_to (spline->fitted[j], line[j], 1e-12);
  ita_spline_free (spline);
  assert (ita_spline_smooth (line, 2, 6, uneven_axis, NULL, 0, &z) == ITA_OK);
  for (size_t j = 0; j < 12; ++j) close_to (z->data[j], line[j], 0);
  ita_matrix_free (z);
  double invalid_weights[] = {1, 0, 1};
  assert (ita_spline_fit (peak, 1, 3, axis, invalid_weights, 1, &spline) == ITA_INVALID && !spline);
  double duplicate_axis[] = {0, 0, 1};
  assert (ita_spline_fit (peak, 1, 3, duplicate_axis, NULL, 1, &spline) == ITA_INVALID && !spline);
  assert (ita_spline_fit (peak, 1, 3, axis, NULL, -1, &spline) == ITA_INVALID && !spline);
  double pair_axis[] = {1, 4}, pair[] = {2, 8};
  assert (ita_spline_fit (pair, 1, 2, pair_axis, NULL, 1e6, &spline) == ITA_OK);
  double pair_mid[] = {2};
  assert (ita_spline_evaluate (spline, pair_mid, 1, 1, &z) == ITA_OK);
  close_to (z->data[0], 2, 0);
  ita_matrix_free (z);
  ita_spline_free (spline);
  ita_lowess_options options = ita_lowess_default ();
  options.neighbours = 5;
  options.robust = 0;
  double lowess_axis[] = {-2, -1, 0, 1, 2}, single_peak[] = {0, 0, 1, 0, 0};
  ita_report report;
  assert (ita_lowess (single_peak, 1, 5, lowess_axis, &options, &z, &report) == ITA_OK);
  close_to (z->data[2], 256. / 599, 1e-14);
  assert (report.reason == ITA_STOP_DIRECT && report.iterations == 1);
  ita_matrix_free (z);
  options.neighbours = 5;
  ita_report reports[2];
  assert (ita_lowess (line, 2, 6, uneven_axis, &options, &z, reports) == ITA_OK);
  for (size_t j = 0; j < 12; ++j) close_to (z->data[j], line[j], 1e-12);
  ita_matrix_free (z);
  options.robust = 1;
  options.control = (ita_control){10, 0, 1e-10};
  assert (ita_lowess (line, 2, 6, uneven_axis, &options, &z, reports) == ITA_OK);
  for (size_t j = 0; j < 12; ++j) close_to (z->data[j], line[j], 1e-12);
  ita_matrix_free (z);
  options.control = (ita_control){1, 0, 0};
  assert (ita_lowess (single_peak, 1, 5, lowess_axis, &options, &z, &report) == ITA_CONVERGENCE && z);
  assert (report.reason == ITA_STOP_LIMIT && report.iterations == 1);
  ita_matrix_free (z);
  double robust_axis[21], contaminated[21];
  for (size_t j = 0; j < 21; ++j) { robust_axis[j] = j; contaminated[j] = 2 + .5 * j; }
  contaminated[10] += 30;
  options.neighbours = 11;
  options.control = (ita_control){100, 0, 1e-8};
  assert (ita_lowess (contaminated, 1, 21, robust_axis, &options, &z, &report) == ITA_OK);
  close_to (z->data[10], 7, 1e-8);
  ita_matrix_free (z);
  options.neighbours = 1;
  assert (ita_lowess (single_peak, 1, 5, lowess_axis, &options, &z, &report) == ITA_INVALID && !z);
  double extremes[] = {-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX, -DBL_MAX};
  options.neighbours = 5;
  options.robust = 0;
  assert (ita_lowess (extremes, 1, 5, lowess_axis, &options, &z, &report) == ITA_NUMERIC && !z);
  double wide_axis[] = {-DBL_MAX, DBL_MAX}, wide_values[] = {-2, 2}, zero[] = {0};
  ita_status wide_status = ita_spline_fit (wide_values, 1, 2, wide_axis, NULL, 0, &spline);
  assert (wide_status == ITA_OK || (wide_status == ITA_NUMERIC && !spline));
  if (wide_status == ITA_OK) {
    assert (ita_spline_evaluate (spline, zero, 1, 0, &z) == ITA_OK);
    close_to (z->data[0], 0, 0);
    ita_matrix_free (z);
    ita_spline_free (spline);
  }
  puts ("smoothing tests passed");
  return 0;
}
