/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/signal.h"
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

/* Compare two reweighting passes with dense solves of diag(w) + 18 D'D. */
static void
test_adaptive_baseline (void)
{
  const double x[] = {1, 1.4, 1.1, 4.5, 6, 2.2, 1.3, 1.8, 1.7};
  const double axis[] = {0, 1, 3, 4, 5, 7, 8, 10, 11};
  const double affine[] = {-1, 0, 1, 2, 3, 4, 5, 6, 7};
  const double isolated_peak[] = {-1, 0, 1, 2, 21, 4, 5, 6, 7};
  const ita_baseline_method methods[] = {ITA_BASELINE_ARPLS, ITA_BASELINE_AIRPLS};
  const double reference[][9] = {
    {1.218264198300044, 1.398079227763543, 1.565769284448947, 1.709316100064366, 1.790825373043618,
     1.821245594988612, 1.811704154562456, 1.794369300563604, 1.772981350658360},
    {1.098827910007558, 1.214420054563861, 1.324706359748476, 1.436048167046974, 1.538299819923540,
     1.621315661842358, 1.674950036267615, 1.725360696345931, 1.771910642212396}
  };
  const double objective[] = {3.301794866551185, .7703949482360444};
  for (size_t method = 0; method < 2; ++method) {
    ita_baseline_options o = ita_baseline_options_for (methods[method]);
    ita_report report;
    ita_matrix *z = NULL;
    assert (o.method == methods[method] && o.lambda > 0 && o.control.rel_tol > 0);
    assert (ita_baseline (affine, 1, 9, NULL, &o, &z, &report) == ITA_OK);
    assert (report.reason == ITA_STOP_DIRECT && report.iterations == 0 && report.objective == 0);
    for (size_t j = 0; j < 9; ++j) close_to (z->data[j], affine[j], 0);
    ita_matrix_free (z);
    assert (ita_baseline (isolated_peak, 1, 9, NULL, &o, &z, &report) == ITA_OK && z);
    for (size_t j = 0; j < 9; ++j) close_to (z->data[j], affine[j], 1e-10);
    ita_matrix_free (z);

    o.lambda = 18;
    o.control = (ita_control){2, 0, 0};
    assert (ita_baseline (x, 1, 9, axis, &o, &z, &report) == ITA_CONVERGENCE);
    assert (report.reason == ITA_STOP_LIMIT && report.iterations == 2 && z);
    close_to (report.objective, objective[method], 1e-12);
    for (size_t j = 0; j < 9; ++j) close_to (z->data[j], reference[method][j], 1e-12);
    ita_matrix_free (z);
    assert (ita_baseline_correct (x, 1, 9, NULL, &o, &z, NULL) == ITA_CONVERGENCE && z);
    for (size_t j = 0; j < 9; ++j) close_to (z->data[j] + reference[method][j], x[j], 1e-12);
    assert (z->data[0] < 0);
    ita_matrix_free (z);

    o.control = (ita_control){2, 1000, 0};
    assert (ita_baseline (x, 1, 9, NULL, &o, &z, &report) == ITA_OK && z);
    assert (report.reason == ITA_STOP_ABSOLUTE && report.iterations == 1);
    ita_matrix_free (z);
    o.lambda = 0;
    assert (ita_baseline (x, 1, 9, NULL, &o, &z, NULL) == ITA_INVALID && !z);
  }
}

/* airPLS gives a symmetric trough progressively less weight at its two ends.
   With this large penalty, the end weights become too small to anchor the slope
   while the negative residual at the centre is still well above round-off. */
static void
test_adaptive_retains_last_solve (void)
{
  const double trough[] = {0, -1, 0};
  ita_baseline_options options = ita_baseline_options_for (ITA_BASELINE_AIRPLS);
  options.lambda = 1e13;
  options.control = (ita_control){20, 0, 0};
  ita_matrix *baseline = NULL, *bounded = NULL;
  ita_report report;
  assert (ita_baseline (trough, 1, 3, NULL, &options, &baseline, &report) == ITA_CONVERGENCE && baseline);
  assert (report.reason == ITA_STOP_NUMERIC && report.iterations > 0 && report.iterations < options.control.max_iter);
  options.control.max_iter = report.iterations;
  assert (ita_baseline (trough, 1, 3, NULL, &options, &bounded, &report) == ITA_CONVERGENCE && bounded);
  assert (report.reason == ITA_STOP_LIMIT && report.iterations == options.control.max_iter);
  for (size_t j = 0; j < 3; ++j) close_to (baseline->data[j], bounded->data[j], 0);
  ita_matrix_free (bounded);
  ita_matrix_free (baseline);
}

int
main (void)
{
  test_adaptive_baseline ();
  test_adaptive_retains_last_solve ();
  ita_matrix *z = NULL;
  double axis[] = {0, 1, 2, 3, 4, 5, 6}, x[] = {1, 3, 5, 7, 9, 11, 13};
  assert (ita_normalise (x, 1, 7, ITA_NORM_SUM, NULL, &z) == ITA_OK);
  close_to (z->data[0], 1. / 49, 1e-14);
  ita_matrix_free (z);
  assert (ita_normalise (x, 1, 7, ITA_NORM_AREA, axis, &z) == ITA_OK);
  close_to (z->data[0], 1. / 42, 1e-14);
  ita_matrix_free (z);
  assert (ita_normalise (x, 1, 7, ITA_NORM_RANGE, NULL, &z) == ITA_OK);
  close_to (z->data[0], 0, 0);
  close_to (z->data[6], 1, 0);
  ita_matrix_free (z);
  double constant[] = {4, 4, 4}, cancellation[] = {-1, 1};
  assert (ita_normalise (constant, 1, 3, ITA_NORM_ZSCORE, NULL, &z) == ITA_OK);
  for (size_t j = 0; j < 3; ++j) close_to (z->data[j], 0, 0);
  ita_matrix_free (z);
  assert (ita_normalise (cancellation, 1, 2, ITA_NORM_SUM, NULL, &z) == ITA_NUMERIC && !z);
  assert (ita_normalise (x, 0, 7, ITA_NORM_SUM, NULL, &z) == ITA_INVALID && !z);
  double new_axis[] = {.5, 2.5, 6};
  assert (ita_resample (x, 1, 7, axis, new_axis, 3, &z) == ITA_OK);
  close_to (z->data[0], 2, 0);
  close_to (z->data[1], 6, 0);
  close_to (z->data[2], 13, 0);
  ita_matrix_free (z);
  assert (ita_difference (x, 1, 7, &z) == ITA_OK);
  for (size_t j = 0; j < 6; ++j) close_to (z->data[j], 2, 0);
  ita_matrix_free (z);
  double t[21], quadratic[21];
  for (size_t j = 0; j < 21; ++j) { t[j] = j * .25; quadratic[j] = 3 * t[j] * t[j] + 2 * t[j] + 5; }
  assert (ita_savgol (quadratic, 1, 21, t, 7, 2, 1, &z) == ITA_OK);
  for (size_t j = 0; j < 21; ++j) close_to (z->data[j], 6 * t[j] + 2, 1e-10);
  ita_matrix_free (z);
  assert (ita_savgol (quadratic, 1, 21, t, 7, 2, 2, &z) == ITA_OK);
  for (size_t j = 0; j < 21; ++j) close_to (z->data[j], 6, 1e-9);
  ita_matrix_free (z);
  t[4] += .01;
  assert (ita_savgol (quadratic, 1, 21, t, 7, 2, 1, &z) == ITA_INVALID && !z);
  t[4] -= .01;
  ita_baseline_options options = ita_baseline_default ();
  ita_report report;
  double peak[] = {2, 2, 2, 2, 20, 2, 2, 2, 2}, base_axis[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  options.lambda = 1e3;
  assert (ita_baseline (peak, 1, 9, base_axis, &options, &z, &report) == ITA_OK);
  assert (report.reason == ITA_STOP_RELATIVE);
  assert (z->data[4] < 3);
  ita_matrix_free (z);
  options.control.max_iter = 1;
  options.control.abs_tol = options.control.rel_tol = 0;
  assert (ita_baseline (peak, 1, 9, NULL, &options, &z, &report) == ITA_CONVERGENCE);
  assert (report.reason == ITA_STOP_LIMIT && report.iterations == 1);
  ita_matrix_free (z);
  options = ita_baseline_default ();
  options.method = ITA_BASELINE_RUBBERBAND;
  assert (ita_baseline_correct (peak, 1, 9, base_axis, &options, &z, &report) == ITA_OK);
  for (size_t j = 0; j < 9; ++j) close_to (z->data[j], j == 4 ? 18 : 0, 1e-14);
  ita_matrix_free (z);
  options.method = ITA_BASELINE_OPENING;
  options.window = 3;
  assert (ita_baseline (peak, 1, 9, NULL, &options, &z, &report) == ITA_OK);
  for (size_t j = 0; j < 9; ++j) close_to (z->data[j], 2, 1e-14);
  ita_matrix_free (z);
  options.method = ITA_BASELINE_POLYNOMIAL;
  options.order = 1;
  assert (ita_baseline (x, 1, 7, axis, &options, &z, &report) == ITA_OK);
  for (size_t j = 0; j < 7; ++j) close_to (z->data[j], x[j], 1e-12);
  ita_matrix_free (z);
  unsigned char *mask = NULL;
  assert (ita_despike (peak, 1, 9, base_axis, 5, 1, 8, &z, &mask) == ITA_OK);
  assert (mask[4] == 1);
  close_to (z->data[4], 2, 0);
  for (size_t j = 0; j < 9; ++j) if (j != 4) assert (!mask[j]);
  ita_free (mask);
  ita_matrix_free (z);
  double matrix[] = {2, 4, 6, 3, 6, 9, 7, 8, 12};
  assert (ita_subtract_percentile (matrix, 3, 3, .5, &z) == ITA_OK);
  close_to (z->data[0], -1, 0);
  close_to (z->data[3], 0, 0);
  close_to (z->data[8], 3, 0);
  ita_matrix_free (z);
  double reference[] = {0, 0, 1, 5, 1, 0, 0}, emsc[7];
  for (size_t j = 0; j < 7; ++j) emsc[j] = 3 * reference[j] + 2 + .5 * axis[j];
  assert (ita_emsc (emsc, 1, 7, axis, reference, 1, &z) == ITA_OK);
  for (size_t j = 0; j < 7; ++j) close_to (z->data[j], reference[j], 1e-12);
  ita_matrix_free (z);
  assert (ita_emsc (x, 1, 7, axis, x, 1, &z) == ITA_RANK && !z);
  double additive[] = {1, 2, 3, 4, 3, 4, 5, 6, -1, 0, 1, 2};
  ita_polish *polish = NULL;
  ita_control control = {100, 1e-12, 1e-12};
  assert (ita_median_polish (additive, 3, 4, &control, &polish) == ITA_OK);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 4; ++j) {
      close_to (polish->residual->data[i * 4 + j], 0, 1e-14);
      close_to (polish->row_effects[i] + polish->column_effects[j] + polish->residual->data[i * 4 + j],
                additive[i * 4 + j], 1e-14);
    }
  ita_polish_free (polish);
  double observations[] = {2, 4, 5, 9, 8, 14}, coordinates[] = {0, 1, 2};
  unsigned char background[] = {1, 0, 1};
  assert (ita_local_background_coords (observations, 3, 2, coordinates, 1, background, 2, 1, 1, &z) == ITA_OK);
  for (size_t j = 0; j < 6; ++j) close_to (z->data[j], 0, 1e-14);
  ita_matrix_free (z);
  size_t neighbours[] = {0, 2, 0, 2, 0, 2};
  double weights[] = {1, 0, 1, 1, 0, 1};
  assert (ita_local_background (observations, 3, 2, neighbours, weights, 2, 1, &z) == ITA_OK);
  for (size_t j = 0; j < 6; ++j) close_to (z->data[j], 0, 1e-14);
  ita_matrix_free (z);
  weights[0] = -1;
  assert (ita_local_background (observations, 3, 2, neighbours, weights, 2, 1, &z) == ITA_INVALID && !z);
  double extreme[] = {-DBL_MAX, DBL_MAX}, extreme_peak[] = {-DBL_MAX, DBL_MAX, -DBL_MAX};
  assert (ita_subtract_percentile (extreme, 2, 1, 0, &z) == ITA_NUMERIC && !z);
  assert (ita_difference (extreme, 1, 2, &z) == ITA_NUMERIC && !z);
  options.method = ITA_BASELINE_RUBBERBAND;
  assert (ita_baseline (extreme_peak, 1, 3, NULL, &options, &z, &report) == ITA_NUMERIC && !z);
  assert (report.reason == ITA_STOP_NUMERIC);
  assert (ita_baseline_correct (extreme_peak, 1, 3, NULL, &options, &z, &report) == ITA_NUMERIC && !z);
  assert (ita_despike (extreme_peak, 1, 3, NULL, 3, 1, 8, &z, &mask) == ITA_NUMERIC && !z && !mask);
  double wide_axis[] = {-DBL_MAX, DBL_MAX}, middle[] = {0}, ramp[] = {-2, 2};
  assert (ita_resample (ramp, 1, 2, wide_axis, middle, 1, &z) == ITA_OK);
  close_to (z->data[0], 0, 0);
  ita_matrix_free (z);
  double wide_five[] = {-DBL_MAX, -DBL_MAX / 2, 0, DBL_MAX / 2, DBL_MAX};
  double wide_line[] = {1, 2, 3, 4, 5}, wide_peak[] = {1, 2, 9, 4, 5};
  options.method = ITA_BASELINE_RUBBERBAND;
  assert (ita_baseline (wide_peak, 1, 5, wide_five, &options, &z, &report) == ITA_OK);
  for (size_t j = 0; j < 5; ++j) close_to (z->data[j], wide_line[j], 1e-14);
  ita_matrix_free (z);
  options = ita_baseline_default ();
  options.method = ITA_BASELINE_POLYNOMIAL;
  options.order = 1;
  assert (ita_baseline (wide_line, 1, 5, wide_five, &options, &z, &report) == ITA_OK);
  for (size_t j = 0; j < 5; ++j) close_to (z->data[j], wide_line[j], 1e-12);
  ita_matrix_free (z);
  double wide_reference[] = {0, 0, 1, 0, 0}, wide_emsc[] = {1.5, 1.75, 5, 2.25, 2.5};
  assert (ita_emsc (wide_emsc, 1, 5, wide_five, wide_reference, 1, &z) == ITA_OK);
  for (size_t j = 0; j < 5; ++j) close_to (z->data[j], wide_reference[j], 1e-12);
  ita_matrix_free (z);
  double two_peaks[18];
  for (size_t j = 0; j < 18; ++j) two_peaks[j] = peak[j % 9];
  options = ita_baseline_default ();
  options.control = (ita_control){1, 0, 0};
  ita_report two_reports[2];
  assert (ita_baseline (two_peaks, 2, 9, NULL, &options, &z, two_reports) == ITA_CONVERGENCE && z);
  assert (two_reports[0].iterations == 1 && two_reports[1].iterations == 1);
  ita_matrix_free (z);
  puts ("signal tests passed");
  return 0;
}
