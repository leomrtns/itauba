/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/kalman.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void
close_value (double a, double b, double tolerance)
{
  assert (isfinite (a));
  assert (fabs (a - b) <= tolerance);
}

static void
scalar_posterior (void)
{
  const double f = 1, h = 1, q = .25, r = 1, m0 = 0, p0 = 1, y[] = {1, 2};
  ita_kalman_model model = {1, &f, &h, &q, &r, &m0, &p0, 0, 0, 0, 0};
  ita_kalman_result *filter = NULL;
  ita_kalman_smooth_result *smooth = NULL;
  assert (ita_kalman_filter (y, 2, 1, NULL, &model, &filter) == ITA_OK);
  close_value (filter->filtered_mean[0], .5, 1e-14);
  close_value (filter->filtered_covariance[0], .5, 1e-14);
  close_value (filter->predicted_covariance[1], .75, 1e-14);
  close_value (filter->filtered_mean[1], 8. / 7, 1e-14);
  close_value (filter->filtered_covariance[1], 3. / 7, 1e-14);
  close_value (filter->innovation[0], 1, 1e-14);
  close_value (filter->innovation[1], 1.5, 1e-14);
  double expected = -.5 * (2 * log (2 * acos (-1.0)) + log (2) + log (1.75) + .5 + 9. / 7);
  close_value (filter->log_likelihood, expected, 1e-13);
  assert (ita_kalman_smooth (filter, &smooth) == ITA_OK);
  close_value (smooth->mean[0], 13. / 14, 1e-14);
  close_value (smooth->mean[1], 8. / 7, 1e-14);
  close_value (smooth->covariance[0], 5. / 14, 1e-14);
  close_value (smooth->covariance[1], 3. / 7, 1e-14);
  ita_rng rng;
  ita_rng_seed (&rng, 813);
  ita_matrix *paths = NULL, *repeat = NULL;
  assert (ita_kalman_sample (filter, 50000, &rng, &paths) == ITA_OK);
  assert (paths->rows == 50000 && paths->cols == 2);
  double mean[2] = {0}, variance[2] = {0}, cross = 0;
  for (size_t i = 0; i < paths->rows; ++i)
    for (size_t j = 0; j < 2; ++j) mean[j] += paths->data[i * 2 + j] / (double)paths->rows;
  for (size_t i = 0; i < paths->rows; ++i) {
    double x = paths->data[i * 2] - mean[0], y1 = paths->data[i * 2 + 1] - mean[1];
    variance[0] += x * x / (double)paths->rows;
    variance[1] += y1 * y1 / (double)paths->rows;
    cross += x * y1 / (double)paths->rows;
  }
  close_value (mean[0], 13. / 14, .012);
  close_value (mean[1], 8. / 7, .012);
  close_value (variance[0], 5. / 14, .012);
  close_value (variance[1], 3. / 7, .012);
  close_value (cross, 2. / 7, .012);
  ita_rng_seed (&rng, 813);
  assert (ita_kalman_sample (filter, 50000, &rng, &repeat) == ITA_OK);
  assert (!memcmp (paths->data, repeat->data, 100000 * sizeof (double)));
  ita_matrix_free (paths);
  ita_matrix_free (repeat);
  ita_kalman_result_free (filter);
  ita_kalman_smooth_result_free (smooth);
}

static void
missing_and_time_varying (void)
{
  const double f[] = {1, 2}, h[] = {1, 2, 3}, q[] = {.25, .5}, r[] = {1, 2, 3};
  const double m0 = 0, p0 = 1, y[] = {1, NAN, 2};
  const unsigned char mask[] = {1, 0, 1};
  ita_kalman_model model = {1, f, h, q, r, &m0, &p0, 1, 1, 1, 1};
  ita_kalman_result *filter = NULL;
  assert (ita_kalman_filter (y, 3, 1, mask, &model, &filter) == ITA_OK);
  close_value (filter->filtered_mean[1], .5, 1e-14);
  close_value (filter->filtered_covariance[1], .75, 1e-14);
  close_value (filter->predicted_mean[2], 1, 1e-14);
  close_value (filter->predicted_covariance[2], 3.5, 1e-14);
  close_value (filter->filtered_mean[2], 16. / 23, 1e-14);
  close_value (filter->filtered_covariance[2], 7. / 23, 1e-14);
  assert (filter->observed_count[1] == 0 && isnan (filter->innovation[1]));
  assert (isnan (filter->innovation_covariance[1]));
  ita_kalman_result_free (filter);
  assert (ita_kalman_filter (y, 3, 1, NULL, &model, &filter) == ITA_INVALID && !filter);
  const unsigned char bad_mask[] = {1, 2, 1};
  assert (ita_kalman_filter (y, 3, 1, bad_mask, &model, &filter) == ITA_INVALID && !filter);
  model.observation_stride = SIZE_MAX;
  assert (ita_kalman_filter (y, 3, 1, mask, &model, &filter) == ITA_INVALID && !filter);
}

static void
degenerate_states (void)
{
  const double zero[] = {0, 0, 0, 0}, identity[] = {1, 0, 0, 1}, p0[] = {1, 0, 0, 0};
  const double m0[] = {0, 0}, y[] = {1, 99, 3, -8};
  ita_kalman_model model = {2, zero, identity, zero, identity, m0, p0, 0, 0, 0, 0};
  ita_kalman_result *filter = NULL;
  ita_kalman_smooth_result *smooth = NULL;
  assert (ita_kalman_filter (y, 2, 2, NULL, &model, &filter) == ITA_OK);
  assert (ita_kalman_smooth (filter, &smooth) == ITA_OK);
  close_value (smooth->mean[0], .5, 1e-14);
  close_value (smooth->mean[1], 0, 1e-14);
  close_value (smooth->mean[2], 0, 1e-14);
  close_value (smooth->mean[3], 0, 1e-14);
  close_value (smooth->covariance[0], .5, 1e-14);
  ita_rng rng;
  ita_rng_seed (&rng, 91);
  ita_matrix *paths = NULL;
  assert (ita_kalman_sample (filter, 100, &rng, &paths) == ITA_OK);
  for (size_t i = 0; i < 100; ++i) {
    close_value (paths->data[i * 4 + 1], 0, 1e-15);
    close_value (paths->data[i * 4 + 2], 0, 1e-15);
    close_value (paths->data[i * 4 + 3], 0, 1e-15);
  }
  ita_matrix_free (paths);
  ita_kalman_result_free (filter);
  ita_kalman_smooth_result_free (smooth);
  /* Deterministic random-walk state: observations share one unknown latent. Exact posterior N(sum(y)/(1+n),1/(1+n)); every path is
     constant. */
  const double f = 1, h = 1, q = 0, r = 1, m = 0, p = 1, ys[] = {1, 2, 3};
  model = (ita_kalman_model){1, &f, &h, &q, &r, &m, &p, 0, 0, 0, 0};
  assert (ita_kalman_filter (ys, 3, 1, NULL, &model, &filter) == ITA_OK);
  assert (ita_kalman_smooth (filter, &smooth) == ITA_OK);
  for (size_t t = 0; t < 3; ++t) {
    close_value (smooth->mean[t], 1.5, 1e-14);
    close_value (smooth->covariance[t], .25, 1e-14);
  }
  assert (ita_kalman_sample (filter, 100, &rng, &paths) == ITA_OK);
  for (size_t i = 0; i < 100; ++i) {
    close_value (paths->data[i * 3], paths->data[i * 3 + 1], 1e-13);
    close_value (paths->data[i * 3 + 1], paths->data[i * 3 + 2], 1e-13);
  }
  ita_matrix_free (paths);
  ita_kalman_result_free (filter);
  ita_kalman_smooth_result_free (smooth);
}

static void
invalid_models (void)
{
  const double f = 1, h = 1, q = -.1, r = 1, m0 = 0, p0 = 1, y = 1;
  ita_kalman_model model = {1, &f, &h, &q, &r, &m0, &p0, 0, 0, 0, 0};
  ita_kalman_result *filter = NULL;
  /* At one step F/Q are unused, and may be absent. */
  model.transition = NULL;
  model.process_covariance = NULL;
  assert (ita_kalman_filter (&y, 1, 1, NULL, &model, &filter) == ITA_OK);
  ita_kalman_result_free (filter);
  const double yy[] = {1, 2};
  model.transition = &f;
  model.process_covariance = &q;
  assert (ita_kalman_filter (yy, 2, 1, NULL, &model, &filter) == ITA_INVALID && !filter);
  const double zero = 0;
  model.process_covariance = &zero;
  model.measurement_covariance = &zero;
  assert (ita_kalman_filter (yy, 2, 1, NULL, &model, &filter) == ITA_INVALID && !filter);
  model.measurement_covariance = &r;
  model.initial_covariance = &q;
  assert (ita_kalman_filter (yy, 2, 1, NULL, &model, &filter) == ITA_INVALID && !filter);
  assert (ita_kalman_filter (yy, 0, 1, NULL, &model, &filter) == ITA_INVALID && !filter);
  ita_kalman_result_free (NULL);
  ita_kalman_smooth_result_free (NULL);
}

int
main (void)
{
  scalar_posterior ();
  missing_and_time_varying ();
  degenerate_states ();
  invalid_models ();
  puts ("kalman: analytic filter/smoother, correlated FFBS draws, time-varying/missing and PSD cases passed");
  return 0;
}
