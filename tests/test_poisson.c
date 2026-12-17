/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include <itauba/poisson.h>
#include <assert.h>
#include <math.h>
#include <string.h>

static void
check_result (const double *x, const ita_poisson_options *options, const ita_unmix_result *result)
{
  size_t n = result->a->rows, k = result->a->cols, p = result->s->cols;
  assert (result->history_length == result->report.iterations + 1);
  assert (result->history[result->history_length - 1] == result->report.objective);
  assert (result->inner_report.reason == ITA_STOP_NONE);
  for (size_t i = 1; i < result->history_length; ++i) assert (result->history[i] <= result->history[i - 1]);
  double loss = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      double mu = options->background ? options->background[i * options->background_stride + j] : 0;
      for (size_t h = 0; h < k; ++h) {
        assert (result->a->data[i * k + h] >= 0 && result->s->data[h * p + j] >= 0);
        mu += result->a->data[i * k + h] * result->s->data[h * p + j];
      }
      double count = x[i * p + j];
      assert (fabs (result->residual->data[i * p + j] - (count - mu)) < 1e-12);
      loss += count > 0 ? mu - count + count * log (count / mu) : mu;
    }
  assert (fabs (result->report.objective - loss) < 1e-11);
}

static void
test_fixed_fit (void)
{
  /* With a background proportional to the single reference, the scale MLE depends on the row total. */
  const double fixed[] = {1, 2}, background[] = {1, 2};
  const double x[] = {5, 1, 0, 0, .5, 1};
  ita_poisson_options options = ita_poisson_options_default ();
  options.fixed = fixed;
  options.fixed_count = 1;
  options.background = background;
  options.control = (ita_control){500, 0, 1e-14};

  ita_unmix_result *result = NULL;
  assert (ita_poisson_nmf (x, 3, 2, 1, &options, &result) == ITA_OK);
  assert (memcmp (result->s->data, fixed, sizeof fixed) == 0);
  assert (fabs (result->a->data[0] - 1) < 1e-6);
  assert (result->a->data[1] == 0 && result->a->data[2] == 0);
  assert (fabs (result->residual->data[0] - 3) < 1e-6 && fabs (result->residual->data[1] + 3) < 2e-6);
  check_result (x, &options, result);
  ita_unmix_result_free (result);

  /* A caller can fit more supplied references than there are rows. */
  const double one_row[] = {3, 6, 4}, two_fixed[] = {1, 0, 0, 0, 1, 0}, three_background[] = {1, 2, 3};
  options.fixed = two_fixed;
  options.fixed_count = 2;
  options.background = three_background;
  assert (ita_poisson_nmf (one_row, 1, 3, 2, &options, &result) == ITA_OK);
  assert (fabs (result->a->data[0] - 2) < 1e-6 && fabs (result->a->data[1] - 4) < 1e-6);
  check_result (one_row, &options, result);
  ita_unmix_result_free (result);
}

static void
test_strides_and_limits (void)
{
  const double x[] = {3.5, 6, 4, 5, 7, 0}, fixed[] = {1, 0, 0, 0, 1, 0};
  const double background[] = {1, 2, 3, NAN, 4, 3, 0, NAN};
  ita_poisson_options options = ita_poisson_options_default ();
  options.fixed = fixed;
  options.fixed_count = 2;
  options.background = background;
  options.background_stride = 4;
  options.control = (ita_control){500, 0, 1e-14};

  ita_unmix_result *result = NULL;
  assert (ita_poisson_nmf (x, 2, 3, 2, &options, &result) == ITA_OK);
  const double expected[] = {2.5, 4, 1, 4};
  for (size_t i = 0; i < 4; ++i) assert (fabs (result->a->data[i] - expected[i]) < 1e-6);
  check_result (x, &options, result);
  ita_unmix_result_free (result);

  options.control = (ita_control){1, 0, 0};
  assert (ita_poisson_nmf (x, 2, 3, 2, &options, &result) == ITA_CONVERGENCE);
  assert (result->report.reason == ITA_STOP_LIMIT && result->report.iterations == 1);
  check_result (x, &options, result);
  ita_unmix_result_free (result);

  const double unsupported[] = {3.5, 6, 4, 5, 7, 1};
  assert (ita_poisson_nmf (unsupported, 2, 3, 2, &options, &result) == ITA_INVALID && !result);
  const double overridden_support[] = {1, 0, 1, 0, 1, 1};
  options.initial_s = overridden_support;
  assert (ita_poisson_nmf (unsupported, 2, 3, 2, &options, &result) == ITA_INVALID && !result);
  options.background_stride = 2;
  assert (ita_poisson_nmf (x, 2, 3, 2, &options, &result) == ITA_INVALID && !result);
  options.background_stride = SIZE_MAX;
  assert (ita_poisson_nmf (x, 2, 3, 2, &options, &result) == ITA_OVERFLOW && !result);
}

static void
test_factorisation (void)
{
  const double fixed[] = {3, 2, 1, 0, 1, 2}, free_signal[] = {0, 1, 3, 4, 2, 0};
  const double initial[] = {0, 0, 0, 0, 0, 0, 0, .3, 1, 1.1, .4, 0}, background[] = {1, 2, 3, 4, 1, 0};
  const double amounts[] = {1, 1, 2, 1, 1, 3, 1, 2, 4, 2, 3, 5};
  double x[36];
  for (size_t i = 0; i < 6; ++i)
    for (size_t j = 0; j < 6; ++j)
      x[i * 6 + j] = background[j] + amounts[i * 2] * fixed[j] + amounts[i * 2 + 1] * free_signal[j];
  ita_poisson_options options = ita_poisson_options_default ();
  options.fixed = fixed;
  options.fixed_count = 1;
  options.initial_s = initial;
  options.background = background;
  options.control = (ita_control){2000, 1e-13, 1e-11};

  ita_unmix_result *result = NULL;
  assert (ita_poisson_nmf (x, 6, 6, 2, &options, &result) == ITA_OK);
  assert (result->report.objective <= options.control.abs_tol);
  assert (memcmp (fixed, result->s->data, sizeof fixed) == 0);
  assert (result->s->data[6] == 0 && result->s->data[11] == 0);
  for (size_t i = 0; i < 36; ++i) assert (fabs (result->residual->data[i]) < 2e-6);
  check_result (x, &options, result);
  ita_unmix_result_free (result);

  options.initial_s = NULL;
  options.control = (ita_control){3, 0, 0};
  ita_unmix_result *repeated = NULL;
  assert (ita_poisson_nmf (x, 6, 6, 2, &options, &result) == ITA_CONVERGENCE);
  assert (ita_poisson_nmf (x, 6, 6, 2, &options, &repeated) == ITA_CONVERGENCE);
  assert (memcmp (result->a->data, repeated->a->data, sizeof amounts) == 0);
  assert (memcmp (result->s->data, repeated->s->data, sizeof initial) == 0);
  ita_unmix_result_free (result);
  ita_unmix_result_free (repeated);
}

static void
test_free_rank_one (void)
{
  /* The Poisson rank-one fit with zero background is the independence model for this count table. */
  const double x[] = {2, 0, 4, 1, 2, 3, 0, 0, 0};
  const double expected[] = {1.5, 1, 3.5, 1.5, 1, 3.5, 0, 0, 0};
  ita_poisson_options options = ita_poisson_options_default ();
  ita_unmix_result *result = NULL;
  assert (ita_poisson_nmf (x, 3, 3, 1, &options, &result) == ITA_OK);
  for (size_t i = 0; i < 9; ++i) assert (fabs (x[i] - result->residual->data[i] - expected[i]) < 1e-12);
  check_result (x, &options, result);
  ita_unmix_result_free (result);
}

static void
test_invalid_and_zero (void)
{
  const double zero[] = {0, 0};
  ita_unmix_result *result = NULL;
  assert (ita_poisson_nmf (zero, 1, 2, 1, NULL, &result) == ITA_OK);
  assert (result->report.reason == ITA_STOP_ABSOLUTE && result->report.objective == 0 && result->a->data[0] == 0);
  assert (result->residual->data[0] == 0 && result->residual->data[1] == 0);
  ita_unmix_result_free (result);

  const double signed_data[] = {1, -1};
  assert (ita_poisson_nmf (signed_data, 1, 2, 1, NULL, &result) == ITA_INVALID && !result);
  assert (ita_poisson_nmf (zero, 1, 2, 2, NULL, &result) == ITA_INVALID && !result);
  ita_poisson_options options = ita_poisson_options_default ();
  options.background = signed_data;
  assert (ita_poisson_nmf (zero, 1, 2, 1, &options, &result) == ITA_INVALID && !result);
  options.control.max_iter = SIZE_MAX;
  assert (ita_poisson_nmf (zero, 1, 2, 1, &options, &result) == ITA_OVERFLOW && !result);
}

int
main (void)
{
  test_fixed_fit ();
  test_strides_and_limits ();
  test_factorisation ();
  test_free_rank_one ();
  test_invalid_and_zero ();
  return 0;
}
