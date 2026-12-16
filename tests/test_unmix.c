/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/unmix.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void
close_value (double actual, double expected, double tolerance)
{
  assert (isfinite (actual));
  assert (fabs (actual - expected) <= tolerance);
}

static void
check_reconstruction (const double *x, const ita_unmix_result *r)
{
  size_t n = r->a->rows, k = r->a->cols, p = r->s->cols;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      double value = r->residual->data[i * p + j];
      for (size_t h = 0; h < k; ++h) value += r->a->data[i * k + h] * r->s->data[h * p + j];
      close_value (value, x[i * p + j], 1e-11);
    }
}

static void
fixed_fits (void)
{
  const double s[] = {1, 0, 0, 2}, x[] = {2, 2};
  ita_unmix_result *r = NULL;
  assert (ita_fit (x, 1, 2, s, 2, ITA_UCLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0], 2, 1e-13);
  close_value (r->a->data[1], 1, 1e-13);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);
  assert (ita_fit (x, 1, 2, s, 2, ITA_NNLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0], 2, 1e-13);
  close_value (r->a->data[1], 1, 1e-13);
  ita_unmix_result_free (r);
  /* Direct derivative under b=1-a gives a=.4: posthoc NNLS gives 2/3. */
  assert (ita_fit (x, 1, 2, s, 2, ITA_FCLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0], .4, 1e-13);
  close_value (r->a->data[1], .6, 1e-13);
  close_value (r->a->data[0] + r->a->data[1], 1, 1e-14);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);
  const double boundary[] = {-2, 3};
  assert (ita_fit (boundary, 1, 2, s, 2, ITA_NNLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0], 0, 1e-13);
  close_value (r->a->data[1], 1.5, 1e-13);
  close_value (r->residual->data[0], -2, 1e-13);
  ita_unmix_result_free (r);
  assert (ita_fit (boundary, 1, 2, s, 2, ITA_FCLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0], 0, 1e-13);
  close_value (r->a->data[1], 1, 1e-13);
  ita_unmix_result_free (r);
  const double duplicate[] = {1, 2, 2, 4};
  assert (ita_fit (x, 1, 2, duplicate, 2, ITA_UCLS, NULL, &r) == ITA_RANK && !r);
  assert (ita_fit (x, 0, 2, s, 2, ITA_NNLS, NULL, &r) == ITA_INVALID && !r);
  ita_control short_run = {1, 0, 0};
  assert (ita_fit (x, 1, 2, s, 2, ITA_NNLS, &short_run, &r) == ITA_CONVERGENCE);
  assert (r && r->report.reason == ITA_STOP_LIMIT && r->report.iterations == 1);
  assert (r->a->data[0] >= 0 && r->a->data[1] >= 0);
  ita_unmix_result_free (r);
  const double weak[] = {1e-100, 2e-100};
  assert (ita_fit (weak, 1, 2, s, 2, ITA_NNLS, NULL, &r) == ITA_OK);
  close_value (r->a->data[0] / 1e-100, 1, 1e-12);
  close_value (r->a->data[1] / 1e-100, 1, 1e-12);
  ita_unmix_result_free (r);
  const double enormous[] = {1e200, 0, 0, 2e200};
  assert (ita_fit (x, 1, 2, enormous, 2, ITA_NNLS, NULL, &r) == ITA_NUMERIC && !r);
  const double ordinate[] = {1, 0}, huge_residual[] = {0, 1e200};
  assert (ita_fit (huge_residual, 1, 2, ordinate, 1, ITA_UCLS, NULL, &r) == ITA_NUMERIC && !r);
  const double huge_total[] = {0, 1e154, 0, 1e154};
  assert (ita_fit (huge_total, 2, 2, ordinate, 1, ITA_UCLS, NULL, &r) == ITA_NUMERIC && !r);
}

static void
mcr_fits (void)
{
  const double s[] = {1, 0, 1, 0, 1, 2}, a[] = {1, 0, 0, 1, .3, .7, .6, .4};
  double x[12];
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 3; ++j) x[i * 3 + j] = a[i * 2] * s[j] + a[i * 2 + 1] * s[3 + j];
  ita_mcr_options o = ita_mcr_options_default ();
  ita_unmix_result *r = NULL;
  o.fixed_count = 2;
  o.fixed = s;
  assert (ita_mcr (x, 4, 3, 2, &o, &r) == ITA_OK);
  for (size_t z = 0; z < 8; ++z) close_value (r->a->data[z], a[z], 1e-12);
  assert (!memcmp (r->s->data, s, sizeof (s)));
  close_value (r->report.objective, 0, 1e-24);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);
  const double initial[] = {1, 0, 1, .1, .8, 1.8};
  o.fixed_count = 1;
  o.initial_s = initial;
  o.control = (ita_control){2000, 1e-18, 1e-11};
  assert (ita_mcr (x, 4, 3, 2, &o, &r) == ITA_OK);
  assert (!memcmp (r->s->data, s, 3 * sizeof (double)));
  assert (r->report.objective < 1e-8);
  for (size_t z = 1; z < r->history_length; ++z) assert (r->history[z] <= r->history[z - 1] + 1e-12);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);
  o.control = (ita_control){1, 0, 0};
  assert (ita_mcr (x, 4, 3, 2, &o, &r) == ITA_CONVERGENCE);
  assert (r->report.reason == ITA_STOP_LIMIT && r->report.iterations == 1);
  ita_unmix_result_free (r);
  const double signed_s[] = {1, -1, 0, 0, 1, -2}, signed_x[] = {1, -1, 0, 0, 1, -2, .3, .4, -1.4};
  o = ita_mcr_options_default ();
  o.fixed_count = 2;
  o.fixed = signed_s;
  o.nonnegative = 0;
  assert (ita_mcr (signed_x, 3, 3, 2, &o, &r) == ITA_OK);
  close_value (r->report.objective, 0, 1e-25);
  check_reconstruction (signed_x, r);
  assert (!memcmp (r->s->data, signed_s, sizeof (signed_s)));
  ita_unmix_result_free (r);
  o.nonnegative = 1;
  assert (ita_mcr (signed_x, 3, 3, 2, &o, &r) == ITA_INVALID && !r);
  /* Initial fits need one active coefficient, but the third signal ordinate needs both. A nested limit restores the last complete outer
     iterate. */
  const double shared[] = {1, 0, .1, 0, 1, .1};
  o = ita_mcr_options_default ();
  o.initial_s = shared;
  o.inner = (ita_control){1, 0, 0};
  o.control = (ita_control){10, 0, 0};
  assert (ita_mcr (shared, 2, 3, 2, &o, &r) == ITA_CONVERGENCE);
  assert (r->report.reason == ITA_STOP_LIMIT && r->report.iterations == 0);
  assert (r->inner_report.reason == ITA_STOP_LIMIT && r->inner_report.iterations == 1);
  assert (r->history_length == 1);
  assert (!memcmp (r->s->data, shared, sizeof (shared)));
  close_value (r->report.objective, r->history[0], 1e-25);
  check_reconstruction (shared, r);
  ita_unmix_result_free (r);
}

static void
ridge_mcr_fits (void)
{
  const double duplicate[] = {1, 0, 1, 0}, x[] = {2, 0, 4, 0};
  ita_ridge_mcr_options o = ita_ridge_mcr_options_default ();
  ita_unmix_result *r = NULL;
  o.mcr.fixed_count = 2;
  o.mcr.fixed = duplicate;
  o.lambda_a = 2;
  o.lambda_s = 7;
  /* The fixed, duplicate spectra are indistinguishable. Ridge selects equal contributions and leaves spectra exact. */
  assert (ita_ridge_mcr (x, 2, 2, 2, &o, &r) == ITA_OK);
  close_value (r->a->data[0], .5, 1e-12);
  close_value (r->a->data[1], .5, 1e-12);
  close_value (r->a->data[2], 1, 1e-12);
  close_value (r->a->data[3], 1, 1e-12);
  assert (!memcmp (r->s->data, duplicate, sizeof (duplicate)));
  close_value (r->report.objective, 10, 1e-12);
  assert (r->report.reason == ITA_STOP_DIRECT && r->history_length == 1);
  close_value (r->history[0], r->report.objective, 1e-12);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);

  o.mcr.inner = (ita_control){1, 0, 0};
  assert (ita_ridge_mcr (x, 2, 2, 2, &o, &r) == ITA_CONVERGENCE);
  assert (r->report.reason == ITA_STOP_LIMIT && r->report.iterations == 0 && r->history_length == 1);
  assert (r->inner_report.reason == ITA_STOP_LIMIT && r->inner_report.iterations == 1);
  close_value (r->report.objective, 40. / 3., 1e-12);
  close_value (r->history[0], r->report.objective, 1e-12);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);

  const double s[] = {1, 0, 0, 2}, closed[] = {2, 2, 2, 2};
  o.mcr.fixed = s;
  o.mcr.closure = 1;
  o.lambda_a = 1;
  assert (ita_ridge_mcr (closed, 2, 2, 2, &o, &r) == ITA_OK);
  /* On the simplex the one-dimensional objective for each row is 7*a^2 - 6*a + 5. */
  for (size_t i = 0; i < 2; ++i) {
    close_value (r->a->data[2 * i], 3. / 7., 1e-12);
    close_value (r->a->data[2 * i + 1], 4. / 7., 1e-12);
  }
  check_reconstruction (closed, r);
  ita_unmix_result_free (r);

  const double single[] = {3}, initial[] = {1};
  o = ita_ridge_mcr_options_default ();
  o.mcr.initial_s = initial;
  o.mcr.control.rel_tol = 1e-14;
  o.lambda_a = o.lambda_s = 1;
  assert (ita_ridge_mcr (single, 1, 1, 1, &o, &r) == ITA_OK);
  close_value (r->a->data[0], sqrt (2), 1e-7);
  close_value (r->s->data[0], sqrt (2), 1e-7);
  close_value (r->residual->data[0], 1, 1e-7);
  close_value (r->report.objective, 5, 1e-12);
  for (size_t z = 1; z < r->history_length; ++z) assert (r->history[z] <= r->history[z - 1] + 1e-12);
  check_reconstruction (single, r);
  ita_unmix_result_free (r);

  o.mcr.control = (ita_control){1, 0, 0};
  assert (ita_ridge_mcr (single, 1, 1, 1, &o, &r) == ITA_CONVERGENCE);
  assert (r->report.reason == ITA_STOP_LIMIT && r->history_length == 2);
  close_value (r->report.objective, r->history[1], 1e-12);
  check_reconstruction (single, r);
  ita_unmix_result_free (r);
  o.lambda_a = -1;
  assert (ita_ridge_mcr (single, 1, 1, 1, &o, &r) == ITA_INVALID && !r);
  o.lambda_a = o.lambda_s = 0;
  o.mcr.fixed_count = 2;
  o.mcr.fixed = duplicate;
  o.mcr.initial_s = NULL;
  assert (ita_ridge_mcr (x, 2, 2, 2, &o, &r) == ITA_RANK && !r);
}

int
main (void)
{
  fixed_fits ();
  mcr_fits ();
  ridge_mcr_fits ();
  puts ("unmix: analytic fixed fits, true FCLS, rank/limits, and classical and ridge MCR passed");
  return 0;
}
