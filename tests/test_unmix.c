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

static void
huber_mcr_fits (void)
{
  /* The outlier contributes a bounded derivative. Clean channels have total weight six. */
  const double fixed[] = {1, 1, 1, 1, 1, 1};
  const double x[] = {2, 2, 2, 30, NAN, INFINITY, NAN, NAN, NAN, NAN, NAN, NAN};
  const double weights[] = {1, 2, 3, 1, 1, 0};
  const unsigned char observed[] = {1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0};
  ita_huber_mcr_options o = ita_huber_mcr_options_default ();
  o.mcr.fixed_count = 1;
  o.mcr.fixed = fixed;
  o.mcr.control.rel_tol = 1e-14;
  o.weights = weights;
  o.observed = observed;
  ita_unmix_result *r = NULL;
  assert (ita_huber_mcr (x, 2, 6, 1, &o, &r) == ITA_OK);
  assert (!memcmp (r->s->data, fixed, sizeof (fixed)));
  close_value (r->a->data[0], 2 + 1. / 6., 2e-7);
  close_value (r->a->data[1], 0, 0);
  close_value (r->report.objective, 55 - 1. / 6., 1e-11);
  for (size_t z = 4; z < 12; ++z) assert (isnan (r->residual->data[z]));
  for (size_t z = 1; z < r->history_length; ++z) assert (r->history[z] <= r->history[z - 1] + 1e-12);
  ita_unmix_result_free (r);
  o.observed = NULL;
  assert (ita_huber_mcr (x, 2, 6, 1, &o, &r) == ITA_INVALID && !r);

  /* Closure fixes A=1. Two signed spikes perturb the free spectrum by bounded amounts. */
  const double mixtures[] = {.3, .8, 1.2, .3, .8, 1.2, .3, -20, 1.2, .3, .8, 30, .3, .8, 1.2};
  const double initial[] = {.4, 1, 1};
  o = ita_huber_mcr_options_default ();
  o.mcr.initial_s = initial;
  o.mcr.closure = 1;
  o.mcr.control.rel_tol = 1e-14;
  o.delta = .1;
  assert (ita_huber_mcr (mixtures, 5, 3, 1, &o, &r) == ITA_OK);
  close_value (r->s->data[0], .3, 1e-10);
  close_value (r->s->data[1], .8 - .025, 2e-7);
  close_value (r->s->data[2], 1.2 + .025, 2e-7);
  for (size_t i = 0; i < 5; ++i) close_value (r->a->data[i], 1, 0);
  check_reconstruction (mixtures, r);
  ita_unmix_result_free (r);

  const double omitted[] = {1, 0, 1};
  o.weights = omitted;
  assert (ita_huber_mcr (mixtures, 5, 3, 1, &o, &r) == ITA_OK);
  close_value (r->s->data[1], initial[1], 0);
  assert (isnan (r->residual->data[1]));
  ita_unmix_result_free (r);
  const unsigned char none[15] = {0};
  o.observed = none;
  assert (ita_huber_mcr (mixtures, 5, 3, 1, &o, &r) == ITA_RANK && !r);
  o.delta = 0;
  assert (ita_huber_mcr (mixtures, 5, 3, 1, &o, &r) == ITA_INVALID && !r);

  const double known[] = {1, 0, 1, 0, 1, 1}, single[] = {.25, .75, 1}, rank_one[] = {1, 0, 0};
  o = ita_huber_mcr_options_default ();
  o.mcr.fixed_count = 2;
  o.mcr.fixed = known;
  o.mcr.closure = 1;
  assert (ita_huber_mcr (single, 1, 3, 2, &o, &r) == ITA_OK);
  close_value (r->a->data[0], .25, 1e-12);
  close_value (r->a->data[1], .75, 1e-12);
  ita_unmix_result_free (r);
  o.weights = rank_one;
  assert (ita_huber_mcr (single, 1, 3, 2, &o, &r) == ITA_RANK && !r);
}

static void
smooth_mcr_fits (void)
{
  const double x[] = {1, -.05, 1, 1, -.05, 1, 1, -.05, 1};
  const double initial[] = {.5, .5, .5};
  ita_smooth_mcr_options o = ita_smooth_mcr_options_default ();
  o.mcr.initial_s = initial;
  o.mcr.closure = 1;
  o.mcr.inner.rel_tol = 1e-15;
  o.smoothness = 2;
  o.lambda_a = .1;
  o.lambda_s = .2;
  ita_unmix_result *r = NULL;
  assert (ita_smooth_mcr (x, 3, 3, 1, &o, &r) == ITA_OK);
  /* With A=1, invert (3+lambda_s)I + smoothness*d*d' for d=[1,-2,1]. */
  const double d[] = {1, -2, 1};
  double affine_error = 0, raw_error = 0, objective = 3 * o.lambda_a, curvature = 0;
  for (size_t j = 0; j < 3; ++j) {
    double expected = (3. / 3.2) * (x[j] - d[j] * 2 * 2.1 / (3.2 + 12));
    double value = r->s->data[j];
    close_value (value, expected, 1e-7);
    close_value (r->a->data[j], 1, 0);
    curvature += d[j] * value;
    objective += 3 * (x[j] - value) * (x[j] - value) + o.lambda_s * value * value;
    affine_error += (value - .65) * (value - .65);
    raw_error += (x[j] - .65) * (x[j] - .65);
  }
  assert (affine_error < .1 * raw_error);
  objective += o.smoothness * curvature * curvature;
  close_value (r->report.objective, objective, 1e-13);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);

  o.mcr.inner = (ita_control){1, 0, 0};
  assert (ita_smooth_mcr (x, 3, 3, 1, &o, &r) == ITA_CONVERGENCE);
  assert (r->history_length == 1 && !memcmp (r->s->data, initial, sizeof (initial)));
  assert (r->report.reason == ITA_STOP_LIMIT && r->inner_report.iterations == 1);
  check_reconstruction (x, r);
  ita_unmix_result_free (r);
  o.lambda_s = 0;
  assert (ita_smooth_mcr (x, 3, 3, 1, &o, &r) == ITA_INVALID && !r);

  /* A fixed spectrum is unaffected by smoothness even when it has sharp curvature. */
  const double known[] = {1, 0, 1, 0, 1, 1}, single[] = {.25, .75, 1};
  o.mcr.initial_s = NULL;
  o.mcr.fixed_count = 2;
  o.mcr.fixed = known;
  o.lambda_a = 0;
  assert (ita_smooth_mcr (single, 1, 3, 2, &o, &r) == ITA_OK);
  assert (r->report.reason == ITA_STOP_DIRECT && !memcmp (r->s->data, known, sizeof (known)));
  close_value (r->a->data[0], .25, 1e-12);
  close_value (r->a->data[1], .75, 1e-12);
  ita_unmix_result_free (r);
}

static double
recovery_error (const double *x, const double *clean, const ita_unmix_result *r)
{
  double error = 0;
  for (size_t z = 0; z < r->residual->rows * r->residual->cols; ++z) {
    double delta = x[z] - r->residual->data[z] - clean[z];
    error += delta * delta;
  }
  return error;
}

static void
partially_fixed_recovery (void)
{
  enum { n = 10, p = 15, k = 2 };
  double s[k * p], initial[k * p], x[n * p], clean[n * p];
  for (size_t j = 0; j < p; ++j) {
    s[j] = .1 + .9 * exp (-pow ((j - 3.) / 2.5, 2));
    s[p + j] = .1 + .9 * exp (-pow ((j - 10.) / 3, 2));
  }
  for (size_t z = 0; z < k * p; ++z) initial[z] = s[z] + .02 * cos (1.7 * z);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      double a = (double)i / (n - 1);
      clean[i * p + j] = a * s[j] + (1 - a) * s[p + j];
      x[i * p + j] = clean[i * p + j] + .13 * cos ((double)(i + 1) * (j + 1));
    }
  ita_smooth_mcr_options smooth = ita_smooth_mcr_options_default ();
  smooth.mcr.closure = 1;
  smooth.mcr.fixed_count = 1;
  smooth.mcr.fixed = s;
  smooth.mcr.initial_s = initial;
  smooth.lambda_a = smooth.lambda_s = .01;
  smooth.smoothness = 0;
  ita_unmix_result *r = NULL;
  assert (ita_smooth_mcr (x, n, p, k, &smooth, &r) == ITA_OK);
  double unsmoothed = recovery_error (x, clean, r);
  ita_unmix_result_free (r);
  smooth.smoothness = .6;
  assert (ita_smooth_mcr (x, n, p, k, &smooth, &r) == ITA_OK);
  assert (!memcmp (r->s->data, s, p * sizeof (double)));
  assert (recovery_error (x, clean, r) < .95 * unsmoothed);
  ita_unmix_result_free (r);

  x[2 * p + 3] += 5;
  x[6 * p + 9] -= 7;
  ita_huber_mcr_options huber = ita_huber_mcr_options_default ();
  huber.mcr = smooth.mcr;
  huber.delta = 1e9;
  assert (ita_huber_mcr (x, n, p, k, &huber, &r) == ITA_OK);
  double quadratic = recovery_error (x, clean, r);
  ita_unmix_result_free (r);
  huber.delta = .08;
  assert (ita_huber_mcr (x, n, p, k, &huber, &r) == ITA_OK);
  assert (!memcmp (r->s->data, s, p * sizeof (double)));
  assert (recovery_error (x, clean, r) < .1 * quadratic);
  ita_unmix_result_free (r);
}

int
main (void)
{
  fixed_fits ();
  mcr_fits ();
  ridge_mcr_fits ();
  huber_mcr_fits ();
  smooth_mcr_fits ();
  partially_fixed_recovery ();
  puts ("unmix: fixed fits, classical, ridge, Huber and smooth MCR passed");
  return 0;
}
