/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/bayes_extended.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
moments (const double *x, size_t size, double *mean, double *variance)
{
  *mean = *variance = 0;
  for (size_t j = 0; j < size; ++j) *mean += x[j] / (double)size;
  for (size_t j = 0; j < size; ++j) *variance += (x[j] - *mean) * (x[j] - *mean) / (double)size;
}

static ita_bayes_extended_options
test_options (size_t samples)
{
  ita_bayes_extended_options o = ita_bayes_extended_options_default ();
  o.sampler.samples = samples;
  o.sampler.chains = 2;
  o.sampler.warmup = 1000;
  o.sampler.seed = 123;
  o.sampler.fixed_variance = .5;
  return o;
}

static void
uncertain_reference (void)
{
  /* y=3, known a=2, reference prior N(1,.25), noise variance .5: posterior reference N(4/3,1/12), independently calculated conjugacy. */
  double x = 3, reference = 1, known_a = 2, mean, variance;
  ita_bayes_extended_options o = test_options (30000);
  ita_bayes_extended_result *r = NULL;
  ita_matrix *reconstruction = NULL, *predictive = NULL, *copy = NULL;
  o.reference_variance = .25;
  assert (ita_bayes_extended_fit (&x, 1, 1, 1, NULL, 1, &reference, 0, &known_a, &o, &r) == ITA_OK);
  size_t count = r->samples * r->chains;
  moments (r->global_signals, count, &mean, &variance);
  assert (fabs (mean - 4. / 3) < .008 && fabs (variance - 1. / 12) < .004);
  assert (!r->precision && !r->baseline && r->groups == 1);
  for (size_t j = 0; j < count; ++j) {
    assert (r->a[j] == known_a);
    assert (r->global_signals[j] == r->group_signals[j]);
  }
  assert (ita_bayes_extended_predict (r, 0, 112, &reconstruction) == ITA_OK);
  assert (reconstruction->rows == count && reconstruction->cols == 1);
  for (size_t j = 0; j < count; ++j) assert (reconstruction->data[j] == 2 * r->global_signals[j]);
  moments (reconstruction->data, count, &mean, &variance);
  assert (fabs (variance - 1. / 3) < .016);
  assert (ita_bayes_extended_predict (r, 1, 112, &predictive) == ITA_OK);
  assert (ita_bayes_extended_predict (r, 1, 112, &copy) == ITA_OK);
  assert (!memcmp (predictive->data, copy->data, count * sizeof (double)));
  moments (predictive->data, count, &mean, &variance);
  assert (fabs (mean - 8. / 3) < .02 && fabs (variance - 5. / 6) < .03);
  ita_matrix_free (reconstruction);
  ita_matrix_free (predictive);
  ita_matrix_free (copy);
  ita_bayes_extended_result_free (r);
}

static void
hierarchical_reference (void)
{
  /* Known A=(1,2), two acquisitions, y=(1.5,1), v=.5. M~N(1,4), S_g~N(M,.25), so theta=(M,S0,S1) has posterior precision
     [[8.25,-4,-4],[-4,6,0],[-4,0,12]], numerator(.25,3,4). Inverting this independent 3x3 Gaussian gives these means/covariances. */
  double x[] = {1.5, 1}, reference = 1, a[] = {1, 2};
  size_t groups[] = {0, 1};
  const double expected_mean[] = {.8431372549019608, 1.062091503267974, .6143790849673203};
  const double expected_covariance[] = {.2352941176470588, .1568627450980392, .0784313725490196,
                                        .1568627450980392, .2712418300653595, .0522875816993464,
                                        .0784313725490196, .0522875816993464, .1094771241830065};
  ita_bayes_extended_options o = test_options (50000);
  ita_bayes_extended_result *r = NULL;
  o.reference_variance = 4;
  o.group_variance = .25;
  assert (ita_bayes_extended_fit (x, 2, 1, 1, groups, 2, &reference, 0, a, &o, &r) == ITA_OK);
  double means[3] = {0, 0, 0}, covariance[9] = {0};
  size_t count = r->samples * r->chains;
  for (size_t j = 0; j < count; ++j) {
    double values[] = {r->global_signals[j], r->group_signals[2 * j], r->group_signals[2 * j + 1]};
    for (size_t q = 0; q < 3; ++q) means[q] += values[q] / (double)count;
  }
  for (size_t j = 0; j < count; ++j) {
    double values[] = {r->global_signals[j], r->group_signals[2 * j], r->group_signals[2 * j + 1]};
    for (size_t q = 0; q < 3; ++q)
      for (size_t t = 0; t < 3; ++t)
        covariance[3 * q + t] += (values[q] - means[q]) * (values[t] - means[t]) / (double)count;
  }
  for (size_t q = 0; q < 3; ++q) assert (fabs (means[q] - expected_mean[q]) < .015);
  for (size_t q = 0; q < 9; ++q) assert (fabs (covariance[q] - expected_covariance[q]) < .012);
  ita_bayes_extended_result_free (r);
}

static void
latent_precision (void)
{
  /* Known predictions (2,2,2), y=(2,2,20), df=4,v=1.
     omega_j|y ~Gamma(2.5, rate=(4+residual²)/2) independently. */
  double x[] = {2, 2, 20}, reference = 2, a[] = {1, 1, 1};
  ita_bayes_extended_options o = test_options (30000);
  ita_bayes_extended_result *r = NULL;
  o.sampler.fixed_variance = 1;
  o.student_df = 4;
  assert (ita_bayes_extended_fit (x, 3, 1, 1, NULL, 1, &reference, 1, a, &o, &r) == ITA_OK);
  double mean[3] = {0}, variance[3] = {0};
  size_t count = r->samples * r->chains;
  for (size_t d = 0; d < count; ++d)
    for (size_t j = 0; j < 3; ++j) mean[j] += r->precision[3 * d + j] / (double)count;
  for (size_t d = 0; d < count; ++d)
    for (size_t j = 0; j < 3; ++j)
      variance[j] += (r->precision[3 * d + j] - mean[j]) * (r->precision[3 * d + j] - mean[j]) / (double)count;
  assert (fabs (mean[0] - 1.25) < .02 && fabs (variance[0] - .625) < .04);
  assert (fabs (mean[2] - 2.5 / 164) < .0003 && fabs (variance[2] - 2.5 / (164 * 164)) < .000007);
  ita_bayes_extended_result_free (r);
}

static void
robust_reference (void)
{
  double x[] = {1, 1.1, .9, 1, 1.05, 20}, reference = 1, a[] = {1, 1, 1, 1, 1, 1};
  ita_bayes_extended_options o = test_options (20000);
  ita_bayes_extended_result *gaussian = NULL, *robust = NULL;
  double mean, variance;
  o.reference_variance = 100;
  o.sampler.fixed_variance = .04;
  assert (ita_bayes_extended_fit (x, 6, 1, 1, NULL, 1, &reference, 0, a, &o, &gaussian) == ITA_OK);
  o.student_df = 4;
  assert (ita_bayes_extended_fit (x, 6, 1, 1, NULL, 1, &reference, 0, a, &o, &robust) == ITA_OK);
  moments (gaussian->global_signals, 40000, &mean, &variance);
  assert (mean > 4);
  moments (robust->global_signals, 40000, &mean, &variance);
  assert (mean > .95 && mean < 1.15);
  double regular = 0, outlier = 0;
  for (size_t d = 0; d < 40000; ++d) {
    regular += robust->precision[6 * d] / 40000;
    outlier += robust->precision[6 * d + 5] / 40000;
  }
  assert (regular > .5 && outlier < .002);
  ita_bayes_extended_result_free (gaussian);
  ita_bayes_extended_result_free (robust);
}

static void
robust_baseline (void)
{
  /* n=p=k=1, fixed A=0, B~N(0,1), y=1.5, t4 scale .5. Independent adaptive quadrature of exp(-b²/2)*(1+(1.5-b)²)^-2.5 gives normalising
     constant .4937587064405347, mean1.0874020406042948, variance .328111628310617. This checks weighted joint baseline updates. */
  double x = 1.5, reference = 0, a = 0, mean, variance;
  ita_bayes_extended_options o = test_options (40000);
  ita_bayes_extended_result *r = NULL;
  o.sampler.fixed_variance = .25;
  o.student_df = 4;
  o.sampler.baseline_lambda = 1;
  o.sampler.baseline_ridge = 1;
  assert (ita_bayes_extended_fit (&x, 1, 1, 1, NULL, 1, &reference, 1, &a, &o, &r) == ITA_OK);
  moments (r->baseline, 80000, &mean, &variance);
  assert (fabs (mean - 1.0874020406042948) < .018 && fabs (variance - .328111628310617) < .02);
  ita_bayes_extended_result_free (r);
}

static void
student_prediction (void)
{
  /* Training residual is extreme, but a NEW replicated observation must draw fresh prior mixture precision rather than recycling its tiny
     posterior w. t8 scale² .5 has variance 8/(8-2)*.5=2/3. */
  double x = 20, ref = 0, a = 1, mean, variance;
  ita_bayes_extended_options o = test_options (30000);
  ita_bayes_extended_result *r = NULL;
  ita_matrix *prediction = NULL;
  o.student_df = 8;
  assert (ita_bayes_extended_fit (&x, 1, 1, 1, NULL, 1, &ref, 1, &a, &o, &r) == ITA_OK);
  assert (ita_bayes_extended_predict (r, 1, 755, &prediction) == ITA_OK);
  moments (prediction->data, 60000, &mean, &variance);
  assert (fabs (mean) < .025 && fabs (variance - 2. / 3) < .04);
  ita_matrix_free (prediction);
  ita_bayes_extended_result_free (r);
}

static void
signed_reference_and_noise (void)
{
  double x = -1, ref = -1, mean, variance;
  ita_bayes_extended_options o = test_options (20000);
  ita_bayes_extended_result *r = NULL;
  o.sampler.fixed_variance = .25;
  assert (ita_bayes_extended_fit (&x, 1, 1, 1, NULL, 1, &ref, 1, NULL, &o, &r) == ITA_OK);
  moments (r->a, 40000, &mean, &variance);
  double phi = exp (-1.5 * 1.5 / 2) / sqrt (2 * acos (-1.));
  double expected = .75 + .5 * phi / (.5 * erfc (-1.5 / sqrt (2.)));
  assert (fabs (mean - expected) < .012);
  ita_bayes_extended_result_free (r);
  r = NULL;
  double values[] = {1, -1}, reference = 0, a[] = {1, 1};
  o.sampler.fixed_variance = 0;
  o.sampler.noise_shape = 3;
  o.sampler.noise_scale = 2;
  o.sampler.samples = 40000;
  assert (ita_bayes_extended_fit (values, 2, 1, 1, NULL, 1, &reference, 1, a, &o, &r) == ITA_OK);
  moments (r->noise_variance, 80000, &mean, &variance);
  assert (fabs (mean - 1) < .02 && fabs (variance - .5) < .07);
  ita_bayes_extended_result_free (r);
}

static void
ownership_and_validation (void)
{
  double x[] = {1, 2, 3, 2, 1, 0}, reference[] = {-1, 0, 1, 0, 2, 0};
  size_t groups[] = {1, 0};
  double original_x[6], original_reference[6];
  size_t original_groups[2];
  memcpy (original_x, x, sizeof (x));
  memcpy (original_reference, reference, sizeof (reference));
  memcpy (original_groups, groups, sizeof (groups));
  ita_bayes_extended_options o = test_options (30);
  ita_bayes_extended_result *r = NULL, *copy = NULL;
  o.sampler.warmup = 50;
  o.sampler.thin = 2;
  o.sampler.fixed_variance = 0;
  o.group_variance = .2;
  o.reference_variance = .3;
  o.student_df = 5;
  o.sampler.baseline_lambda = 2;
  o.sampler.baseline_ridge = .5;
  assert (ita_bayes_extended_fit (x, 2, 3, 2, groups, 2, reference, 1, NULL, &o, &r) == ITA_OK);
  assert (ita_bayes_extended_fit (x, 2, 3, 2, groups, 2, reference, 1, NULL, &o, &copy) == ITA_OK);
  assert (!memcmp (x, original_x, sizeof (x)) && !memcmp (reference, original_reference, sizeof (reference)));
  assert (!memcmp (groups, original_groups, sizeof (groups)));
  assert (r->group_ids != groups && r->group_ids[0] == 1 && r->sweeps == 110);
  assert (!memcmp (r->a, copy->a, 60 * 4 * sizeof (double)));
  assert (!memcmp (r->group_signals, copy->group_signals, 60 * 12 * sizeof (double)));
  for (size_t d = 0; d < 60; ++d) {
    assert (!memcmp (r->global_signals + d * 6, reference, 3 * sizeof (double)));
    for (size_t g = 0; g < 2; ++g) assert (!memcmp (r->group_signals + d * 12 + g * 6, reference, 3 * sizeof (double)));
  }
  ita_bayes_extended_result_free (r);
  ita_bayes_extended_result_free (copy);
  r = NULL;
  size_t wrong_groups[] = {0, 2}, missing_group[] = {0, 0};
  assert (ita_bayes_extended_fit (x, 2, 3, 2, wrong_groups, 2, reference, 1, NULL, &o, &r) == ITA_INVALID && !r);
  assert (ita_bayes_extended_fit (x, 2, 3, 2, missing_group, 2, reference, 1, NULL, &o, &r) == ITA_INVALID && !r);
  assert (ita_bayes_extended_fit (x, 2, 3, 2, NULL, 2, reference, 1, NULL, &o, &r) == ITA_INVALID && !r);
  o.reference_variance = -.1;
  assert (ita_bayes_extended_fit (x, 2, 3, 2, groups, 2, reference, 1, NULL, &o, &r) == ITA_INVALID && !r);
  o = test_options (SIZE_MAX);
  o.sampler.thin = 2;
  assert (ita_bayes_extended_fit (x, 2, 3, 2, groups, 2, reference, 1, NULL, &o, &r) == ITA_OVERFLOW && !r);
  assert (ita_bayes_extended_predict (NULL, 0, 1, NULL) == ITA_INVALID);
}

int
main (void)
{
  uncertain_reference ();
  hierarchical_reference ();
  latent_precision ();
  robust_reference ();
  robust_baseline ();
  student_prediction ();
  signed_reference_and_noise ();
  ownership_and_validation ();
  puts ("Bayesian uncertainty, hierarchy, robustness and propagation tests passed");
  return 0;
}
