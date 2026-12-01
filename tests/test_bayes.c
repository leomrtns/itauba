/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/bayes.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
moments (const double *x, size_t n, double *mean, double *variance)
{
  *mean = *variance = 0;
  for (size_t j = 0; j < n; ++j) *mean += x[j] / (double)n;
  for (size_t j = 0; j < n; ++j) *variance += (x[j] - *mean) * (x[j] - *mean) / (double)n;
}

static void
fixed_reference_posterior (double observation)
{
  /* p(a|y) is N(y-sigma²*rate,sigma²) truncated at zero for S=1. */
  double reference = 1, variance = .25, mean, sample_variance;
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *r = NULL;
  o.samples = 40000;
  o.chains = 2;
  o.warmup = 10;
  o.seed = 183;
  o.fixed_variance = variance;
  assert (ita_bayes_fit (&observation, 1, 1, 1, &reference, 1, NULL, &o, &r) == ITA_OK);
  double mu = observation - variance * o.rate_a, sd = sqrt (variance), alpha = -mu / sd;
  double phi = exp (-alpha * alpha / 2) / sqrt (2 * acos (-1.));
  double tail = .5 * erfc (alpha / sqrt (2.)), ratio = phi / tail;
  double expected_mean = mu + sd * ratio;
  double expected_variance = variance * (1 + alpha * ratio - ratio * ratio);
  moments (r->a, o.samples * o.chains, &mean, &sample_variance);
  assert (fabs (mean - expected_mean) < .007);
  assert (fabs (sample_variance - expected_variance) < .007);
  for (size_t j = 0; j < o.samples * o.chains; ++j) {
    assert (r->a[j] >= 0 && r->s[j] == 1 && r->noise_variance[j] == variance);
  }
  ita_chain_diagnostic d;
  assert (ita_bayes_diagnose (r->a, o.chains, o.samples, &d) == ITA_OK);
  assert (d.split_rhat > .99 && d.split_rhat < 1.01);
  assert (d.effective_sample_size > 10000 && d.monte_carlo_se > 0);
  ita_bayes_result_free (r);
}

static void
gaussian_baseline_posterior (void)
{
  /* With a zero reference, B has an exact Gaussian posterior independent of A. For p=3, constant direction has Q eigenvalue ridge;
     D2=(1,-2,1) is an eigenvector with eigenvalue ridge+6*lambda. */
  double x[] = {2, 2, 2}, ref[] = {0, 0, 0};
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *r = NULL;
  o.samples = 30000;
  o.chains = 2;
  o.warmup = 10;
  o.seed = 777;
  o.fixed_variance = .5;
  o.baseline_lambda = 2;
  o.baseline_ridge = .5;
  assert (ita_bayes_fit (x, 1, 3, 1, ref, 1, NULL, &o, &r) == ITA_OK);
  size_t count = o.samples * o.chains;
  double *constant = malloc (count * sizeof (double)), *curve = malloc (count * sizeof (double));
  assert (constant && curve);
  for (size_t j = 0; j < count; ++j) {
    constant[j] = (r->baseline[3 * j] + r->baseline[3 * j + 1] + r->baseline[3 * j + 2]) / 3;
    curve[j] = r->baseline[3 * j] - 2 * r->baseline[3 * j + 1] + r->baseline[3 * j + 2];
  }
  double mean, variance;
  moments (constant, count, &mean, &variance);
  assert (fabs (mean - 1.6) < .01);
  assert (fabs (variance - 1 / 7.5) < .006);
  moments (curve, count, &mean, &variance);
  assert (fabs (mean) < .015);
  assert (fabs (variance - 6 / 14.5) < .012);
  free (constant);
  free (curve);
  ita_bayes_result_free (r);
}

static void
inverse_gamma_posterior (void)
{
  /* Zero fixed references leave RSS=2, so IG(3,2) -> IG(4,3). Its exact posterior mean is 1 and variance .5. */
  double x[] = {1, -1}, ref[] = {0, 0}, mean, variance;
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *r = NULL;
  o.samples = 50000;
  o.chains = 2;
  o.warmup = 0;
  o.noise_shape = 3;
  o.noise_scale = 2;
  o.seed = 1234;
  assert (ita_bayes_fit (x, 1, 2, 1, ref, 1, NULL, &o, &r) == ITA_OK);
  moments (r->noise_variance, o.samples * o.chains, &mean, &variance);
  assert (fabs (mean - 1) < .02);
  assert (fabs (variance - .5) < .07);
  ita_bayes_result_free (r);
}

static void
free_factor_posterior (void)
{
  /* Independent tensor Gauss-Legendre quadrature (300x300, [0,30]^2) of exp(-(1-a*s)^2-a-s) gives Z=.5515972565772591,
     E[a]=E[s]=.9161901421720574, E[as]=.6148017667633809. 150 and 600 point calculations agree to 12 digits; exponential tails outside the
     square are below 1e-11 for these moments. */
  double x = 1, mean, variance;
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *r = NULL;
  o.samples = 80000;
  o.chains = 2;
  o.warmup = 2000;
  o.seed = 3123;
  o.fixed_variance = .5;
  assert (ita_bayes_fit (&x, 1, 1, 1, NULL, 0, NULL, &o, &r) == ITA_OK);
  moments (r->a, o.samples * o.chains, &mean, &variance);
  assert (fabs (mean - .9161901421720574) < .025);
  moments (r->s, o.samples * o.chains, &mean, &variance);
  assert (fabs (mean - .9161901421720574) < .025);
  for (size_t j = 0; j < o.samples * o.chains; ++j) r->a[j] *= r->s[j];
  moments (r->a, o.samples * o.chains, &mean, &variance);
  assert (fabs (mean - .6148017667633809) < .015);
  ita_bayes_result_free (r);
}

static void
controls_and_fixed_prefix (void)
{
  double x[] = {1, 2, 1, 2, 1, 2}, ref[] = {1, 0, 1}, initial[] = {1, 0, 1, 0, 1, 0};
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *r = NULL, *copy = NULL;
  o.samples = 20;
  o.warmup = 30;
  o.thin = 2;
  o.chains = 2;
  o.seed = 55;
  assert (ita_bayes_fit (x, 2, 3, 2, ref, 1, initial, &o, &r) == ITA_OK);
  assert (r->sweeps == 70 && !r->baseline);
  assert (ita_bayes_fit (x, 2, 3, 2, ref, 1, initial, &o, &copy) == ITA_OK);
  assert (memcmp (r->a, copy->a, 40 * 4 * sizeof (double)) == 0);
  assert (memcmp (r->s, copy->s, 40 * 6 * sizeof (double)) == 0);
  assert (r->a[0] != r->a[20 * 4]);
  for (size_t j = 0; j < 40; ++j) {
    assert (memcmp (r->s + 6 * j, ref, sizeof (ref)) == 0);
    assert (r->noise_variance[j] > 0);
  }
  ita_bayes_result_free (r);
  ita_bayes_result_free (copy);
  r = NULL;
  o.samples = SIZE_MAX;
  o.thin = 2;
  assert (ita_bayes_fit (x, 2, 3, 2, ref, 1, initial, &o, &r) == ITA_OVERFLOW && !r);
  o = ita_bayes_options_default ();
  o.baseline_lambda = 1;
  o.baseline_ridge = 0;
  assert (ita_bayes_fit (x, 2, 3, 2, ref, 1, initial, &o, &r) == ITA_INVALID && !r);
  o = ita_bayes_options_default ();
  o.samples = 0;
  assert (ita_bayes_fit (x, 2, 3, 2, ref, 1, initial, &o, &r) == ITA_INVALID && !r);
  assert (ita_bayes_fit (x, 0, 3, 2, ref, 1, initial, NULL, &r) == ITA_INVALID && !r);
  double constant[] = {1, 1, 1, 1, 1, 1, 1, 1};
  ita_chain_diagnostic d;
  assert (ita_bayes_diagnose (constant, 2, 4, &d) == ITA_NUMERIC);
  assert (isnan (d.split_rhat) && isnan (d.effective_sample_size));
}

static void
sampling_schedule (void)
{
  double x = 1, ref = 1;
  ita_bayes_options o = ita_bayes_options_default ();
  ita_bayes_result *full = NULL, *thinned = NULL;
  o.fixed_variance = .5;
  o.warmup = 0;
  o.samples = 35;
  o.chains = 2;
  assert (ita_bayes_fit (&x, 1, 1, 1, &ref, 1, NULL, &o, &full) == ITA_OK);
  o.warmup = 5;
  o.samples = 10;
  o.thin = 3;
  assert (ita_bayes_fit (&x, 1, 1, 1, &ref, 1, NULL, &o, &thinned) == ITA_OK);
  for (size_t chain = 0; chain < 2; ++chain)
    for (size_t draw = 0; draw < 10; ++draw)
      assert (thinned->a[chain * 10 + draw] == full->a[chain * 35 + 7 + 3 * draw]);
  ita_bayes_result_free (full);
  ita_bayes_result_free (thinned);
}

static void
diagnostic_behaviour (void)
{
  double values[8000];
  ita_rng rng;
  ita_rng_seed (&rng, 8012);
  for (size_t chain = 0; chain < 2; ++chain) {
    double state = ita_rng_normal (&rng);
    for (size_t j = 0; j < 4000; ++j) {
      state = .8 * state + .6 * ita_rng_normal (&rng);
      values[chain * 4000 + j] = state;
    }
  }
  ita_chain_diagnostic d;
  assert (ita_bayes_diagnose (values, 2, 4000, &d) == ITA_OK);
  assert (d.split_rhat < 1.05 && d.effective_sample_size > 350 && d.effective_sample_size < 2000);
  for (size_t j = 0; j < 200; ++j) { values[j] = .1 * sin ((double)j); values[200 + j] = 100 + .1 * cos ((double)j); }
  assert (ita_bayes_diagnose (values, 2, 200, &d) == ITA_OK);
  assert (d.split_rhat > 100 && d.effective_sample_size < 10);
}

int
main (void)
{
  fixed_reference_posterior (1);
  fixed_reference_posterior (-2);
  gaussian_baseline_posterior ();
  inverse_gamma_posterior ();
  free_factor_posterior ();
  controls_and_fixed_prefix ();
  sampling_schedule ();
  diagnostic_behaviour ();
  puts ("Bayesian posterior and control tests passed");
  return 0;
}
