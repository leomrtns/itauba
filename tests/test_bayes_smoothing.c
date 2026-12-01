/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/bayes_smoothing.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int
main (void)
{
  const double y[] = {2, -1, 0}, mu[] = {.5, -.5, 1};
  ita_bayes_smooth_options o = ita_bayes_smooth_default ();
  o.lambda = 0;
  o.ridge = 2;
  o.variance = .5;
  o.samples = 40000;
  o.chains = 2;
  o.warmup = 0;
  o.seed = 64;
  ita_bayes_smooth_result *r = NULL;
  assert (ita_bayes_smooth (y, 1, 3, NULL, mu, &o, &r) == ITA_OK);
  for (size_t j = 0; j < 3; ++j) {
    double mean = 0, var = 0, expected = (y[j] + mu[j]) / 2;
    for (size_t d = 0; d < 80000; ++d) {
      double value = r->draws[d * 3 + j];
      mean += value / 80000;
      var += (value - expected) * (value - expected) / 80000;
    }
    assert (fabs (mean - expected) < .008 && fabs (var - .25) < .006);
  }
  ita_bayes_smooth_free (r);
  /* With independent zero-mean Gaussian priors and observations0, the density is two half-Gaussians with different precision. Their
     integrals and first two moments are elementary; this checks the actual asymmetric posterior. */
  const double zero[] = {0, 0, 0};
  o.asymmetry = .1;
  o.ridge = .7;
  o.variance = .8;
  o.warmup = 10;
  o.seed = 81;
  assert (ita_bayes_smooth (zero, 1, 3, NULL, NULL, &o, &r) == ITA_OK);
  double left = o.ridge + 2 * o.asymmetry / o.variance, right = o.ridge + 2 * (1 - o.asymmetry) / o.variance;
  double norm = sqrt (acos (-1) / 2) * (1 / sqrt (left) + 1 / sqrt (right));
  double expected = (1 / right - 1 / left) / norm;
  double second = (pow (left, -1.5) + pow (right, -1.5)) / (pow (left, -.5) + pow (right, -.5));
  double mean = 0, moment = 0;
  for (size_t d = 0; d < 80000; ++d) {
    double value = r->draws[3 * d];
    mean += value / 80000;
    moment += value * value / 80000;
  }
  assert (fabs (mean - expected) < .012 && fabs (moment - second) < .02);
  ita_bayes_smooth_free (r);
  r = NULL;
  o.ridge = 0;
  assert (ita_bayes_smooth (zero, 1, 3, NULL, NULL, &o, &r) == ITA_INVALID && !r);
  puts ("Bayesian smoothing: exact Gaussian and two-piece posterior moments passed");
  return 0;
}
