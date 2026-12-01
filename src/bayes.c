/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   Gibbs updates derived directly from the likelihood and priors in docs/bayesian.md. */
/*! \file bayes.c
    \brief Exponential-factor/Gaussian-likelihood Gibbs updates and scalar chain diagnostics; see
   bayes.h.
 */
#include "itauba/bayes.h"
#include "internal.h"

/* Construct the nonnegative Gaussian-factor sampler controls. */
ita_bayes_options
ita_bayes_options_default (void)
{
  ita_bayes_options options = {1000, 1000, 1, 4, 1, 1., 1., 2., 1., 0., 0., 1e-3};
  return options;
}

/* Destroy every retained draw of a nonnegative factor sampler. */
void
ita_bayes_result_free (ita_bayes_result *result)
{
  if (result) {
    free (result->a);
    free (result->s);
    free (result->baseline);
    free (result->noise_variance);
    free (result);
  }
}

/* Lower Cholesky factor of Q+I/variance in diagonal and two subdiagonals.
   z_i and rhs_i are caller storage; factorisation is O(p), not dense O(p^3).
   Factor the proper prior plus observation precision using the two-subdiagonal structure. */
static ita_status
baseline_factor (size_t p, double lambda, double ridge, double variance, double *diagonal,
                 double *first, double *second)
{
  if (!(variance > 0) || !isfinite (variance))
    return ITA_NUMERIC;
  for (size_t j = 0; j < p; ++j) {
    diagonal[j] = ridge + 1 / variance;
    first[j] = second[j] = 0;
  }
  for (size_t j = 0; j + 2 < p; ++j) {
    diagonal[j] += lambda;
    diagonal[j + 1] += 4 * lambda;
    diagonal[j + 2] += lambda;
    first[j + 1] -= 2 * lambda;
    first[j + 2] -= 2 * lambda;
    second[j + 2] += lambda;
  }
  for (size_t j = 0; j < p; ++j) {
    double value = diagonal[j];
    if (j > 1)
      second[j] /= diagonal[j - 2];
    if (j) {
      if (j > 1)
        first[j] -= second[j] * first[j - 1];
      first[j] /= diagonal[j - 1];
      value -= first[j] * first[j];
    }
    if (j > 1)
      value -= second[j] * second[j];
    if (!(value > 0) || !isfinite (value))
      return ITA_NUMERIC;
    diagonal[j] = sqrt (value);
  }
  return ITA_OK;
}

/* Solve for a conditional baseline location and add triangularly transformed normal noise. */
static void
baseline_draw (ita_rng *rng, const double *residual, size_t p, double variance,
               const double *diagonal, const double *first, const double *second, double *work,
               double *draw)
{
  /* L*z=r/variance; L' * mean=z; L' * noise=standard normals.
     Combine z+normal before the back solve to obtain mean+L'^-1 normal. */
  for (size_t j = 0; j < p; ++j) {
    double value = residual[j] / variance;
    if (j)
      value -= first[j] * work[j - 1];
    if (j > 1)
      value -= second[j] * work[j - 2];
    work[j] = value / diagonal[j];
  }
  for (size_t j = p; j-- > 0;) {
    double value = work[j] + ita_rng_normal (rng);
    if (j + 1 < p)
      value -= first[j + 1] * draw[j + 1];
    if (j + 2 < p)
      value -= second[j + 2] * draw[j + 2];
    draw[j] = value / diagonal[j];
  }
}

/* Draw the nonnegative exponential-prior conditional; zero predictor energy leaves the prior
 * unchanged. */
static ita_status
positive_draw (ita_rng *rng, double h, double g, double variance, double rate, double *out)
{
  double draw;
  if (h == 0)
    draw = -log (ita_rng_uniform (rng)) / rate;
  else {
    if (!(h > 0) || !isfinite (h) || !isfinite (g))
      return ITA_NUMERIC;
    draw = ita_rng_trunc_normal (rng, (g - variance * rate) / h, sqrt (variance / h));
  }
  if (!isfinite (draw) || draw < 0)
    return ITA_NUMERIC;
  *out = draw;
  return ITA_OK;
}

/* Check a finite strictly positive hyperparameter or computed variance. */
static int
positive (double x)
{
  return isfinite (x) && x > 0;
}

/* Sample nonnegative factors and optional signed baselines from their posterior.
   Validate/allocate once, initialise local chains, then update factors, baseline and noise in
   complete Gibbs sweeps. Retain only scheduled complete draws; all failure paths unwind at done. */
ita_status
ita_bayes_fit (const double *x, size_t n, size_t p, size_t k, const double *references,
               size_t fixed_count, const double *initial_s, const ita_bayes_options *options,
               ita_bayes_result **out)
{
  ita_bayes_options defaults = ita_bayes_options_default ();
  const ita_bayes_options *o = options ? options : &defaults;
  ita_bayes_result *result = NULL;
  double *a = NULL, *s = NULL, *b = NULL, *residual = NULL, *work = NULL;
  double *diagonal = NULL, *first = NULL, *second = NULL;
  ita_rng seed_rng;
  size_t draws, na, ns, nx, sweeps;
  ita_status status = ITA_ALLOC;
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !k || fixed_count > k ||
      (fixed_count && !ita_valid (references, fixed_count, p)) ||
      (initial_s && !ita_valid (initial_s, k, p)) || !o->samples || !o->thin || !o->chains ||
      !positive (o->rate_a) || !positive (o->rate_s) || !positive (o->noise_shape) ||
      !positive (o->noise_scale) || !isfinite (o->fixed_variance) || o->fixed_variance < 0 ||
      !isfinite (o->baseline_lambda) || o->baseline_lambda < 0 ||
      (o->baseline_lambda > 0 && !positive (o->baseline_ridge)))
    return ITA_INVALID;
  if (!ita_product (n, k, sizeof (double)) || !ita_product (k, p, sizeof (double)) ||
      !ita_product (o->chains, o->samples, sizeof (double)) ||
      o->samples > (SIZE_MAX - o->warmup) / o->thin)
    return ITA_OVERFLOW;
  nx = n * p;
  na = n * k;
  ns = k * p;
  draws = o->chains * o->samples;
  sweeps = o->warmup + o->samples * o->thin;
  if (!ita_product (draws, na, sizeof (double)) || !ita_product (draws, ns, sizeof (double)) ||
      (o->baseline_lambda > 0 && !ita_product (draws, nx, sizeof (double))))
    return ITA_OVERFLOW;
  for (size_t j = 0; j < fixed_count * p; ++j)
    if (references[j] < 0)
      return ITA_INVALID;
  if (initial_s)
    for (size_t j = 0; j < ns; ++j)
      if (initial_s[j] < 0)
        return ITA_INVALID;
  result = calloc (1, sizeof (*result));
  if (!result)
    goto done;
  result->observations = n;
  result->variables = p;
  result->components = k;
  result->samples = o->samples;
  result->chains = o->chains;
  result->sweeps = sweeps;
  result->a = malloc (draws * na * sizeof (double));
  result->s = malloc (draws * ns * sizeof (double));
  result->noise_variance = malloc (draws * sizeof (double));
  a = malloc (na * sizeof (double));
  s = malloc (ns * sizeof (double));
  residual = malloc (nx * sizeof (double));
  if (!result->a || !result->s || !result->noise_variance || !a || !s || !residual)
    goto done;
  if (o->baseline_lambda > 0) {
    result->baseline = malloc (draws * nx * sizeof (double));
    b = calloc (nx, sizeof (double));
    work = malloc (p * sizeof (double));
    diagonal = malloc (p * sizeof (double));
    first = malloc (p * sizeof (double));
    second = malloc (p * sizeof (double));
    if (!result->baseline || !b || !work || !diagonal || !first || !second)
      goto done;
  }
  ita_rng_seed (&seed_rng, o->seed);
  for (size_t chain = 0; chain < o->chains; ++chain) {
    ita_rng rng;
    double variance =
        o->fixed_variance > 0 ? o->fixed_variance : o->noise_scale / (o->noise_shape + 1);
    /* Hash through master-generator outputs instead of spacing seeds by its
       additive increment, which would create overlapping adjacent streams. */
    uint64_t seed_high = (uint64_t)(ita_rng_uniform (&seed_rng) * 4294967296.);
    uint64_t seed_low = (uint64_t)(ita_rng_uniform (&seed_rng) * 4294967296.);
    ita_rng_seed (&rng, (seed_high << 32) | seed_low);
    for (size_t j = 0; j < na; ++j)
      a[j] = -log (ita_rng_uniform (&rng)) / o->rate_a;
    for (size_t j = 0; j < ns; ++j)
      s[j] = j < fixed_count * p ? references[j]
             : initial_s         ? initial_s[j]
                                 : -log (ita_rng_uniform (&rng)) / o->rate_s;
    if (b)
      memset (b, 0, nx * sizeof (double));
    for (size_t sweep = 0; sweep < sweeps; ++sweep) {
      /* Recompute residual once per sweep to avoid accumulating roundoff. */
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) {
          double value = x[i * p + j] - (b ? b[i * p + j] : 0);
          for (size_t r = 0; r < k; ++r)
            value -= a[i * k + r] * s[r * p + j];
          residual[i * p + j] = value;
        }
      for (size_t i = 0; i < n; ++i)
        for (size_t r = 0; r < k; ++r) {
          double old = a[i * k + r], h = 0, g = 0;
          for (size_t j = 0; j < p; ++j) {
            double sj = s[r * p + j];
            h += sj * sj;
            g += sj * (residual[i * p + j] + old * sj);
          }
          status = positive_draw (&rng, h, g, variance, o->rate_a, a + i * k + r);
          if (status != ITA_OK)
            goto done;
          for (size_t j = 0; j < p; ++j)
            residual[i * p + j] += (old - a[i * k + r]) * s[r * p + j];
        }
      for (size_t r = fixed_count; r < k; ++r)
        for (size_t j = 0; j < p; ++j) {
          double old = s[r * p + j], h = 0, g = 0;
          for (size_t i = 0; i < n; ++i) {
            double ai = a[i * k + r];
            h += ai * ai;
            g += ai * (residual[i * p + j] + ai * old);
          }
          status = positive_draw (&rng, h, g, variance, o->rate_s, s + r * p + j);
          if (status != ITA_OK)
            goto done;
          for (size_t i = 0; i < n; ++i)
            residual[i * p + j] += a[i * k + r] * (old - s[r * p + j]);
        }
      if (b) {
        status = baseline_factor (p, o->baseline_lambda, o->baseline_ridge, variance, diagonal,
                                  first, second);
        if (status != ITA_OK)
          goto done;
        for (size_t i = 0; i < n; ++i) {
          for (size_t j = 0; j < p; ++j)
            residual[i * p + j] += b[i * p + j];
          baseline_draw (&rng, residual + i * p, p, variance, diagonal, first, second, work,
                         b + i * p);
          for (size_t j = 0; j < p; ++j)
            residual[i * p + j] -= b[i * p + j];
        }
      }
      if (o->fixed_variance == 0) {
        double rss = ita_dot (residual, residual, nx);
        double gamma = ita_rng_gamma (&rng, o->noise_shape + (double)nx / 2);
        variance = (o->noise_scale + rss / 2) / gamma;
      }
      if (!positive (variance) || !ita_valid (residual, n, p) || (b && !ita_valid (b, n, p))) {
        status = ITA_NUMERIC;
        goto done;
      }
      if (sweep >= o->warmup && (sweep - o->warmup + 1) % o->thin == 0) {
        size_t sample = (sweep - o->warmup + 1) / o->thin - 1;
        size_t offset = chain * o->samples + sample;
        memcpy (result->a + offset * na, a, na * sizeof (double));
        memcpy (result->s + offset * ns, s, ns * sizeof (double));
        if (b)
          memcpy (result->baseline + offset * nx, b, nx * sizeof (double));
        result->noise_variance[offset] = variance;
      }
    }
  }
  *out = result;
  result = NULL;
  status = ITA_OK;
done:
  ita_bayes_result_free (result);
  free (a);
  free (s);
  free (b);
  free (residual);
  free (work);
  free (diagonal);
  free (first);
  free (second);
  return status;
}

/* Access a half-chain while omitting the central draw of odd-length chains. */
static double
split_value (const double *x, size_t samples, size_t split, size_t index)
{
  size_t length = samples / 2, chain = split / 2;
  return x[chain * samples + (split % 2 ? samples - length : 0) + index];
}

/* Estimate ordinary split Rhat, ESS and Monte Carlo error for one scalar. */
ita_status
ita_bayes_diagnose (const double *values, size_t chains, size_t samples, ita_chain_diagnostic *out)
{
  double *means = NULL, *variances = NULL, mean = 0, within = 0, between = 0, total, pairs = 0;
  size_t count, length = samples / 2, used;
  ita_chain_diagnostic diagnostic = {0, 0, NAN, NAN, NAN, 0};
  if (!out || chains < 2 || samples < 4 || !ita_valid (values, chains, samples))
    return ITA_INVALID;
  if (chains > SIZE_MAX / 2 || !ita_product (2 * chains, length, sizeof (double)))
    return ITA_OVERFLOW;
  count = chains * 2;
  used = count * length;
  means = calloc (count, sizeof (double));
  variances = calloc (count, sizeof (double));
  if (!means || !variances) {
    free (means);
    free (variances);
    return ITA_ALLOC;
  }
  for (size_t c = 0; c < count; ++c) {
    for (size_t j = 0; j < length; ++j)
      means[c] += split_value (values, samples, c, j) / (double)length;
    mean += means[c] / (double)count;
    for (size_t j = 0; j < length; ++j) {
      double delta = split_value (values, samples, c, j) - means[c];
      variances[c] += delta * delta / (double)(length - 1);
    }
    within += variances[c] / (double)count;
  }
  for (size_t c = 0; c < count; ++c) {
    double delta = means[c] - mean;
    between += (double)length * delta * delta / (double)(count - 1);
  }
  total = ((double)(length - 1) * within + between) / (double)length;
  diagnostic.mean = mean;
  diagnostic.standard_deviation = sqrt (total);
  diagnostic.used_samples = used;
  if (!(within > 0) || !isfinite (total) || !(total > 0)) {
    *out = diagnostic;
    free (means);
    free (variances);
    return ITA_NUMERIC;
  }
  diagnostic.split_rhat = sqrt (total / within);
  /* Initial-positive sequence of adjacent correlation pairs; monotonise pairs
     to reduce the instability of the raw spectral variance estimate. */
  double previous_pair = INFINITY;
  size_t max_lag = length < 1024 ? length : 1024;
  for (size_t lag = 0; lag + 1 < max_lag; lag += 2) {
    double pair = 0;
    for (size_t member = 0; member < 2; ++member) {
      size_t t = lag + member;
      double covariance = 0;
      if (!t)
        pair += 1;
      else {
        for (size_t c = 0; c < count; ++c) {
          long double sum = 0;
          for (size_t j = 0; j + t < length; ++j)
            sum += (long double)(split_value (values, samples, c, j) - means[c]) *
                   (split_value (values, samples, c, j + t) - means[c]);
          covariance += (double)(sum / (long double)length / (long double)count);
        }
        pair += 1 - (within - covariance) / total;
      }
    }
    if (pair <= 0)
      break;
    if (pair > previous_pair)
      pair = previous_pair;
    previous_pair = pair;
    pairs += pair;
  }
  double tau = fmax (1, -1 + 2 * pairs);
  diagnostic.effective_sample_size = (double)used / tau;
  diagnostic.monte_carlo_se = sqrt (total / diagnostic.effective_sample_size);
  if (!isfinite (diagnostic.split_rhat) || !isfinite (diagnostic.effective_sample_size) ||
      !isfinite (diagnostic.monte_carlo_se)) {
    *out = diagnostic;
    free (means);
    free (variances);
    return ITA_NUMERIC;
  }
  *out = diagnostic;
  free (means);
  free (variances);
  return ITA_OK;
}
