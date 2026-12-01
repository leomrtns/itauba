/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   Original conditional updates for the model defined in docs/bayesian-extensions.md. */
/*! \file bayes_extended.c
    \brief A distinct signed-Gaussian reference hierarchy with weighted Student-t latent-precision
   updates.
 */
#include "itauba/bayes.h"
#include "internal.h"

/* Construct the separate uncertain-reference model controls. */
ita_bayes_extended_options
ita_bayes_extended_options_default (void)
{
  ita_bayes_extended_options o;
  o.sampler = ita_bayes_options_default ();
  o.reference_variance = .01;
  o.group_variance = 0;
  o.student_df = 0;
  return o;
}

/* Destroy all uncertain-reference posterior arrays and group labels. */
void
ita_bayes_extended_result_free (ita_bayes_extended_result *r)
{
  if (r) {
    free (r->a);
    free (r->group_signals);
    free (r->global_signals);
    free (r->baseline);
    free (r->noise_variance);
    free (r->precision);
    free (r->group_ids);
    free (r);
  }
}

/* Check a finite nonnegative model parameter or contribution. */
static int
nonnegative (double x)
{
  return isfinite (x) && x >= 0;
}
/* Check a finite strictly positive hyperparameter or computed variance. */
static int
positive (double x)
{
  return isfinite (x) && x > 0;
}

/* Precision Q+diag(omega/v), stored by lower bandwidth-two Cholesky bands.
   Factor the proper prior plus observation precision using the two-subdiagonal structure. */
static ita_status
baseline_factor (size_t p, double lambda, double ridge, double variance, const double *weight,
                 double *diagonal, double *first, double *second)
{
  for (size_t j = 0; j < p; ++j) {
    diagonal[j] = ridge + (weight ? weight[j] : 1) / variance;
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
    if (!positive (value))
      return ITA_NUMERIC;
    diagonal[j] = sqrt (value);
  }
  return ITA_OK;
}

/* Solve for a conditional baseline location and add triangularly transformed normal noise. */
static ita_status
baseline_draw (ita_rng *rng, const double *response, size_t p, double variance,
               const double *weight, const double *diagonal, const double *first,
               const double *second, double *work, double *draw)
{
  for (size_t j = 0; j < p; ++j) {
    double value = response[j] * (weight ? weight[j] : 1) / variance;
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
    if (!isfinite (draw[j]))
      return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Combine weighted likelihood energy and an exponential rate in a truncated-normal update. */
static ita_status
contribution_draw (ita_rng *rng, double h, double g, double variance, double rate, double *out)
{
  double draw;
  if (!nonnegative (h) || !isfinite (g))
    return ITA_NUMERIC;
  if (h == 0)
    draw = -log (ita_rng_uniform (rng)) / rate;
  else
    draw = ita_rng_trunc_normal (rng, (g - variance * rate) / h, sqrt (variance / h));
  if (!nonnegative (draw))
    return ITA_NUMERIC;
  *out = draw;
  return ITA_OK;
}

/* Generate a scalar Gaussian conditional from its precision and precision-weighted numerator. */
static ita_status
gaussian_draw (ita_rng *rng, double precision, double numerator, double *out)
{
  if (!positive (precision) || !isfinite (numerator))
    return ITA_NUMERIC;
  double draw = numerator / precision + ita_rng_normal (rng) / sqrt (precision);
  if (!isfinite (draw))
    return ITA_NUMERIC;
  *out = draw;
  return ITA_OK;
}

/* Sample uncertain shared/group references, contributions and robust errors.
   Validate/allocate once, initialise local chains, then update factors, baseline and noise in
   complete Gibbs sweeps. Retain only scheduled complete draws; all failure paths unwind at done. */
ita_status
ita_bayes_extended_fit (const double *x, size_t n, size_t p, size_t k, const size_t *group_ids,
                        size_t groups, const double *reference_mean, size_t fixed_count,
                        const double *fixed_a, const ita_bayes_extended_options *options,
                        ita_bayes_extended_result **out)
{
  ita_bayes_extended_options defaults = ita_bayes_extended_options_default ();
  const ita_bayes_extended_options *o = options ? options : &defaults;
  const ita_bayes_options *c = &o->sampler;
  ita_bayes_extended_result *result = NULL;
  double *a = NULL, *s = NULL, *m = NULL, *b = NULL, *omega = NULL, *residual = NULL;
  double *diagonal = NULL, *first = NULL, *second = NULL, *work = NULL;
  size_t *counts = NULL, *offsets = NULL, *rows = NULL;
  size_t nx, na, ns, ngs, draws, sweeps;
  ita_rng seed_rng;
  ita_status status = ITA_ALLOC;
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !ita_valid (reference_mean, k, p) || fixed_count > k || !groups ||
      groups > n || (!group_ids && groups != 1) || (fixed_a && !ita_valid (fixed_a, n, k)) ||
      !c->samples || !c->thin || !c->chains || !positive (c->rate_a) ||
      !positive (c->noise_shape) || !positive (c->noise_scale) ||
      !nonnegative (c->fixed_variance) || !nonnegative (c->baseline_lambda) ||
      (c->baseline_lambda > 0 && !positive (c->baseline_ridge)) ||
      !nonnegative (o->reference_variance) || !nonnegative (o->group_variance) ||
      !nonnegative (o->student_df))
    return ITA_INVALID;
  if (!ita_product (n, k, sizeof (double)) || !ita_product (groups, k * p, sizeof (double)) ||
      !ita_product (c->chains, c->samples, sizeof (double)) ||
      c->samples > (SIZE_MAX - c->warmup) / c->thin || groups == SIZE_MAX ||
      groups + 1 > SIZE_MAX / sizeof (size_t) || n > SIZE_MAX / sizeof (size_t))
    return ITA_OVERFLOW;
  nx = n * p;
  na = n * k;
  ns = k * p;
  ngs = groups * ns;
  draws = c->chains * c->samples;
  sweeps = c->warmup + c->samples * c->thin;
  if (!ita_product (draws, na, sizeof (double)) || !ita_product (draws, ngs, sizeof (double)) ||
      !ita_product (draws, ns, sizeof (double)) ||
      ((c->baseline_lambda > 0 || o->student_df > 0) && !ita_product (draws, nx, sizeof (double))))
    return ITA_OVERFLOW;
  if (fixed_a)
    for (size_t i = 0; i < na; ++i)
      if (fixed_a[i] < 0)
        return ITA_INVALID;
  result = calloc (1, sizeof (*result));
  if (!result)
    goto done;
  result->observations = n;
  result->variables = p;
  result->components = k;
  result->groups = groups;
  result->samples = c->samples;
  result->chains = c->chains;
  result->sweeps = sweeps;
  result->student_df = o->student_df;
  result->a = malloc (draws * na * sizeof (double));
  result->group_signals = malloc (draws * ngs * sizeof (double));
  result->global_signals = malloc (draws * ns * sizeof (double));
  result->noise_variance = malloc (draws * sizeof (double));
  result->group_ids = malloc (n * sizeof (size_t));
  a = malloc (na * sizeof (double));
  s = malloc (ngs * sizeof (double));
  m = malloc (ns * sizeof (double));
  residual = malloc (nx * sizeof (double));
  counts = calloc (groups, sizeof (size_t));
  offsets = calloc (groups + 1, sizeof (size_t));
  rows = malloc (n * sizeof (size_t));
  if (!result->a || !result->group_signals || !result->global_signals || !result->noise_variance ||
      !result->group_ids || !a || !s || !m || !residual || !counts || !offsets || !rows)
    goto done;
  /* Partition row indices by acquisition once. Later group conditionals touch
     only matching observations, while outputs retain the caller's row order. */
  for (size_t i = 0; i < n; ++i) {
    size_t group = group_ids ? group_ids[i] : 0;
    if (group >= groups) {
      status = ITA_INVALID;
      goto done;
    }
    result->group_ids[i] = group;
    ++counts[group];
  }
  for (size_t g = 0; g < groups; ++g) {
    if (!counts[g]) {
      status = ITA_INVALID;
      goto done;
    }
    offsets[g + 1] = offsets[g] + counts[g];
    counts[g] = 0;
  }
  for (size_t i = 0; i < n; ++i) {
    size_t g = result->group_ids[i];
    rows[offsets[g] + counts[g]++] = i;
  }
  if (c->baseline_lambda > 0) {
    result->baseline = malloc (draws * nx * sizeof (double));
    b = calloc (nx, sizeof (double));
    diagonal = malloc (p * sizeof (double));
    first = malloc (p * sizeof (double));
    second = malloc (p * sizeof (double));
    work = malloc (p * sizeof (double));
    if (!result->baseline || !b || !diagonal || !first || !second || !work)
      goto done;
  }
  if (o->student_df > 0) {
    result->precision = malloc (draws * nx * sizeof (double));
    omega = malloc (nx * sizeof (double));
    if (!result->precision || !omega)
      goto done;
  }
  ita_rng_seed (&seed_rng, c->seed);
  for (size_t chain = 0; chain < c->chains; ++chain) {
    ita_rng rng;
    uint64_t high = (uint64_t)(ita_rng_uniform (&seed_rng) * 4294967296.);
    uint64_t low = (uint64_t)(ita_rng_uniform (&seed_rng) * 4294967296.);
    ita_rng_seed (&rng, (high << 32) | low);
    double variance =
        c->fixed_variance > 0 ? c->fixed_variance : c->noise_scale / (c->noise_shape + 1);
    if (fixed_a)
      memcpy (a, fixed_a, na * sizeof (double));
    else
      for (size_t i = 0; i < na; ++i)
        a[i] = -log (ita_rng_uniform (&rng)) / c->rate_a;
    for (size_t j = 0; j < ns; ++j) {
      m[j] = reference_mean[j];
      if (j >= fixed_count * p && o->reference_variance > 0)
        m[j] += sqrt (o->reference_variance) * ita_rng_normal (&rng);
    }
    for (size_t g = 0; g < groups; ++g)
      for (size_t j = 0; j < ns; ++j) {
        s[g * ns + j] = m[j];
        if (j >= fixed_count * p && o->group_variance > 0)
          s[g * ns + j] += sqrt (o->group_variance) * ita_rng_normal (&rng);
      }
    if (b)
      memset (b, 0, nx * sizeof (double));
    if (omega)
      for (size_t j = 0; j < nx; ++j)
        omega[j] = 1;
    for (size_t sweep = 0; sweep < sweeps; ++sweep) {
      /* Rebuild R=X-AS_g-B each sweep to bound accumulated update round-off.
         Every scalar update below adds its old effect back before fitting. */
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) {
          size_t g = result->group_ids[i];
          double value = x[i * p + j] - (b ? b[i * p + j] : 0);
          for (size_t r = 0; r < k; ++r)
            value -= a[i * k + r] * s[g * ns + r * p + j];
          residual[i * p + j] = value;
        }
      /* Exponential A priors give nonnegative truncated-normal conditionals;
         Gaussian signal priors below remain signed by explicit model choice. */
      if (!fixed_a)
        for (size_t i = 0; i < n; ++i)
          for (size_t r = 0; r < k; ++r) {
            size_t g = result->group_ids[i];
            double old = a[i * k + r], h = 0, numerator = 0;
            for (size_t j = 0; j < p; ++j) {
              double value = s[g * ns + r * p + j], weight = omega ? omega[i * p + j] : 1;
              h += weight * value * value;
              numerator += weight * value * (residual[i * p + j] + old * value);
            }
            status = contribution_draw (&rng, h, numerator, variance, c->rate_a, a + i * k + r);
            if (status != ITA_OK)
              goto done;
            for (size_t j = 0; j < p; ++j)
              residual[i * p + j] += (old - a[i * k + r]) * s[g * ns + r * p + j];
          }
      if (o->group_variance > 0) {
        /* Group reference precision combines the hierarchy precision with
           weighted likelihood energy from that acquisition's rows. */
        for (size_t g = 0; g < groups; ++g)
          for (size_t r = fixed_count; r < k; ++r)
            for (size_t j = 0; j < p; ++j) {
              double old = s[g * ns + r * p + j];
              double precision = 1 / o->group_variance,
                     numerator = m[r * p + j] / o->group_variance;
              for (size_t pos = offsets[g]; pos < offsets[g + 1]; ++pos) {
                size_t i = rows[pos];
                double value = a[i * k + r], weight = omega ? omega[i * p + j] : 1;
                precision += weight * value * value / variance;
                numerator += weight * value * (residual[i * p + j] + value * old) / variance;
              }
              status = gaussian_draw (&rng, precision, numerator, s + g * ns + r * p + j);
              if (status != ITA_OK)
                goto done;
              for (size_t pos = offsets[g]; pos < offsets[g + 1]; ++pos) {
                size_t i = rows[pos];
                residual[i * p + j] += a[i * k + r] * (old - s[g * ns + r * p + j]);
              }
            }
        /* Shared means condition on group references rather than directly on X.
           Fixed prefix rows never move in either conditional. */
        if (o->reference_variance > 0)
          for (size_t j = fixed_count * p; j < ns; ++j) {
            double precision = 1 / o->reference_variance + (double)groups / o->group_variance;
            double numerator = reference_mean[j] / o->reference_variance;
            for (size_t g = 0; g < groups; ++g)
              numerator += s[g * ns + j] / o->group_variance;
            status = gaussian_draw (&rng, precision, numerator, m + j);
            if (status != ITA_OK)
              goto done;
          }
      } else if (o->reference_variance > 0) {
        /* Complete pooling: M is the common signal, with one Gaussian prior.
           Do not count that prior once for every acquisition. */
        for (size_t r = fixed_count; r < k; ++r)
          for (size_t j = 0; j < p; ++j) {
            double old = m[r * p + j], precision = 1 / o->reference_variance;
            double numerator = reference_mean[r * p + j] / o->reference_variance;
            for (size_t i = 0; i < n; ++i) {
              double value = a[i * k + r], weight = omega ? omega[i * p + j] : 1;
              precision += weight * value * value / variance;
              numerator += weight * value * (residual[i * p + j] + value * old) / variance;
            }
            status = gaussian_draw (&rng, precision, numerator, m + r * p + j);
            if (status != ITA_OK)
              goto done;
            for (size_t g = 0; g < groups; ++g)
              s[g * ns + r * p + j] = m[r * p + j];
            for (size_t i = 0; i < n; ++i)
              residual[i * p + j] += a[i * k + r] * (old - m[r * p + j]);
          }
      }
      if (b)
        for (size_t i = 0; i < n; ++i) {
          const double *weights = omega ? omega + i * p : NULL;
          status = baseline_factor (p, c->baseline_lambda, c->baseline_ridge, variance, weights,
                                    diagonal, first, second);
          if (status != ITA_OK)
            goto done;
          for (size_t j = 0; j < p; ++j)
            residual[i * p + j] += b[i * p + j];
          status = baseline_draw (&rng, residual + i * p, p, variance, weights, diagonal, first,
                                  second, work, b + i * p);
          if (status != ITA_OK)
            goto done;
          for (size_t j = 0; j < p; ++j)
            residual[i * p + j] -= b[i * p + j];
        }
      /* Student-t scale mixture: each observation gets a Gamma precision
         conditional on its current residual. These are not inclusion flags. */
      if (omega)
        for (size_t j = 0; j < nx; ++j) {
          double scaled = residual[j] / sqrt (variance);
          double rate = o->student_df / 2 + scaled * scaled / 2;
          omega[j] = ita_rng_gamma (&rng, (o->student_df + 1) / 2) / rate;
          if (!positive (omega[j])) {
            status = ITA_NUMERIC;
            goto done;
          }
        }
      if (c->fixed_variance == 0) {
        /* Baseline/reference priors are independent of noise scale; only the
           weighted likelihood RSS enters this inverse-gamma conditional. */
        long double weighted_rss = 0;
        for (size_t j = 0; j < nx; ++j)
          weighted_rss += (long double)(omega ? omega[j] : 1) * residual[j] * residual[j];
        variance = (c->noise_scale + (double)weighted_rss / 2) /
                   ita_rng_gamma (&rng, c->noise_shape + (double)nx / 2);
      }
      if (!positive (variance) || !ita_valid (residual, n, p) || !ita_valid (s, groups, ns) ||
          !ita_valid (m, k, p) || !ita_valid (a, n, k)) {
        status = ITA_NUMERIC;
        goto done;
      }
      if (sweep >= c->warmup && (sweep - c->warmup + 1) % c->thin == 0) {
        size_t draw = chain * c->samples + (sweep - c->warmup + 1) / c->thin - 1;
        memcpy (result->a + draw * na, a, na * sizeof (double));
        memcpy (result->group_signals + draw * ngs, s, ngs * sizeof (double));
        memcpy (result->global_signals + draw * ns, m, ns * sizeof (double));
        if (b)
          memcpy (result->baseline + draw * nx, b, nx * sizeof (double));
        if (omega)
          memcpy (result->precision + draw * nx, omega, nx * sizeof (double));
        result->noise_variance[draw] = variance;
      }
    }
  }
  *out = result;
  result = NULL;
  status = ITA_OK;
done:
  ita_bayes_extended_result_free (result);
  free (a);
  free (s);
  free (m);
  free (b);
  free (omega);
  free (residual);
  free (diagonal);
  free (first);
  free (second);
  free (work);
  free (counts);
  free (offsets);
  free (rows);
  return status;
}

/* Propagate existing-row posterior draws into reconstructions or replications. */
ita_status
ita_bayes_extended_predict (const ita_bayes_extended_result *posterior, int add_noise,
                            uint64_t seed, ita_matrix **out)
{
  size_t n, p, k, groups, draws, na, ns;
  ita_matrix *prediction = NULL;
  ita_rng rng;
  ita_status status;
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!posterior || (add_noise != 0 && add_noise != 1))
    return ITA_INVALID;
  n = posterior->observations;
  p = posterior->variables;
  k = posterior->components;
  groups = posterior->groups;
  if (!n || !p || !k || !groups || !posterior->samples || !posterior->chains ||
      !posterior->group_ids || !nonnegative (posterior->student_df))
    return ITA_INVALID;
  if (!ita_product (posterior->samples, posterior->chains, sizeof (double)) ||
      !ita_product (n, k, sizeof (double)) || !ita_product (k, p, sizeof (double)))
    return ITA_OVERFLOW;
  draws = posterior->samples * posterior->chains;
  na = n * k;
  ns = k * p;
  if (!ita_product (groups, ns, sizeof (double)) || !ita_product (draws, n, p * sizeof (double)) ||
      !ita_product (draws, na, sizeof (double)) ||
      !ita_product (draws, groups * ns, sizeof (double)))
    return ITA_OVERFLOW;
  if (!ita_valid (posterior->a, draws, na) ||
      !ita_valid (posterior->group_signals, draws, groups * ns) ||
      !ita_valid (posterior->noise_variance, draws, 1) ||
      (posterior->baseline && !ita_valid (posterior->baseline, draws, n * p)))
    return ITA_INVALID;
  for (size_t i = 0; i < n; ++i)
    if (posterior->group_ids[i] >= groups)
      return ITA_INVALID;
  for (size_t d = 0; d < draws; ++d)
    if (posterior->noise_variance[d] <= 0)
      return ITA_INVALID;
  status = ita_matrix_new (draws * n, p, &prediction);
  if (status != ITA_OK)
    return status;
  ita_rng_seed (&rng, seed);
  for (size_t d = 0; d < draws; ++d)
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < p; ++j) {
        double value = posterior->baseline ? posterior->baseline[d * n * p + i * p + j] : 0;
        for (size_t r = 0; r < k; ++r)
          value +=
              posterior->a[d * na + i * k + r] *
              posterior->group_signals[(d * groups + posterior->group_ids[i]) * ns + r * p + j];
        if (add_noise) {
          double weight =
              posterior->student_df > 0
                  ? ita_rng_gamma (&rng, posterior->student_df / 2) / (posterior->student_df / 2)
                  : 1;
          if (!positive (weight)) {
            ita_matrix_free (prediction);
            return ITA_NUMERIC;
          }
          value += sqrt (posterior->noise_variance[d] / weight) * ita_rng_normal (&rng);
        }
        if (!isfinite (value)) {
          ita_matrix_free (prediction);
          return ITA_NUMERIC;
        }
        prediction->data[(d * n + i) * p + j] = value;
      }
  *out = prediction;
  return ITA_OK;
}
