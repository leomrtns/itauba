/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file poisson.c
   \brief Poisson multiplicative updates for nonnegative spectral mixtures with known background. */
#include "itauba/poisson.h"
#include "internal.h"
#include <curupixa/prob_distribution.h>

/* Supply reproducible initialisation and a finite outer sweep bound. */
ita_poisson_options
ita_poisson_options_default (void)
{
  ita_poisson_options options = {0};
  options.seed = 1;
  options.control = (ita_control){500, 1e-12, 1e-8};
  return options;
}

/* Validate a nonnegative intensity block before using it as a Poisson mean or observation. */
static int
nonnegative (const double *values, size_t count)
{
  if (!values) return 0;
  for (size_t i = 0; i < count; ++i) if (!isfinite (values[i]) || values[i] < 0) return 0;
  return 1;
}

/* A zero stride selects the shared background vector. */
static const double *
background_row (const ita_poisson_options *options, size_t row)
{
  return options->background ? options->background + row * options->background_stride : NULL;
}

/* Reject structural zeros only where an observed count needs positive support. */
static int
has_support (const double *x, size_t n, const ita_matrix *s, const ita_poisson_options *options)
{
  size_t p = s->cols, k = s->rows;
  for (size_t j = 0; j < p; ++j) {
    size_t h = 0;
    while (h < k && s->data[h * p + j] == 0) ++h;
    if (h == k)
      for (size_t i = 0; i < n; ++i) {
        const double *background = background_row (options, i);
        if (x[i * p + j] > 0 && (!background || background[j] == 0)) return 0;
      }
  }
  return 1;
}

/* Average before summing to keep totals representable even when counts are large. */
static long double
average (const double *values, size_t count, size_t stride)
{
  long double total = 0;
  for (size_t i = 0; i < count; ++i) total += (long double)values[i * stride] / count;
  return total;
}

/* Give each initial factor a share of the observed intensity. If B dominates an entire row, zero contributions are optimal. */
static ita_status
initial_contributions (const double *x, const ita_poisson_options *options, ita_matrix *a, const ita_matrix *s,
                       long double *scales)
{
  size_t n = a->rows, p = s->cols, k = a->cols;
  for (size_t h = 0; h < k; ++h) scales[h] = average (s->data + h * p, p, 1);
  for (size_t i = 0; i < n; ++i) {
    const double *row = x + i * p, *background = background_row (options, i);
    size_t j = 0;
    while (j < p && row[j] <= (background ? background[j] : 0)) ++j;
    if (j == p) continue;
    long double share = average (row, p, 1) / k;
    for (size_t h = 0; h < k; ++h) if (scales[h] > 0) {
      long double value = share / scales[h];
      if (!isfinite (value) || value > DBL_MAX) return ITA_NUMERIC;
      a->data[i * k + h] = (double)value;
    }
  }
  return ITA_OK;
}

/* Compute the full intensity with a wider accumulator and preserve the exact structural zero convention. */
static ita_status
fitted_values (const double *x, const double *a, const double *s, size_t n, size_t p, size_t k,
               const ita_poisson_options *options, double *mu)
{
  for (size_t i = 0; i < n; ++i) {
    const double *background = background_row (options, i);
    for (size_t j = 0; j < p; ++j) {
      long double value = background ? background[j] : 0;
      for (size_t h = 0; h < k; ++h) value += (long double)a[i * k + h] * s[h * p + j];
      if (!isfinite (value) || value > DBL_MAX) return ITA_NUMERIC;
      size_t cell = i * p + j;
      mu[cell] = (double)value;
      if (x[cell] > 0 && mu[cell] == 0) return ITA_NUMERIC;
    }
  }
  return ITA_OK;
}

/* Avoid cancellation near equal intensities and overflow of x/mu in a distant tail. */
static double
divergence (const double *x, const double *mu, size_t count)
{
  long double loss = 0;
  for (size_t cell = 0; cell < count; ++cell) {
    double observed = x[cell], expected = mu[cell];
    long double term = expected;
    if (observed > 0) {
      double difference = expected - observed;
      if (fabs (difference) <= .5 * observed)
        term = -(long double)observed * crpx_log1pmx (difference / observed);
      else term = difference + (long double)observed * (logl (observed) - logl (expected));
    }
    loss += term;
  }
  return isfinite (loss) && loss <= DBL_MAX ? (double)loss : INFINITY;
}

/* Allocate expected counts to one factor before dividing by its exposure. Using contribution/mu keeps the ratio bounded even when x/mu
   would overflow. A zero observation allocates no counts, including if the total fitted intensity is also zero.
   Lee and Seung (2001), Algorithms for Non-negative Matrix Factorization. */
static ita_status
update_factor (const double *x, const double *mu, const double *factor, size_t n, size_t p, size_t k,
               const double *other, size_t start, int update_s, double *next)
{
  size_t count = update_s ? n : p;
  size_t coordinates = update_s ? p : n;
  size_t stride = update_s ? k : 1;
  for (size_t h = start; h < k; ++h) {
    const double *basis = other + (update_s ? h : h * p);
    long double scale = average (basis, count, stride);
    for (size_t i = 0; i < coordinates; ++i) {
      size_t index = update_s ? h * p + i : i * k + h;
      double value = factor[index];
      next[index] = 0;
      if (value == 0 || scale == 0) continue;
      long double allocated = 0;
      for (size_t j = 0; j < count; ++j) {
        size_t cell = update_s ? j * p + i : i * p + j;
        if (x[cell] > 0) {
          long double fraction = ((long double)value * basis[j * stride]) / mu[cell];
          allocated += fraction * ((long double)x[cell] / count);
        }
      }
      long double updated = allocated / scale;
      if (!isfinite (updated) || updated > DBL_MAX) return ITA_NUMERIC;
      next[index] = (double)updated;
    }
  }
  return ITA_OK;
}

/* Alternate the factor updates and publish only complete iterates. */
ita_status
ita_poisson_nmf (const double *x, size_t n, size_t p, size_t k, const ita_poisson_options *options,
                 ita_unmix_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_poisson_options defaults = ita_poisson_options_default ();
  const ita_poisson_options *o = options ? options : &defaults;
  if (!n || !k || k > p || o->fixed_count > k || k - o->fixed_count > n || !ita_control_valid (&o->control))
    return ITA_INVALID;
  if (!ita_product (n, p, sizeof (double)) || !ita_product (n, k, sizeof (double)) ||
      !ita_product (k, p, sizeof (double)) || !ita_product (k, 1, sizeof (long double)) ||
      o->control.max_iter >= SIZE_MAX / sizeof (double))
    return ITA_OVERFLOW;
  if (!nonnegative (x, n * p) || (o->fixed_count && !nonnegative (o->fixed, o->fixed_count * p)) ||
      (o->initial_s && !nonnegative (o->initial_s, k * p)))
    return ITA_INVALID;
  if (o->background) {
    size_t stride = o->background_stride;
    if (stride && stride < p) return ITA_INVALID;
    if (stride && n - 1 > (SIZE_MAX / sizeof (double) - p) / stride) return ITA_OVERFLOW;
    for (size_t i = 0; i < (stride ? n : 1); ++i)
      if (!nonnegative (background_row (o, i), p)) return ITA_INVALID;
  }

  ita_unmix_result *result = calloc (1, sizeof (*result));
  if (!result) return ITA_ALLOC;
  ita_status status = ita_matrix_new (n, k, &result->a);
  if (status == ITA_OK) status = ita_matrix_new (k, p, &result->s);
  if (status == ITA_OK) status = ita_matrix_new (n, p, &result->residual);
  double *next_a = NULL, *next_s = NULL;
  long double *scales = NULL;
  if (status != ITA_OK) goto done;
  size_t first_free = o->fixed_count * p;
  next_a = malloc (n * k * sizeof (double));
  if (first_free < k * p) next_s = malloc (k * p * sizeof (double));
  scales = malloc (k * sizeof (long double));
  result->history = malloc ((o->control.max_iter + 1) * sizeof (double));
  if (!next_a || (!next_s && first_free < k * p) || !scales || !result->history) { status = ITA_ALLOC; goto done; }

  double *a = result->a->data, *s = result->s->data, *mu = result->residual->data;
  if (first_free) {
    memcpy (s, o->fixed, first_free * sizeof (double));
    if (next_s) memcpy (next_s, s, first_free * sizeof (double));
  }
  if (o->initial_s) memcpy (s + first_free, o->initial_s + first_free, (k * p - first_free) * sizeof (double));
  else {
    ita_rng rng;
    ita_rng_seed (&rng, o->seed);
    for (size_t i = first_free; i < k * p; ++i) s[i] = .5 + ita_rng_uniform (&rng);
  }
  if (!has_support (x, n, result->s, o)) { status = ITA_INVALID; goto done; }
  status = initial_contributions (x, o, result->a, result->s, scales);
  if (status != ITA_OK) goto done;
  status = fitted_values (x, a, s, n, p, k, o, mu);
  if (status != ITA_OK) goto done;
  double previous = divergence (x, mu, n * p);
  if (!isfinite (previous)) { status = ITA_NUMERIC; goto done; }
  result->history[result->history_length++] = previous;
  result->report = (ita_report){ITA_STOP_NONE, 0, previous};

  if (o->control.abs_tol > 0 && previous <= o->control.abs_tol) result->report.reason = ITA_STOP_ABSOLUTE;
  for (size_t sweep = 0; sweep < o->control.max_iter && result->report.reason == ITA_STOP_NONE; ++sweep) {
    status = update_factor (x, mu, a, n, p, k, s, 0, 0, next_a);
    if (status != ITA_OK) goto done;
    status = fitted_values (x, next_a, s, n, p, k, o, mu);
    if (status != ITA_OK) goto done;
    if (next_s) {
      status = update_factor (x, mu, s, n, p, k, next_a, o->fixed_count, 1, next_s);
      if (status != ITA_OK) goto done;
      status = fitted_values (x, next_a, next_s, n, p, k, o, mu);
      if (status != ITA_OK) goto done;
    }
    double value = divergence (x, mu, n * p);
    if (!isfinite (value)) { status = ITA_NUMERIC; goto done; }
    if (value <= previous) {
      memcpy (a, next_a, n * k * sizeof (double));
      if (next_s) memcpy (s + first_free, next_s + first_free, (k * p - first_free) * sizeof (double));
    } else {
      /* Keep the previous iterate before reporting a significant increase or counting a round-off-sized no-op. */
      if (value - previous > 64 * DBL_EPSILON * fmax (1, previous)) {
        status = ITA_INCREASE;
        result->report.reason = ITA_STOP_INCREASE;
        break;
      }
      status = fitted_values (x, a, s, n, p, k, o, mu);
      if (status != ITA_OK) goto done;
      value = previous;
    }
    result->history[result->history_length++] = value;
    result->report.iterations = sweep + 1;
    result->report.objective = value;
    if (o->control.abs_tol > 0 && value <= o->control.abs_tol) result->report.reason = ITA_STOP_ABSOLUTE;
    else if (o->control.rel_tol > 0 && previous - value <= o->control.rel_tol * fmax (previous, DBL_MIN))
      result->report.reason = ITA_STOP_RELATIVE;
    previous = value;
  }
  if (result->report.reason == ITA_STOP_NONE) {
    status = ITA_CONVERGENCE;
    result->report.reason = ITA_STOP_LIMIT;
  }
  if (status == ITA_INCREASE && fitted_values (x, a, s, n, p, k, o, mu) != ITA_OK) { status = ITA_NUMERIC; goto done; }
  for (size_t i = 0; i < n * p; ++i) mu[i] = x[i] - mu[i];
  *out = result;

done:
  free (next_a);
  free (next_s);
  free (scales);
  if (!*out) ita_unmix_result_free (result);
  return status;
}
