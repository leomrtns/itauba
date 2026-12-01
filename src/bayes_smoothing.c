/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file bayes_smoothing.c
    \brief Proper Gaussian or two-piece-normal baseline conditionals; the prior null space is
   explicitly anchored.
 */
#include "itauba/bayes.h"
#include "itauba/signal.h"
#include "internal.h"

/* Construct proper standalone baseline posterior options. */
ita_bayes_smooth_options
ita_bayes_smooth_default (void)
{
  ita_bayes_smooth_options o = {ITA_PRIOR_INDEX_SECOND, 100, 1e-3, 1, .5, 1000, 1000, 1, 4, 1};
  return o;
}
/* Destroy all standalone baseline posterior draws. */
void
ita_bayes_smooth_free (ita_bayes_smooth_result *r)
{
  if (r) {
    free (r->draws);
    free (r);
  }
}

/* Cholesky-factor the dense proper smoothing precision; fail rather than add hidden diagonal
 * jitter. */
static ita_status
factor (double *a, size_t p)
{
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j <= i; ++j) {
      long double value = a[i * p + j];
      for (size_t k = 0; k < j; ++k)
        value -= (long double)a[i * p + k] * a[j * p + k];
      if (i == j) {
        if (!(value > 0) || !isfinite (value))
          return ITA_NUMERIC;
        a[i * p + j] = (double)sqrtl (value);
      } else
        a[i * p + j] = (double)(value / a[j * p + j]);
      if (!isfinite (a[i * p + j]))
        return ITA_NUMERIC;
    }
  return ITA_OK;
}

/* Evaluate log Phi(z) using a Mills expansion before erfc underflows. Extended
   precision keeps small mixture masses without rounding either tail to zero. */
static long double
log_phi_cdf (long double z)
{
  if (z > -10)
    return logl (.5L * erfcl (-z / sqrtl (2)));
  long double inv = 1 / (z * z);
  long double series = 1, term = 1;
  for (size_t k = 1; k < 256; ++k) {
    long double next = -term * (2 * k - 1) * inv;
    if (fabsl (next) >= fabsl (term))
      break; /* optimal asymptotic truncation */
    series += next;
    term = next;
    if (fabsl (term) < LDBL_EPSILON * fabsl (series))
      break;
  }
  return -.5L * z * z - logl (-z) - .5L * logl (2 * acosl (-1)) + logl (series);
}

/* Integrate both conditional half-normals, choose their mass, then sample the selected truncated
 * side. */
static ita_status
asymmetric_draw (ita_rng *rng, double y, double prior_location, double prior_precision,
                 const ita_bayes_smooth_options *o, double *draw)
{
  long double means[2], scales[2], logmass[2];
  /* side=0 is b<=y (positive observation residual); side=1 is b>y. Integrating
     each normal on its allowed half-line gives the actual mixing masses. */
  for (size_t side = 0; side < 2; ++side) {
    long double a = prior_precision, w = 2 * (side ? 1 - o->asymmetry : o->asymmetry) / o->variance;
    long double h = a + w, difference = (long double)prior_location - y;
    means[side] = (a * prior_location + w * y) / h;
    scales[side] = 1 / sqrtl (h);
    long double z = ((long double)y - means[side]) / scales[side];
    logmass[side] =
        -.5L * (a / h) * w * difference * difference - .5L * logl (h) + log_phi_cdf (side ? -z : z);
  }
  long double maximum = fmaxl (logmass[0], logmass[1]);
  if (!isfinite (maximum))
    return ITA_NUMERIC;
  long double left = expl (logmass[0] - maximum), right = expl (logmass[1] - maximum);
  int side = ita_rng_uniform (rng) >= left / (left + right);
  double location = (double)(side ? means[1] - y : y - means[0]);
  double distance = ita_rng_trunc_normal (rng, location, (double)scales[side]);
  *draw = side ? y + distance : y - distance;
  return isfinite (*draw) ? ITA_OK : ITA_NUMERIC;
}

/* Sample Gaussian or asymmetric smooth-baseline posteriors. */
ita_status
ita_bayes_smooth (const double *x, size_t rows, size_t p, const double *axis,
                  const double *prior_mean, const ita_bayes_smooth_options *options,
                  ita_bayes_smooth_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_bayes_smooth_options defaults = ita_bayes_smooth_default ();
  const ita_bayes_smooth_options *o = options ? options : &defaults;
  if (!ita_valid (x, rows, p) || p < 3 || (prior_mean && !ita_valid (prior_mean, rows, p)) ||
      o->penalty < ITA_PRIOR_INDEX_SECOND || o->penalty > ITA_PRIOR_CUBIC_SPLINE ||
      (o->penalty == ITA_PRIOR_CUBIC_SPLINE && !ita_axis (axis, p)) || !isfinite (o->lambda) ||
      o->lambda < 0 || !isfinite (o->ridge) || o->ridge <= 0 || !isfinite (o->variance) ||
      o->variance <= 0 || !(o->asymmetry > 0 && o->asymmetry < 1) || !o->samples || !o->thin ||
      !o->chains)
    return ITA_INVALID;
  if (!ita_product (p, p, sizeof (double)) ||
      !ita_product (o->chains, o->samples, sizeof (double)) ||
      o->samples > (SIZE_MAX - o->warmup) / o->thin)
    return ITA_OVERFLOW;
  size_t draws = o->chains * o->samples, block = rows * p,
         sweeps = o->warmup + o->samples * o->thin;
  if (!ita_product (draws, block, sizeof (double)))
    return ITA_OVERFLOW;
  ita_matrix *penalty = NULL;
  ita_status status;
  if (o->penalty == ITA_PRIOR_CUBIC_SPLINE)
    status = ita_spline_penalty (axis, p, &penalty);
  else {
    status = ita_matrix_new (p, p, &penalty);
    if (status == ITA_OK)
      for (size_t i = 0; i + 2 < p; ++i) {
        const double d[] = {1, -2, 1};
        for (size_t j = 0; j < 3; ++j)
          for (size_t k = 0; k < 3; ++k)
            penalty->data[(i + j) * p + i + k] += d[j] * d[k];
      }
  }
  if (status != ITA_OK)
    return status;
  double *q = penalty->data;
  for (size_t i = 0; i < p * p; ++i)
    q[i] *= o->lambda;
  for (size_t i = 0; i < p; ++i)
    q[i * p + i] += o->ridge;
  if (!ita_valid (q, p, p)) {
    ita_matrix_free (penalty);
    return ITA_NUMERIC;
  }
  ita_bayes_smooth_result *r = calloc (1, sizeof (*r));
  double *state = malloc (block * sizeof (double)), *work = malloc (p * sizeof (double));
  double *precision = NULL, *mean = NULL;
  if (!r || !state || !work) {
    status = ITA_ALLOC;
    goto done;
  }
  r->rows = rows;
  r->cols = p;
  r->samples = o->samples;
  r->chains = o->chains;
  r->sweeps = sweeps;
  r->draws = malloc (draws * block * sizeof (double));
  if (!r->draws) {
    status = ITA_ALLOC;
    goto done;
  }
  if (o->asymmetry == .5) {
    /* Factor the symmetric posterior precision once and reuse it across rows
       and independent joint draws, rather than run Gibbs in this branch. */
    precision = malloc (p * p * sizeof (double));
    mean = malloc (block * sizeof (double));
    if (!precision || !mean) {
      status = ITA_ALLOC;
      goto done;
    }
    memcpy (precision, q, p * p * sizeof (double));
    for (size_t i = 0; i < p; ++i)
      precision[i * p + i] += 1 / o->variance;
    status = factor (precision, p);
    if (status != ITA_OK)
      goto done;
    for (size_t row = 0; row < rows; ++row) {
      for (size_t i = 0; i < p; ++i) {
        long double value = (long double)x[row * p + i] / o->variance;
        if (prior_mean)
          for (size_t j = 0; j < p; ++j)
            value += (long double)q[i * p + j] * prior_mean[row * p + j];
        for (size_t j = 0; j < i; ++j)
          value -= (long double)precision[i * p + j] * work[j];
        work[i] = (double)(value / precision[i * p + i]);
      }
      for (size_t i = p; i-- > 0;) {
        long double value = work[i];
        for (size_t j = i + 1; j < p; ++j)
          value -= (long double)precision[j * p + i] * mean[row * p + j];
        mean[row * p + i] = (double)(value / precision[i * p + i]);
      }
    }
  }
  ita_rng master;
  ita_rng_seed (&master, o->seed);
  for (size_t chain = 0; chain < o->chains; ++chain) {
    uint64_t high = (uint64_t)(ita_rng_uniform (&master) * 4294967296.),
             low = (uint64_t)(ita_rng_uniform (&master) * 4294967296.);
    ita_rng rng;
    ita_rng_seed (&rng, (high << 32) | low);
    memcpy (state, prior_mean ? prior_mean : x, block * sizeof (double));
    for (size_t sweep = 0; sweep < sweeps; ++sweep) {
      for (size_t row = 0; row < rows; ++row) {
        if (precision) {
          /* L' z = normal, covariance z = (L L')^-1. */
          for (size_t i = p; i-- > 0;) {
            long double value = ita_rng_normal (&rng);
            for (size_t j = i + 1; j < p; ++j)
              value -= (long double)precision[j * p + i] * work[j];
            work[i] = (double)(value / precision[i * p + i]);
            state[row * p + i] = mean[row * p + i] + work[i];
          }
        } else
          for (size_t i = 0; i < p; ++i) {
            long double location = prior_mean ? prior_mean[row * p + i] : 0;
            long double off = 0;
            for (size_t j = 0; j < p; ++j)
              if (j != i)
                off += (long double)q[i * p + j] *
                       (state[row * p + j] - (prior_mean ? prior_mean[row * p + j] : 0));
            location -= off / q[i * p + i];
            status = asymmetric_draw (&rng, x[row * p + i], (double)location, q[i * p + i], o,
                                      state + row * p + i);
            if (status != ITA_OK)
              goto done;
          }
      }
      if (!ita_valid (state, rows, p)) {
        status = ITA_NUMERIC;
        goto done;
      }
      if (sweep >= o->warmup && (sweep - o->warmup + 1) % o->thin == 0) {
        size_t sample = (sweep - o->warmup + 1) / o->thin - 1;
        memcpy (r->draws + (chain * o->samples + sample) * block, state, block * sizeof (double));
      }
    }
  }
  status = ITA_OK;
  *out = r;
  r = NULL;
done:
  ita_matrix_free (penalty);
  ita_bayes_smooth_free (r);
  free (state);
  free (work);
  free (precision);
  free (mean);
  return status;
}
