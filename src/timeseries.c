/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file timeseries.c
    \brief Direct ordered-row summaries, independent of state-space modelling and posterior
   samplers.
 */
#include "itauba/analysis.h"
#include "internal.h"

/* Average consecutive ordered observation rows. */
ita_status
ita_block_average (const double *x, size_t n, size_t p, size_t block, int drop, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !block || block > n || (!drop && n % block))
    return ITA_INVALID;
  ita_status status = ita_matrix_new (n / block, p, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n / block; i++)
    for (size_t j = 0; j < p; j++) {
      long double mean = 0;
      for (size_t row = 0; row < block; row++)
        mean += (long double)x[(i * block + row) * p + j] / block;
      (*out)->data[i * p + j] = (double)mean;
    }
  return ITA_OK;
}

/* Calculate the biased ACF of each variable over observation rows. */
ita_status
ita_autocorrelation (const double *x, size_t n, size_t p, size_t max_lag, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || max_lag >= n)
    return ITA_INVALID;
  ita_status status = ita_matrix_new (max_lag + 1, p, out);
  if (status != ITA_OK)
    return status;
  for (size_t j = 0; j < p; j++) {
    long double mean = 0, scale = 0;
    for (size_t i = 0; i < n; i++) {
      mean += (long double)x[i * p + j] / n;
      scale = fmaxl (scale, fabsl (x[i * p + j]));
    }
    if (scale == 0)
      scale = 1;
    long double denominator = 0;
    for (size_t i = 0; i < n; i++) {
      long double delta = ((long double)x[i * p + j] - mean) / scale;
      denominator += delta * delta;
    }
    for (size_t lag = 0; lag <= max_lag; lag++) {
      long double numerator = 0;
      for (size_t i = 0; i < n - lag; i++)
        numerator += (((long double)x[i * p + j] - mean) / scale) *
                     (((long double)x[(i + lag) * p + j] - mean) / scale);
      (*out)->data[lag * p + j] = denominator > 0 ? (double)(numerator / denominator) : NAN;
    }
  }
  return ITA_OK;
}

/* Average distances between rows separated by each requested lag. */
ita_status
ita_lag_distances (const double *x, size_t n, size_t p, size_t max_lag, ita_distance_method method,
                   ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !max_lag || max_lag >= n ||
      (method != ITA_DISTANCE_EUCLIDEAN && method != ITA_DISTANCE_COSINE &&
       method != ITA_DISTANCE_CORRELATION))
    return ITA_INVALID;
  ita_status status = ita_matrix_new (max_lag, 1, out);
  if (status != ITA_OK)
    return status;
  for (size_t lag = 1; lag <= max_lag; lag++) {
    long double sum = 0;
    for (size_t i = 0; i < n - lag; i++) {
      double distance;
      status = ita_distance (x + i * p, x + (i + lag) * p, p, method, &distance);
      if (status != ITA_OK) {
        ita_matrix_free (*out);
        *out = NULL;
        return status;
      }
      sum += (long double)distance / (n - lag);
    }
    (*out)->data[lag - 1] = (double)sum;
  }
  return ITA_OK;
}
