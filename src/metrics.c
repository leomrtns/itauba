/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file metrics.c
    \brief Integration, distances and entropy; linking these operations does not pull PCA, SVD or
   RNG.
 */
#include "itauba/analysis.h"
#include "internal.h"

/* Find a bracketing interval by binary search and interpolate one finite signal endpoint. */
static double
interpolate (const double *axis, const double *row, size_t p, double t)
{
  size_t lower = 0, upper = p - 1;
  while (upper - lower > 1) {
    size_t mid = lower + (upper - lower) / 2;
    if (axis[mid] <= t)
      lower = mid;
    else
      upper = mid;
  }
  long double fraction = ((long double)t - axis[lower]) / ((long double)axis[upper] - axis[lower]);
  return (double)((1 - fraction) * row[lower] + fraction * row[upper]);
}

/* Integrate each piecewise-linear signal over physical coordinates. */
ita_status
ita_band_integral (const double *axis, const double *x, size_t n, size_t p, double lower,
                   double upper, int subtract_line, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || p < 2 || !ita_axis (axis, p) || !isfinite (lower) ||
      !isfinite (upper) || lower < axis[0] || upper > axis[p - 1] || lower >= upper)
    return ITA_INVALID;
  ita_status status = ita_matrix_new (n, 1, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n; i++) {
    const double *row = x + i * p;
    double first = interpolate (axis, row, p, lower), last = interpolate (axis, row, p, upper);
    double previous_t = lower, previous_y = first;
    long double area = 0;
    for (size_t j = 0; j < p; j++)
      if (axis[j] > lower && axis[j] < upper) {
        area += ((long double)axis[j] - previous_t) * ((long double)row[j] + previous_y) / 2;
        previous_t = axis[j];
        previous_y = row[j];
      }
    area += ((long double)upper - previous_t) * ((long double)last + previous_y) / 2;
    if (subtract_line)
      area -= ((long double)upper - lower) * ((long double)first + last) / 2;
    (*out)->data[i] = (double)area;
    if (!isfinite ((*out)->data[i])) {
      ita_matrix_free (*out);
      *out = NULL;
      return ITA_NUMERIC;
    }
  }
  return ITA_OK;
}

/* Compare two finite vectors with an explicit distance definition. */
ita_status
ita_distance (const double *a, const double *b, size_t p, ita_distance_method method, double *out)
{
  if (!out || !ita_valid (a, 1, p) || !ita_valid (b, 1, p) || method < ITA_DISTANCE_EUCLIDEAN ||
      method > ITA_DISTANCE_SID)
    return ITA_INVALID;
  if (method == ITA_DISTANCE_EUCLIDEAN) {
    double norm = 0;
    for (size_t j = 0; j < p; j++)
      norm = hypot (norm, a[j] - b[j]);
    *out = norm;
    return isfinite (norm) ? ITA_OK : ITA_NUMERIC;
  }
  long double asum = 0, bsum = 0;
  if (method == ITA_DISTANCE_SID) {
    for (size_t j = 0; j < p; j++) {
      if (a[j] < 0 || b[j] < 0)
        return ITA_INVALID;
      asum += a[j];
      bsum += b[j];
    }
    if (!(asum > 0) || !(bsum > 0))
      return ITA_INVALID;
    long double divergence = 0;
    for (size_t j = 0; j < p; j++) {
      long double aa = a[j] / asum, bb = b[j] / bsum;
      if ((aa > 0 && bb == 0) || (bb > 0 && aa == 0)) {
        *out = INFINITY;
        return ITA_OK;
      }
      if (aa > 0 && bb > 0)
        divergence += (aa - bb) * (logl (aa) - logl (bb));
    }
    *out = (double)divergence;
    return ITA_OK;
  }
  double scalea = 0, scaleb = 0;
  for (size_t j = 0; j < p; j++) {
    scalea = fmax (scalea, fabs (a[j]));
    scaleb = fmax (scaleb, fabs (b[j]));
  }
  if (!(scalea > 0) || !(scaleb > 0))
    return ITA_INVALID;
  if (method == ITA_DISTANCE_CORRELATION)
    for (size_t j = 0; j < p; j++) {
      asum += (long double)a[j] / scalea / p;
      bsum += (long double)b[j] / scaleb / p;
    }
  long double aa = 0, bb = 0, ab = 0;
  for (size_t j = 0; j < p; j++) {
    long double av = (long double)a[j] / scalea - asum, bv = (long double)b[j] / scaleb - bsum;
    aa += av * av;
    bb += bv * bv;
    ab += av * bv;
  }
  if (!(aa > 0) || !(bb > 0))
    return ITA_INVALID;
  double cosine = (double)(ab / sqrtl (aa * bb));
  cosine = fmax (-1, fmin (1, cosine));
  *out = method == ITA_DISTANCE_SAM ? acos (cosine) : 1 - cosine;
  return ITA_OK;
}

/* Calculate Shannon entropy of each normalised nonnegative row. */
ita_status
ita_entropy (const double *x, size_t n, size_t k, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, k))
    return ITA_INVALID;
  for (size_t i = 0; i < n * k; i++)
    if (x[i] < 0)
      return ITA_INVALID;
  ita_status status = ita_matrix_new (n, 1, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n; i++) {
    long double total = 0, entropy = 0;
    for (size_t j = 0; j < k; j++)
      total += x[i * k + j];
    for (size_t j = 0; j < k; j++)
      if (x[i * k + j] > 0) {
        long double probability = x[i * k + j] / total;
        entropy -= probability * logl (probability);
      }
    (*out)->data[i] = total > 0 ? (double)entropy : NAN;
  }
  return ITA_OK;
}
