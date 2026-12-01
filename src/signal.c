/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file signal.c
    \brief Row-wise normalisation, interpolation, differences, SG and spike repair. See signal.h for
   public contracts.
 */
#include "itauba/signal.h"
#include "internal.h"

/* Normalise each signal into caller-owned output storage. */
ita_status
ita_normalise_into (const double *x, size_t rows, size_t cols, ita_normalisation method,
                    const double *axis, double *out)
{
  if (!out || !ita_valid (x, rows, cols) || method < ITA_NORM_AREA || method > ITA_NORM_ZSCORE)
    return ITA_INVALID;
  if (method == ITA_NORM_AREA && (cols < 2 || !ita_axis (axis, cols)))
    return ITA_INVALID;
  for (size_t i = 0; i < rows; ++i) {
    const double *v = x + i * cols;
    double *z = out + i * cols, offset = 0, scale = 0;
    long double sum = 0;
    if (method == ITA_NORM_RANGE || method == ITA_NORM_ZERO) {
      offset = v[0];
      for (size_t j = 1; j < cols; ++j)
        if (v[j] < offset)
          offset = v[j];
    }
    if (method == ITA_NORM_ZSCORE) {
      for (size_t j = 0; j < cols; ++j)
        sum += v[j];
      offset = (double)(sum / cols);
    }
    for (size_t j = 0; j < cols; ++j)
      z[j] = v[j] - offset;
    switch (method) {
    case ITA_NORM_ZERO:
      scale = 1;
      break;
    case ITA_NORM_RANGE:
      for (size_t j = 0; j < cols; ++j)
        scale = fmax (scale, z[j]);
      break;
    case ITA_NORM_VECTOR:
      for (size_t j = 0; j < cols; ++j)
        scale = hypot (scale, z[j]);
      break;
    case ITA_NORM_ZSCORE:
      for (size_t j = 0; j < cols; ++j)
        scale = hypot (scale, z[j]);
      scale /= sqrt ((double)cols);
      break;
    case ITA_NORM_AREA:
      sum = 0;
      for (size_t j = 1; j < cols; ++j)
        sum += ((long double)z[j - 1] + z[j]) * ((long double)axis[j] - axis[j - 1]) / 2;
      scale = (double)sum;
      break;
    default:
      sum = 0;
      for (size_t j = 0; j < cols; ++j)
        sum += z[j];
      scale = (double)(method == ITA_NORM_MEAN ? sum / cols : sum);
    }
    if (!isfinite (scale))
      return ITA_NUMERIC;
    if (scale == 0) {
      for (size_t j = 0; j < cols; ++j)
        if (z[j] != 0)
          return ITA_NUMERIC;
    } else
      for (size_t j = 0; j < cols; ++j) {
        z[j] /= scale;
        if (!isfinite (z[j]))
          return ITA_NUMERIC;
      }
  }
  return ITA_OK;
}

/* Allocate a normalised copy of each signal. */
ita_status
ita_normalise (const double *x, size_t rows, size_t cols, ita_normalisation method,
               const double *axis, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z);
  if (status == ITA_OK)
    status = ita_normalise_into (x, rows, cols, method, axis, z->data);
  if (status != ITA_OK) {
    ita_matrix_free (z);
    return status;
  }
  *out = z;
  return ITA_OK;
}

/* Interpolate every row onto a new physical axis. */
ita_status
ita_resample (const double *x, size_t rows, size_t cols, const double *axis, const double *new_axis,
              size_t new_cols, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || cols < 2 || new_cols < 1 || !ita_axis (axis, cols) ||
      !ita_axis (new_axis, new_cols) || new_axis[0] < axis[0] ||
      new_axis[new_cols - 1] > axis[cols - 1])
    return ITA_INVALID;
  ita_status status = ita_matrix_new (rows, new_cols, out);
  if (status != ITA_OK)
    return status;
  size_t left = 0;
  for (size_t j = 0; j < new_cols; ++j) {
    while (left + 2 < cols && axis[left + 1] < new_axis[j])
      ++left;
    long double f = ita_axis_fraction (new_axis[j], axis[left], axis[left + 1]);
    for (size_t i = 0; i < rows; ++i)
      (*out)->data[i * new_cols + j] =
          (double)((1 - f) * x[i * cols + left] + f * x[i * cols + left + 1]);
  }
  if (!ita_valid ((*out)->data, rows, new_cols)) {
    ita_matrix_free (*out);
    *out = NULL;
    return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Calculate adjacent unscaled sample differences. */
ita_status
ita_difference (const double *x, size_t rows, size_t cols, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (cols < 2 || !ita_valid (x, rows, cols))
    return ITA_INVALID;
  ita_status status = ita_matrix_new (rows, cols - 1, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j + 1 < cols; ++j)
      (*out)->data[i * (cols - 1) + j] = x[i * cols + j + 1] - x[i * cols + j];
  if (!ita_valid ((*out)->data, rows, cols - 1)) {
    ita_matrix_free (*out);
    *out = NULL;
    return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Smooth or differentiate signals with local polynomial fits. */
ita_status
ita_savgol (const double *x, size_t rows, size_t cols, const double *axis, size_t window,
            size_t order, size_t derivative, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || !ita_axis (axis, cols) || window < 3 || !(window % 2) ||
      window > cols || order >= window || derivative > order)
    return ITA_INVALID;
  double delta = axis[1] - axis[0];
  if (!isfinite (delta))
    return ITA_NUMERIC;
  for (size_t j = 2; j < cols; ++j)
    if (fabs ((axis[j] - axis[j - 1]) - delta) > 1e-7 * fabs (delta))
      return ITA_INVALID;
  if (!ita_product (window, order + 1, sizeof (double)))
    return ITA_OVERFLOW;
  double *design = malloc (window * (order + 1) * sizeof (double));
  double *beta = malloc ((order + 1) * sizeof (double));
  if (!design || !beta) {
    free (design);
    free (beta);
    return ITA_ALLOC;
  }
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z);
  double unit = (double)(window / 2), multiplier = 1;
  for (size_t d = 1; d <= derivative; ++d)
    multiplier *= d / (unit * delta);
  for (size_t j = 0; status == ITA_OK && j < cols; ++j) {
    size_t start = j < window / 2 ? 0 : j - window / 2;
    if (start > cols - window)
      start = cols - window;
    for (size_t r = 0; r < window; ++r) {
      double v = ((double)(start + r) - (double)j) / unit, power = 1;
      for (size_t p = 0; p <= order; ++p) {
        design[r * (order + 1) + p] = power;
        power *= v;
      }
    }
    for (size_t i = 0; status == ITA_OK && i < rows; ++i) {
      status = ita_lstsq (design, window, order + 1, x + i * cols + start, beta);
      if (status == ITA_OK) {
        z->data[i * cols + j] = beta[derivative] * multiplier;
        if (!isfinite (z->data[i * cols + j]))
          status = ITA_NUMERIC;
      }
    }
  }
  free (design);
  free (beta);
  if (status != ITA_OK) {
    ita_matrix_free (z);
    return status;
  }
  *out = z;
  return ITA_OK;
}

/* Detect and interpolate narrow positive interior spikes. */
ita_status
ita_despike (const double *x, size_t rows, size_t cols, const double *axis, size_t window,
             size_t max_width, double threshold, ita_matrix **out, unsigned char **mask)
{
  if (!out || !mask)
    return ITA_INVALID;
  *out = NULL;
  *mask = NULL;
  if (!ita_valid (x, rows, cols) || (axis && !ita_axis (axis, cols)) || window < 3 ||
      !(window % 2) || window > cols || !max_width || max_width >= window || !(threshold > 0) ||
      !isfinite (threshold))
    return ITA_INVALID;
  double *scratch = malloc (cols * sizeof (double));
  unsigned char *flags = calloc (rows * cols, 1), *candidate = calloc (cols, 1);
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_copy (x, rows, cols, &z);
  if (!scratch || !flags || !candidate || status != ITA_OK) {
    free (scratch);
    free (flags);
    free (candidate);
    ita_matrix_free (z);
    return status == ITA_OK ? ITA_ALLOC : status;
  }
  for (size_t i = 0; i < rows; ++i) {
    const double *v = x + i * cols;
    double amplitude = 1;
    for (size_t j = 0; j < cols; ++j)
      amplitude = fmax (amplitude, fabs (v[j]));
    for (size_t j = 0; j + 1 < cols; ++j)
      scratch[j] = v[j + 1] - v[j];
    if (!ita_valid (scratch, 1, cols - 1)) {
      status = ITA_NUMERIC;
      break;
    }
    double centre = ita_quantile (scratch, cols - 1, .5);
    for (size_t j = 0; j + 1 < cols; ++j)
      scratch[j] = fabs (v[j + 1] - v[j] - centre);
    if (!ita_valid (scratch, 1, cols - 1)) {
      status = ITA_NUMERIC;
      break;
    }
    double scale =
        fmax (1.4826 * ita_quantile (scratch, cols - 1, .5) / sqrt (2), 1e-10 * amplitude);
    if (!isfinite (scale)) {
      status = ITA_NUMERIC;
      break;
    }
    for (size_t j = 0; j < cols; ++j) {
      for (size_t h = 0; h < window; ++h) {
        size_t index;
        if (h < window / 2 && j < window / 2 - h)
          index = 0;
        else {
          index = h < window / 2 ? j - (window / 2 - h) : j + (h - window / 2);
          if (index >= cols)
            index = cols - 1;
        }
        scratch[h] = v[index];
      }
      candidate[j] =
          (long double)v[j] - ita_quantile (scratch, window, .5) > (long double)threshold * scale;
    }
    size_t j = 0;
    while (j < cols) {
      if (!candidate[j]) {
        ++j;
        continue;
      }
      size_t start = j;
      while (j < cols && candidate[j])
        ++j;
      if (start && j < cols && j - start <= max_width)
        for (size_t h = start; h < j; ++h) {
          long double f = ita_axis_fraction (
              ita_coordinate (axis, h), ita_coordinate (axis, start - 1), ita_coordinate (axis, j));
          z->data[i * cols + h] = (double)((1 - f) * v[start - 1] + f * v[j]);
          flags[i * cols + h] = 1;
        }
    }
  }
  free (scratch);
  free (candidate);
  if (status != ITA_OK) {
    ita_matrix_free (z);
    free (flags);
    return status;
  }
  *out = z;
  *mask = flags;
  if (!ita_valid (z->data, rows, cols)) {
    ita_matrix_free (z);
    free (flags);
    *out = NULL;
    *mask = NULL;
    return ITA_NUMERIC;
  }
  return ITA_OK;
}
