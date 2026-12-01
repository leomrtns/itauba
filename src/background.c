/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file background.c
    \brief Across-row/background decompositions and coordinate-based subtraction; no persistent
   dataset object.
 */
#include "itauba/signal.h"
#include "internal.h"

/* Subtract each variable's across-observation quantile. */
ita_status
ita_subtract_percentile (const double *x, size_t rows, size_t cols, double q, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || !isfinite (q) || q < 0 || q > 1)
    return ITA_INVALID;
  double *scratch = malloc (rows * sizeof (double));
  if (!scratch)
    return ITA_ALLOC;
  ita_status status = ita_matrix_new (rows, cols, out);
  if (status == ITA_OK)
    for (size_t j = 0; j < cols; ++j) {
      for (size_t i = 0; i < rows; ++i)
        scratch[i] = x[i * cols + j];
      double level = ita_quantile (scratch, rows, q);
      for (size_t i = 0; i < rows; ++i)
        (*out)->data[i * cols + j] = x[i * cols + j] - level;
    }
  free (scratch);
  if (status == ITA_OK && !ita_valid ((*out)->data, rows, cols)) {
    ita_matrix_free (*out);
    *out = NULL;
    return ITA_NUMERIC;
  }
  return status;
}

/* Remove a fitted additive polynomial and divide by reference amplitude. */
ita_status
ita_emsc (const double *x, size_t rows, size_t cols, const double *axis, const double *reference,
          size_t order, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || cols < 2 || (axis && !ita_axis (axis, cols)) ||
      order >= cols - 1 || (reference && !ita_valid (reference, 1, cols)))
    return ITA_INVALID;
  size_t p = order + 2;
  if (!ita_product (cols, p, sizeof (double)))
    return ITA_OVERFLOW;
  double *design = malloc (cols * p * sizeof (double)), *beta = malloc (p * sizeof (double));
  if (!design || !beta) {
    free (design);
    free (beta);
    return ITA_ALLOC;
  }
  for (size_t j = 0; j < cols; ++j) {
    long double mean = 0;
    if (!reference)
      for (size_t i = 0; i < rows; ++i)
        mean += x[i * cols + j] / (long double)rows;
    design[j * p] = reference ? reference[j] : (double)mean;
    double t = (double)(2 * ita_axis_fraction (ita_coordinate (axis, j), ita_coordinate (axis, 0),
                                               ita_coordinate (axis, cols - 1)) -
                        1),
           power = 1;
    for (size_t h = 1; h < p; ++h) {
      design[j * p + h] = power;
      power *= t;
    }
  }
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z);
  for (size_t i = 0; status == ITA_OK && i < rows; ++i) {
    status = ita_lstsq (design, cols, p, x + i * cols, beta);
    if (status != ITA_OK)
      break;
    if (fabs (beta[0]) <= 64 * DBL_EPSILON) {
      status = ITA_NUMERIC;
      break;
    }
    for (size_t j = 0; j < cols; ++j) {
      double additive = ita_dot (design + j * p + 1, beta + 1, p - 1);
      z->data[i * cols + j] = (x[i * cols + j] - additive) / beta[0];
    }
  }
  free (design);
  free (beta);
  if (status == ITA_OK && !ita_valid (z->data, rows, cols))
    status = ITA_NUMERIC;
  if (status != ITA_OK) {
    ita_matrix_free (z);
    return status;
  }
  *out = z;
  return ITA_OK;
}

/* Destroy a median-polish decomposition. */
void
ita_polish_free (ita_polish *result)
{
  if (result) {
    ita_matrix_free (result->residual);
    free (result->row_effects);
    free (result->column_effects);
    free (result);
  }
}

/* Decompose a matrix into row effects, column effects and residuals. */
ita_status
ita_median_polish (const double *x, size_t rows, size_t cols, const ita_control *control,
                   ita_polish **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_control defaults = ita_control_default ();
  const ita_control *c = control ? control : &defaults;
  if (!ita_valid (x, rows, cols) || !ita_control_valid (c))
    return ITA_INVALID;
  ita_polish *z = calloc (1, sizeof (*z));
  if (!z)
    return ITA_ALLOC;
  ita_status status = ita_matrix_copy (x, rows, cols, &z->residual);
  z->row_effects = calloc (rows, sizeof (double));
  z->column_effects = calloc (cols, sizeof (double));
  double *scratch = malloc ((rows > cols ? rows : cols) * sizeof (double));
  if (status != ITA_OK || !z->row_effects || !z->column_effects || !scratch) {
    ita_polish_free (z);
    free (scratch);
    return status == ITA_OK ? ITA_ALLOC : status;
  }
  z->report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  double old = INFINITY;
  status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < c->max_iter; ++iter) {
    double movement = 0, objective = 0;
    for (size_t i = 0; i < rows; ++i) {
      memcpy (scratch, z->residual->data + i * cols, cols * sizeof (double));
      double median = ita_quantile (scratch, cols, .5);
      z->row_effects[i] += median;
      movement = fmax (movement, fabs (median));
      for (size_t j = 0; j < cols; ++j)
        z->residual->data[i * cols + j] -= median;
    }
    for (size_t j = 0; j < cols; ++j) {
      for (size_t i = 0; i < rows; ++i)
        scratch[i] = z->residual->data[i * cols + j];
      double median = ita_quantile (scratch, rows, .5);
      z->column_effects[j] += median;
      movement = fmax (movement, fabs (median));
      for (size_t i = 0; i < rows; ++i)
        z->residual->data[i * cols + j] -= median;
    }
    for (size_t j = 0; j < rows * cols; ++j)
      objective += fabs (z->residual->data[j]);
    z->report.iterations = iter + 1;
    z->report.objective = objective;
    if (!isfinite (objective)) {
      status = ITA_NUMERIC;
      z->report.reason = ITA_STOP_NUMERIC;
      break;
    }
    if (iter && objective > old + 1e-10 * fmax (1, old)) {
      status = ITA_INCREASE;
      z->report.reason = ITA_STOP_INCREASE;
      break;
    }
    if (c->abs_tol > 0 && movement <= c->abs_tol) {
      status = ITA_OK;
      z->report.reason = ITA_STOP_ABSOLUTE;
      break;
    }
    if (c->rel_tol > 0 && iter && old >= objective &&
        old - objective <= c->rel_tol * fmax (old, DBL_MIN)) {
      status = ITA_OK;
      z->report.reason = ITA_STOP_RELATIVE;
      break;
    }
    old = objective;
  }
  free (scratch);
  if (!ita_valid (z->row_effects, 1, rows) || !ita_valid (z->column_effects, 1, cols) ||
      !ita_valid (z->residual->data, rows, cols)) {
    status = ITA_NUMERIC;
    z->report.reason = ITA_STOP_NUMERIC;
  }
  if (status == ITA_NUMERIC) {
    ita_polish_free (z);
    return status;
  }
  *out = z;
  return status;
}

/* Subtract explicitly supplied weighted neighbouring signals. */
ita_status
ita_local_background (const double *x, size_t rows, size_t cols, const size_t *neighbours,
                      const double *weights, size_t k, double strength, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || !neighbours || !k || !ita_product (rows, k, sizeof (size_t)) ||
      !isfinite (strength) || strength < 0 || (weights && !ita_valid (weights, rows, k)))
    return ITA_INVALID;
  for (size_t i = 0; i < rows; ++i) {
    long double sum = 0;
    for (size_t h = 0; h < k; ++h) {
      if (neighbours[i * k + h] >= rows || (weights && weights[i * k + h] < 0))
        return ITA_INVALID;
      sum += weights ? weights[i * k + h] : 1;
    }
    if (!(sum > 0))
      return ITA_INVALID;
  }
  ita_status status = ita_matrix_new (rows, cols, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < rows; ++i) {
    long double sum = 0;
    for (size_t h = 0; h < k; ++h)
      sum += weights ? weights[i * k + h] : 1;
    for (size_t j = 0; j < cols; ++j) {
      long double level = 0;
      for (size_t h = 0; h < k; ++h)
        level += (weights ? weights[i * k + h] : 1) / sum * x[neighbours[i * k + h] * cols + j];
      (*out)->data[i * cols + j] = (double)((long double)x[i * cols + j] - strength * level);
    }
  }
  if (!ita_valid ((*out)->data, rows, cols)) {
    ita_matrix_free (*out);
    *out = NULL;
    return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Find background neighbours in a general Euclidean coordinate space. */
ita_status
ita_local_background_coords (const double *x, size_t rows, size_t cols, const double *coordinates,
                             size_t dimensions, const unsigned char *background, size_t k,
                             int weighted, double strength, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols) || !ita_valid (coordinates, rows, dimensions) || !background ||
      !k || k > rows || !ita_product (rows, k, sizeof (double)))
    return ITA_INVALID;
  size_t available = 0;
  for (size_t i = 0; i < rows; ++i)
    available += background[i] != 0;
  if (k > available)
    return ITA_INVALID;
  size_t *ids = malloc (rows * k * sizeof (size_t));
  double *weights = malloc (rows * k * sizeof (double));
  double *distance = malloc (rows * sizeof (double));
  if (!ids || !weights || !distance) {
    free (ids);
    free (weights);
    free (distance);
    return ITA_ALLOC;
  }
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < rows; ++j) {
      distance[j] = INFINITY;
      if (background[j]) {
        distance[j] = 0;
        for (size_t d = 0; d < dimensions; ++d)
          distance[j] = hypot (distance[j],
                               coordinates[i * dimensions + d] - coordinates[j * dimensions + d]);
      }
    }
    size_t zeroes = 0;
    double nearest = INFINITY;
    for (size_t h = 0; h < k; ++h) {
      size_t best = 0;
      for (size_t j = 1; j < rows; ++j)
        if (distance[j] < distance[best])
          best = j;
      if (!isfinite (distance[best])) {
        free (ids);
        free (weights);
        free (distance);
        return ITA_NUMERIC;
      }
      if (!h)
        nearest = distance[best];
      ids[i * k + h] = best;
      weights[i * k + h] = distance[best];
      zeroes += distance[best] == 0;
      distance[best] = INFINITY;
    }
    for (size_t h = 0; h < k; ++h)
      weights[i * k + h] = !weighted ? 1
                           : zeroes  ? (weights[i * k + h] == 0 ? 1 : 0)
                                     : nearest / weights[i * k + h];
  }
  ita_status status = ita_local_background (x, rows, cols, ids, weights, k, strength, out);
  free (ids);
  free (weights);
  free (distance);
  return status;
}
