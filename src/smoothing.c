/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file smoothing.c
    \brief Local-linear robust smoothing and natural cubic Reinsch band systems on physical
   coordinates.
 */
#include "itauba/signal.h"
#include "internal.h"

/* Construct robust local-linear smoothing options. */
ita_lowess_options
ita_lowess_default (void)
{
  ita_lowess_options options = {0, 1, {20, 0, 1e-6}};
  return options;
}

/* Fit distance-weighted local lines, expanding rejected robust neighbourhoods only when necessary.
 */
static ita_status
local_linear (const double *y, size_t n, const double *t, size_t q, const double *robust_weights,
              double *f)
{
  size_t start = 0;
  for (size_t j = 0; j < n; ++j) {
    while (start + q < n &&
           fabsl ((long double)t[start] - t[j]) > fabsl ((long double)t[start + q] - t[j]))
      ++start;
    size_t local_start = start, local_q = q;
    long double width, mass, mean_t, mean_y;
    for (;;) {
      width = fmaxl (fabsl ((long double)t[local_start] - t[j]),
                     fabsl ((long double)t[local_start + local_q - 1] - t[j]));
      if (!(width > 0) || !isfinite (width))
        return ITA_NUMERIC;
      mass = mean_t = mean_y = 0;
      for (size_t k = local_start; k < local_start + local_q; ++k) {
        long double u = ((long double)t[k] - t[j]) / width, a = 1 - fabsl (u * u * u);
        long double w = a * a * a * robust_weights[k];
        mass += w;
        mean_t += w * u;
        mean_y += w * y[k];
      }
      if (mass > 0)
        break;
      /* Robust rejection can empty an otherwise valid neighbourhood. Expand
         locally until some retained support enters with positive tricube weight. */
      if (local_q == n)
        return ITA_RANK;
      ++local_q;
      local_start = 0;
      while (local_start + local_q < n && fabsl ((long double)t[local_start] - t[j]) >
                                              fabsl ((long double)t[local_start + local_q] - t[j]))
        ++local_start;
    }
    if (!isfinite (mass))
      return ITA_NUMERIC;
    mean_t /= mass;
    mean_y /= mass;
    long double variance = 0, covariance = 0;
    for (size_t k = local_start; k < local_start + local_q; ++k) {
      long double u = ((long double)t[k] - t[j]) / width, a = 1 - fabsl (u * u * u);
      long double w = a * a * a * robust_weights[k], d = u - mean_t;
      variance += w * d * d;
      covariance += w * d * ((long double)y[k] - mean_y);
    }
    /* One effective coordinate has a well-defined local constant fit. */
    long double value = mean_y;
    if (variance > 64 * LDBL_EPSILON * mass)
      value -= mean_t * covariance / variance;
    f[j] = (double)value;
    if (!isfinite (f[j]))
      return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Fit robust or ordinary LOWESS independently to each signal. */
ita_status
ita_lowess (const double *x, size_t rows, size_t cols, const double *axis,
            const ita_lowess_options *options, ita_matrix **out, ita_report *reports)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_lowess_options defaults = ita_lowess_default ();
  const ita_lowess_options *o = options ? options : &defaults;
  if (cols < 2 || !ita_valid (x, rows, cols) || !ita_axis (axis, cols) ||
      !ita_control_valid (&o->control))
    return ITA_INVALID;
  size_t q = o->neighbours;
  if (!q) {
    q = cols - cols / 3;
    if (q < 3)
      q = cols < 3 ? cols : 3;
  }
  if (q < 2 || q > cols || !ita_product (cols, 3, sizeof (double)))
    return ITA_INVALID;
  double *work = malloc (cols * 3 * sizeof (double));
  if (!work)
    return ITA_ALLOC;
  double *robust = work, *previous = work + cols, *residual = work + 2 * cols;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z), overall = ITA_OK;
  if (status != ITA_OK) {
    free (work);
    return status;
  }
  for (size_t i = 0; i < rows; ++i) {
    const double *y = x + i * cols;
    double *f = z->data + i * cols;
    ita_report report = {ITA_STOP_LIMIT, 0, INFINITY};
    for (size_t j = 0; j < cols; ++j) {
      robust[j] = 1;
      previous[j] = y[j];
    }
    size_t limit = o->robust ? o->control.max_iter : 1;
    status = ITA_CONVERGENCE;
    for (size_t iter = 0; iter < limit; ++iter) {
      status = local_linear (y, cols, axis, q, robust, f);
      if (status != ITA_OK) {
        report.reason = ITA_STOP_NUMERIC;
        break;
      }
      long double objective = 0, movement = 0, norm = 0;
      for (size_t j = 0; j < cols; ++j) {
        long double r = (long double)y[j] - f[j];
        objective += r * r;
        movement = fmaxl (movement, fabsl ((long double)f[j] - previous[j]));
        norm = fmaxl (norm, fabsl (previous[j]));
        residual[j] = (double)fabsl (r);
        previous[j] = f[j];
      }
      report.iterations = iter + 1;
      report.objective = (double)objective;
      if (!isfinite (report.objective) || !ita_valid (residual, 1, cols)) {
        status = ITA_NUMERIC;
        report.reason = ITA_STOP_NUMERIC;
        break;
      }
      if (!o->robust) {
        report.reason = ITA_STOP_DIRECT;
        break;
      }
      if (o->control.abs_tol > 0 && movement <= o->control.abs_tol) {
        report.reason = ITA_STOP_ABSOLUTE;
        break;
      }
      if (iter && o->control.rel_tol > 0 &&
          movement <= o->control.rel_tol * fmaxl (norm, DBL_MIN)) {
        report.reason = ITA_STOP_RELATIVE;
        break;
      }
      long double scale = 6 * (long double)ita_quantile (residual, cols, .5);
      for (size_t j = 0; j < cols; ++j) {
        long double r = fabsl ((long double)y[j] - f[j]);
        if (!(scale > 0))
          robust[j] = r == 0 ? 1 : 0;
        else {
          long double u = r / scale, a = u < 1 ? 1 - u * u : 0;
          robust[j] = (double)(a * a);
        }
      }
      status = ITA_CONVERGENCE;
    }
    if (reports)
      reports[i] = report;
    if (status == ITA_CONVERGENCE)
      overall = ITA_CONVERGENCE;
    else if (status != ITA_OK) {
      free (work);
      ita_matrix_free (z);
      return status;
    }
  }
  free (work);
  *out = z;
  return overall;
}

/* Natural cubic curvature: Q has n rows, n-2 columns and three nonzero
   coefficients in each column. R is tridiagonal. The following band factors
   use long double to reduce cancellation on uneven physical axes.
   Return one nonzero divided-difference operator entry without materialising the sparse operator.
 */
static long double
q_entry (const long double *h, size_t row, size_t column)
{
  if (row == column)
    return 1 / h[column];
  if (row == column + 1)
    return -1 / h[column] - 1 / h[column + 1];
  if (row == column + 2)
    return 1 / h[column + 1];
  return 0;
}

/* Factor a symmetric bandwidth-two positive-definite system in place. */
static ita_status
band_factor (long double *diagonal, long double *one, long double *two, size_t n)
{
  for (size_t j = 0; j < n; ++j) {
    if (j >= 2)
      two[j] /= diagonal[j - 2];
    if (j >= 1)
      one[j] = (one[j] - (j >= 2 ? two[j] * diagonal[j - 2] * one[j - 1] : 0)) / diagonal[j - 1];
    if (j >= 1)
      diagonal[j] -= one[j] * one[j] * diagonal[j - 1];
    if (j >= 2)
      diagonal[j] -= two[j] * two[j] * diagonal[j - 2];
    if (!(diagonal[j] > 0) || !isfinite (diagonal[j]))
      return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Apply forward/diagonal/back substitution using the retained band factor. */
static ita_status
band_solve (const long double *diagonal, const long double *one, const long double *two, size_t n,
            long double *rhs)
{
  for (size_t j = 0; j < n; ++j) {
    if (j >= 1)
      rhs[j] -= one[j] * rhs[j - 1];
    if (j >= 2)
      rhs[j] -= two[j] * rhs[j - 2];
  }
  for (size_t j = 0; j < n; ++j)
    rhs[j] /= diagonal[j];
  for (size_t j = n; j-- > 0;) {
    if (j + 1 < n)
      rhs[j] -= one[j + 1] * rhs[j + 1];
    if (j + 2 < n)
      rhs[j] -= two[j + 2] * rhs[j + 2];
    if (!isfinite (rhs[j]))
      return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Destroy a fitted spline and all retained arrays. */
void
ita_spline_free (ita_spline *spline)
{
  if (spline) {
    free (spline->axis);
    free (spline->fitted);
    free (spline->second_derivatives);
    free (spline->objective);
    free (spline);
  }
}

/* Fit reusable natural cubic smoothing splines on physical knots.
   Construct the banded Reinsch system once per knot/weight set, solve every row, then retain fitted
   ordinates and natural-boundary second derivatives for reuse. */
ita_status
ita_spline_fit (const double *x, size_t rows, size_t cols, const double *axis,
                const double *weights, double lambda, ita_spline **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (cols < 2 || !ita_valid (x, rows, cols) || !ita_axis (axis, cols) || !isfinite (lambda) ||
      lambda < 0 || (weights && !ita_valid (weights, 1, cols)))
    return ITA_INVALID;
  if (weights)
    for (size_t j = 0; j < cols; ++j)
      if (!(weights[j] > 0))
        return ITA_INVALID;
  if (!ita_product (cols, 5, sizeof (long double)))
    return ITA_OVERFLOW;
  ita_spline *z = calloc (1, sizeof (*z));
  if (!z)
    return ITA_ALLOC;
  z->rows = rows;
  z->cols = cols;
  z->axis = malloc (cols * sizeof (double));
  z->fitted = malloc (rows * cols * sizeof (double));
  z->second_derivatives = calloc (rows * cols, sizeof (double));
  z->objective = calloc (rows, sizeof (double));
  long double *work = calloc (cols * 5, sizeof (long double));
  if (!z->axis || !z->fitted || !z->second_derivatives || !z->objective || !work) {
    ita_spline_free (z);
    free (work);
    return ITA_ALLOC;
  }
  memcpy (z->axis, axis, cols * sizeof (double));
  long double *h = work, *diagonal = work + cols, *one = work + 2 * cols, *two = work + 3 * cols,
              *rhs = work + 4 * cols;
  for (size_t j = 0; j + 1 < cols; ++j) {
    h[j] = (long double)axis[j + 1] - axis[j];
    if (!(h[j] > 0) || !isfinite (h[j])) {
      ita_spline_free (z);
      free (work);
      return ITA_NUMERIC;
    }
  }
  size_t n = cols - 2;
  for (size_t j = 0; j < n; ++j) {
    diagonal[j] = h[j] / 3 + h[j + 1] / 3;
    for (size_t r = j; r <= j + 2; ++r) {
      long double q = q_entry (h, r, j), w = weights ? weights[r] : 1;
      diagonal[j] += lambda * q * q / w;
    }
    if (j >= 1) {
      one[j] = h[j] / 6;
      for (size_t r = j; r <= j + 1; ++r)
        one[j] += lambda * q_entry (h, r, j) * q_entry (h, r, j - 1) / (weights ? weights[r] : 1);
    }
    if (j >= 2)
      two[j] = lambda * q_entry (h, j, j) * q_entry (h, j, j - 2) / (weights ? weights[j] : 1);
  }
  ita_status status = band_factor (diagonal, one, two, n);
  for (size_t i = 0; status == ITA_OK && i < rows; ++i) {
    const double *y = x + i * cols;
    for (size_t j = 0; j < n; ++j)
      rhs[j] =
          ((long double)y[j + 2] - y[j + 1]) / h[j + 1] - ((long double)y[j + 1] - y[j]) / h[j];
    status = band_solve (diagonal, one, two, n, rhs);
    if (status != ITA_OK)
      break;
    for (size_t j = 0; j < n; ++j)
      z->second_derivatives[i * cols + j + 1] = (double)rhs[j];
    long double objective = 0;
    for (size_t j = 0; j < cols; ++j) {
      long double qm = 0;
      size_t first = j >= 2 ? j - 2 : 0, last = j < n ? j : n;
      for (size_t k = first; k <= last && k < n; ++k)
        qm += q_entry (h, j, k) * rhs[k];
      long double residual = lambda * qm / (weights ? weights[j] : 1);
      z->fitted[i * cols + j] = (double)((long double)y[j] - residual);
      objective += (weights ? weights[j] : 1) * residual * residual;
    }
    for (size_t j = 0; j + 1 < cols; ++j) {
      long double left = j ? rhs[j - 1] : 0, right = j + 1 < cols - 1 ? rhs[j] : 0;
      objective += lambda * h[j] * (left * left + left * right + right * right) / 3;
    }
    z->objective[i] = (double)objective;
    if (!isfinite (z->objective[i]))
      status = ITA_NUMERIC;
  }
  free (work);
  if (status == ITA_OK &&
      (!ita_valid (z->fitted, rows, cols) || !ita_valid (z->second_derivatives, rows, cols)))
    status = ITA_NUMERIC;
  if (status != ITA_OK) {
    ita_spline_free (z);
    return status;
  }
  *out = z;
  return ITA_OK;
}

/* Evaluate a retained spline or its physical derivatives. */
ita_status
ita_spline_evaluate (const ita_spline *spline, const double *new_axis, size_t new_cols,
                     size_t derivative, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!spline || spline->cols < 2 || !ita_axis (spline->axis, spline->cols) ||
      !ita_valid (spline->fitted, spline->rows, spline->cols) ||
      !ita_valid (spline->second_derivatives, spline->rows, spline->cols) ||
      !ita_axis (new_axis, new_cols) || derivative > 3 || new_axis[0] < spline->axis[0] ||
      new_axis[new_cols - 1] > spline->axis[spline->cols - 1])
    return ITA_INVALID;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (spline->rows, new_cols, &z);
  if (status != ITA_OK)
    return status;
  size_t left = 0, n = spline->cols;
  for (size_t j = 0; j < new_cols; ++j) {
    while (left + 2 < n && new_axis[j] >= spline->axis[left + 1])
      ++left;
    long double h = (long double)spline->axis[left + 1] - spline->axis[left];
    if (!(h > 0) || !isfinite (h)) {
      ita_matrix_free (z);
      return ITA_NUMERIC;
    }
    long double a = ((long double)spline->axis[left + 1] - new_axis[j]) / h, b = 1 - a;
    for (size_t i = 0; i < spline->rows; ++i) {
      long double yl = spline->fitted[i * n + left], yr = spline->fitted[i * n + left + 1];
      long double ml = spline->second_derivatives[i * n + left],
                  mr = spline->second_derivatives[i * n + left + 1], value;
      if (!derivative)
        value = a * yl + b * yr + h * (h * ((a * a * a - a) * ml + (b * b * b - b) * mr)) / 6;
      else if (derivative == 1)
        value = (yr - yl) / h + h * ((1 - 3 * a * a) * ml + (3 * b * b - 1) * mr) / 6;
      else if (derivative == 2)
        value = a * ml + b * mr;
      else
        value = (mr - ml) / h;
      z->data[i * new_cols + j] = (double)value;
      if (!isfinite (z->data[i * new_cols + j])) {
        ita_matrix_free (z);
        return ITA_NUMERIC;
      }
    }
  }
  *out = z;
  return ITA_OK;
}

/* Allocate smoothed values at the original knot coordinates. */
ita_status
ita_spline_smooth (const double *x, size_t rows, size_t cols, const double *axis,
                   const double *weights, double lambda, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_spline *spline = NULL;
  ita_status status = ita_spline_fit (x, rows, cols, axis, weights, lambda, &spline);
  if (status == ITA_OK)
    status = ita_matrix_copy (spline->fitted, rows, cols, out);
  ita_spline_free (spline);
  return status;
}

/* Construct the dense exact natural-spline roughness matrix. */
ita_status
ita_spline_penalty (const double *axis, size_t cols, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (cols < 2 || !ita_axis (axis, cols))
    return ITA_INVALID;
  if (!ita_product (cols, 5, sizeof (long double)))
    return ITA_OVERFLOW;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (cols, cols, &z);
  if (status != ITA_OK)
    return status;
  long double *work = calloc (cols * 5, sizeof (long double));
  if (!work) {
    ita_matrix_free (z);
    return ITA_ALLOC;
  }
  long double *h = work, *diagonal = work + cols, *one = work + 2 * cols, *two = work + 3 * cols,
              *rhs = work + 4 * cols;
  size_t n = cols - 2;
  for (size_t j = 0; j + 1 < cols; ++j) {
    h[j] = (long double)axis[j + 1] - axis[j];
    if (!(h[j] > 0) || !isfinite (h[j])) {
      ita_matrix_free (z);
      free (work);
      return ITA_NUMERIC;
    }
  }
  for (size_t j = 0; j < n; ++j) {
    diagonal[j] = h[j] / 3 + h[j + 1] / 3;
    if (j)
      one[j] = h[j] / 6;
  }
  status = band_factor (diagonal, one, two, n);
  for (size_t j = 0; status == ITA_OK && j < cols; ++j) {
    for (size_t k = 0; k < n; ++k)
      rhs[k] = q_entry (h, j, k);
    status = band_solve (diagonal, one, two, n, rhs);
    for (size_t i = 0; status == ITA_OK && i < cols; ++i) {
      long double value = 0;
      size_t first = i >= 2 ? i - 2 : 0, last = i < n ? i : n;
      for (size_t k = first; k <= last && k < n; ++k)
        value += q_entry (h, i, k) * rhs[k];
      z->data[i * cols + j] = (double)value;
      if (!isfinite (z->data[i * cols + j]))
        status = ITA_NUMERIC;
    }
  }
  free (work);
  if (status != ITA_OK) {
    ita_matrix_free (z);
    return status;
  }
  /* Restore exact symmetry after independent floating-point column solves. */
  for (size_t i = 0; i < cols; ++i)
    for (size_t j = 0; j < i; ++j) {
      double average = (double)(((long double)z->data[i * cols + j] + z->data[j * cols + i]) / 2);
      z->data[i * cols + j] = z->data[j * cols + i] = average;
    }
  *out = z;
  return ITA_OK;
}
