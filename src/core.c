/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file core.c
    \brief Storage, validation, coordinates and order statistics; no SVD or RNG implementation lives
   in this object.
 */
#include "internal.h"

/* Check that a positive allocation product fits size_t before multiplying dimensions. */
int
ita_product (size_t a, size_t b, size_t bytes)
{
  return bytes && a && b && a <= SIZE_MAX / bytes && b <= SIZE_MAX / bytes / a;
}

/* Validate the complete finite matrix before loops can read or allocate from its dimensions. */
int
ita_valid (const double *x, size_t rows, size_t cols)
{
  if (!x || !ita_product (rows, cols, sizeof (double)))
    return 0;
  for (size_t i = 0; i < rows * cols; ++i)
    if (!isfinite (x[i]))
      return 0;
  return 1;
}

/* Require strictly increasing finite coordinates; duplicated samples make interpolation undefined.
 */
int
ita_axis (const double *t, size_t n)
{
  if (!ita_valid (t, 1, n))
    return 0;
  for (size_t j = 1; j < n; ++j)
    if (!(t[j] > t[j - 1]))
      return 0;
  return 1;
}

/* Validate a finite iteration bound and nonnegative finite stopping tolerances. */
int
ita_control_valid (const ita_control *c)
{
  return c && c->max_iter && isfinite (c->abs_tol) && c->abs_tol >= 0 && isfinite (c->rel_tol) &&
         c->rel_tol >= 0;
}

/* Accumulate a dense inner product in extended precision without allocating a temporary. */
double
ita_dot (const double *x, const double *y, size_t n)
{
  long double sum = 0;
  for (size_t i = 0; i < n; ++i)
    sum += (long double)x[i] * y[i];
  return (double)sum;
}

/* Describe a recoverable library status. */
const char *
ita_status_string (ita_status status)
{
  switch (status) {
  case ITA_OK:
    return "success";
  case ITA_INVALID:
    return "invalid argument";
  case ITA_ALLOC:
    return "allocation failed";
  case ITA_OVERFLOW:
    return "dimension overflow";
  case ITA_RANK:
    return "rank deficient design";
  case ITA_NUMERIC:
    return "numerical failure";
  case ITA_CONVERGENCE:
    return "iteration limit";
  case ITA_INCREASE:
    return "unacceptable objective increase";
  default:
    return "unknown status";
  }
}

/* Construct general iterative stopping controls. */
ita_control
ita_control_default (void)
{
  ita_control c = {1000, 0, 1e-8};
  return c;
}

/* Allocate an independent zero-filled row-major matrix. */
ita_status
ita_matrix_new (size_t rows, size_t cols, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!rows || !cols)
    return ITA_INVALID;
  if (!ita_product (rows, cols, sizeof (double)))
    return ITA_OVERFLOW;
  ita_matrix *m = calloc (1, sizeof (*m));
  if (!m)
    return ITA_ALLOC;
  m->data = calloc (rows * cols, sizeof (double));
  if (!m->data) {
    free (m);
    return ITA_ALLOC;
  }
  m->rows = rows;
  m->cols = cols;
  *out = m;
  return ITA_OK;
}

/* Copy a finite array into an owned matrix. */
ita_status
ita_matrix_copy (const double *x, size_t rows, size_t cols, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, rows, cols))
    return ITA_INVALID;
  ita_status status = ita_matrix_new (rows, cols, out);
  if (status == ITA_OK)
    memcpy ((*out)->data, x, rows * cols * sizeof (double));
  return status;
}

/* Destroy a library-created matrix and its data. */
void
ita_matrix_free (ita_matrix *matrix)
{
  if (matrix) {
    free (matrix->data);
    free (matrix);
  }
}
/* Release a standalone buffer allocated by Itauba. */
void
ita_free (void *pointer)
{
  free (pointer);
}

/* Order finite values for the private quantile sort. */
static int
compare_double (const void *a, const void *b)
{
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
/* Sort caller scratch storage and linearly interpolate an order statistic; no input alias is
 * retained. */
double
ita_quantile (double *scratch, size_t n, double q)
{
  if (!scratch || !n || !isfinite (q) || q < 0 || q > 1)
    return NAN;
  qsort (scratch, n, sizeof (double), compare_double);
  double position = q * (n - 1);
  size_t i = (size_t)position;
  long double fraction = position - i;
  return i + 1 == n ? scratch[i]
                    : (double)((1 - fraction) * scratch[i] + fraction * scratch[i + 1]);
}

/* Resolve an optional physical axis to its explicit sample-index fallback. */
double
ita_coordinate (const double *axis, size_t i)
{
  return axis ? axis[i] : (double)i;
}

/* Interpolation fraction without assuming long double has a wider exponent
   range than double (it need not on every C implementation).
   Calculate an interpolation fraction using scaling when a coordinate span overflows double. */
long double
ita_axis_fraction (double value, double left, double right)
{
  long double numerator = (long double)value - left, denominator = (long double)right - left;
  /* Use the scaled path whenever the double span overflows, even on machines
     with wider long double, so this path is exercised by ordinary tests. */
  double narrow_numerator = value - left, narrow_denominator = right - left;
  if (isfinite (narrow_numerator) && isfinite (narrow_denominator))
    return numerator / denominator;
  double scale = fmax (fabs (left), fmax (fabs (right), fabs (value)));
  long double a = (long double)left / scale, b = (long double)right / scale,
              v = (long double)value / scale;
  return (v - a) / (b - a);
}
