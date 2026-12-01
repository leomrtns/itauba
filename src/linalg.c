/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file linalg.c
    \brief Dense QR/SVD kernels, separated from storage so static callers can avoid decomposition
   code.
 */
#include "internal.h"

/* Solve a full-column-rank least-squares problem by pivoted QR. */
ita_status
ita_lstsq (const double *a, size_t m, size_t n, const double *y, double *x)
{
  if (!x || m < n || !ita_valid (a, m, n) || !ita_valid (y, m, 1))
    return ITA_INVALID;
  double scale = 0;
  /* Scale both sides equally before pivoting, preserving coefficients while
     avoiding needless overflow in column norms. q will store R and reflectors. */
  for (size_t j = 0; j < m * n; ++j)
    scale = fmax (scale, fabs (a[j]));
  if (!scale)
    return ITA_RANK;
  double *q = malloc (m * n * sizeof (double)), *b = malloc (m * sizeof (double));
  double *z = calloc (n, sizeof (double));
  size_t *permutation = malloc (n * sizeof (size_t));
  ita_status status = ITA_OK;
  if (!q || !b || !z || !permutation) {
    status = ITA_ALLOC;
    goto done;
  }
  for (size_t j = 0; j < m * n; ++j)
    q[j] = a[j] / scale;
  for (size_t j = 0; j < m; ++j) {
    b[j] = y[j] / scale;
    if (!isfinite (b[j])) {
      status = ITA_NUMERIC;
      goto done;
    }
  }
  for (size_t j = 0; j < n; ++j)
    permutation[j] = j;
  double leading = 0;
  /* Recompute trailing column norms instead of downdating inaccurate near-zero
     norms. permutation records which original coefficient each column represents. */
  for (size_t j = 0; j < n; ++j) {
    size_t pivot = j;
    double norm = 0;
    for (size_t col = j; col < n; ++col) {
      double candidate = 0;
      for (size_t row = j; row < m; ++row)
        candidate = hypot (candidate, q[row * n + col]);
      if (candidate > norm) {
        norm = candidate;
        pivot = col;
      }
    }
    if (!j)
      leading = norm;
    if (norm <= leading * 16 * DBL_EPSILON * fmax ((double)m, (double)n)) {
      status = ITA_RANK;
      goto done;
    }
    if (pivot != j) {
      size_t index = permutation[j];
      permutation[j] = permutation[pivot];
      permutation[pivot] = index;
      for (size_t row = 0; row < m; ++row) {
        double value = q[row * n + j];
        q[row * n + j] = q[row * n + pivot];
        q[row * n + pivot] = value;
      }
    }
    /* The sign avoids cancellation when constructing the Householder vector.
       Apply the same reflector to the remaining design and response. */
    double alpha = q[j * n + j], beta = -copysign (norm, alpha);
    double tau = (beta - alpha) / beta, divisor = alpha - beta;
    q[j * n + j] = beta;
    for (size_t row = j + 1; row < m; ++row)
      q[row * n + j] /= divisor;
    for (size_t col = j + 1; col < n; ++col) {
      long double dot = q[j * n + col];
      for (size_t row = j + 1; row < m; ++row)
        dot += (long double)q[row * n + j] * q[row * n + col];
      double value = tau * (double)dot;
      q[j * n + col] -= value;
      for (size_t row = j + 1; row < m; ++row)
        q[row * n + col] -= q[row * n + j] * value;
    }
    long double dot = b[j];
    for (size_t row = j + 1; row < m; ++row)
      dot += (long double)q[row * n + j] * b[row];
    double value = tau * (double)dot;
    b[j] -= value;
    for (size_t row = j + 1; row < m; ++row)
      b[row] -= q[row * n + j] * value;
  }
  /* Back-substitute in pivot order, then commit all coefficients together.
     No caller output is exposed until a finite full-rank solution exists. */
  for (size_t jj = n; jj > 0; --jj) {
    size_t j = jj - 1;
    long double value = b[j];
    for (size_t col = j + 1; col < n; ++col)
      value -= (long double)q[j * n + col] * z[col];
    z[j] = (double)(value / q[j * n + j]);
    if (!isfinite (z[j])) {
      status = ITA_NUMERIC;
      goto done;
    }
  }
  for (size_t j = 0; j < n; ++j)
    x[permutation[j]] = z[j];
done:
  free (q);
  free (b);
  free (z);
  free (permutation);
  return status;
}
