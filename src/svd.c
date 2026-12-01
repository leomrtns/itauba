/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file svd.c
    \brief Thin one-sided Jacobi SVD; linked only by decomposition clients. */
#include "internal.h"

/* Rotate working column pairs with one-sided Jacobi sweeps; transpose wide inputs and sort thin
 * factors. */
ita_status
ita_svd (const double *a, size_t m, size_t n, double *u, double *s, double *vt,
         const ita_control *control, ita_report *report)
{
  ita_control defaults = {100, 0, 8 * DBL_EPSILON};
  const ita_control *c = control ? control : &defaults;
  if (report)
    *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  if (!u || !s || !vt || !ita_valid (a, m, n) || !ita_control_valid (c))
    return ITA_INVALID;
  if (m < n) {
    double *transposed = calloc (m * n, sizeof (double));
    double *left = malloc (m * n * sizeof (double)), *right = malloc (m * m * sizeof (double));
    if (!transposed || !left || !right) {
      free (transposed);
      free (left);
      free (right);
      return ITA_ALLOC;
    }
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < n; ++j)
        transposed[j * m + i] = a[i * n + j];
    ita_status status = ita_svd (transposed, n, m, left, s, right, c, report);
    if (status == ITA_OK) {
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j)
          u[i * m + j] = right[j * m + i];
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
          vt[i * n + j] = left[j * m + i];
    }
    free (transposed);
    free (left);
    free (right);
    return status;
  }
  double *b = malloc (m * n * sizeof (double)), *v = calloc (n * n, sizeof (double));
  if (!b || !v) {
    free (b);
    free (v);
    return ITA_ALLOC;
  }
  double scale = 0;
  for (size_t i = 0; i < m * n; ++i)
    scale = fmax (scale, fabs (a[i]));
  for (size_t i = 0; i < m * n; ++i)
    b[i] = scale ? a[i] / scale : 0;
  /* Rank-deficient rotations leave round-off-sized columns. Their normalised
     correlations can remain large (or stall at subnormal precision) although
     their contribution is below input precision. Deflate them relative to the
     scaled input energy, independently of the caller's convergence tolerance. */
  long double energy = 0;
  for (size_t i = 0; i < m * n; ++i)
    energy += (long double)b[i] * b[i];
  long double null_energy = 16 * (long double)DBL_EPSILON * DBL_EPSILON * energy;
  for (size_t i = 0; i < n; ++i)
    v[i * n + i] = 1;
  ita_status status = ITA_CONVERGENCE;
  double error = 0;
  size_t iteration = 0;
  for (; iteration < c->max_iter; ++iteration) {
    error = 0;
    for (size_t p = 0; p < n; ++p)
      for (size_t q = p + 1; q < n; ++q) {
        long double alpha = 0, beta = 0, gamma = 0;
        for (size_t i = 0; i < m; ++i) {
          alpha += (long double)b[i * n + p] * b[i * n + p];
          beta += (long double)b[i * n + q] * b[i * n + q];
          gamma += (long double)b[i * n + p] * b[i * n + q];
        }
        if (alpha <= null_energy) {
          for (size_t i = 0; i < m; ++i)
            b[i * n + p] = 0;
          alpha = 0;
        }
        if (beta <= null_energy) {
          for (size_t i = 0; i < m; ++i)
            b[i * n + q] = 0;
          beta = 0;
        }
        if (!alpha || !beta)
          continue;
        double correlation = (double)(fabsl (gamma) / sqrtl (alpha * beta));
        error = fmax (error, correlation);
        if (correlation <= fmax (4 * DBL_EPSILON, c->rel_tol))
          continue;
        long double zeta = (beta - alpha) / (2 * gamma);
        double tangent = (double)(copysignl (1, zeta) / (fabsl (zeta) + hypotl (1, zeta)));
        double cosine = 1 / hypot (1, tangent), sine = cosine * tangent;
        for (size_t i = 0; i < m; ++i) {
          double x = b[i * n + p], y = b[i * n + q];
          b[i * n + p] = cosine * x - sine * y;
          b[i * n + q] = sine * x + cosine * y;
        }
        for (size_t i = 0; i < n; ++i) {
          double x = v[i * n + p], y = v[i * n + q];
          v[i * n + p] = cosine * x - sine * y;
          v[i * n + q] = sine * x + cosine * y;
        }
      }
    if (error <= fmax (4 * DBL_EPSILON, c->rel_tol) || (c->abs_tol > 0 && error <= c->abs_tol)) {
      status = ITA_OK;
      ++iteration;
      break;
    }
  }
  if (status == ITA_OK) {
    for (size_t j = 0; j < n; ++j) {
      double norm = 0;
      for (size_t i = 0; i < m; ++i)
        norm = hypot (norm, b[i * n + j]);
      s[j] = norm * scale;
      if (!isfinite (s[j])) {
        status = ITA_NUMERIC;
        break;
      }
      for (size_t i = 0; i < m; ++i)
        u[i * n + j] = norm ? b[i * n + j] / norm : 0;
      for (size_t i = 0; i < n; ++i)
        vt[j * n + i] = v[i * n + j];
    }
    for (size_t j = 0; j < n; ++j) {
      size_t best = j;
      for (size_t k = j + 1; k < n; ++k)
        if (s[k] > s[best])
          best = k;
      if (best == j)
        continue;
      double value = s[j];
      s[j] = s[best];
      s[best] = value;
      for (size_t i = 0; i < m; ++i) {
        value = u[i * n + j];
        u[i * n + j] = u[i * n + best];
        u[i * n + best] = value;
      }
      for (size_t i = 0; i < n; ++i) {
        value = vt[j * n + i];
        vt[j * n + i] = vt[best * n + i];
        vt[best * n + i] = value;
      }
    }
  }
  if (report)
    *report = (ita_report){status == ITA_OK        ? ITA_STOP_RELATIVE
                           : status == ITA_NUMERIC ? ITA_STOP_NUMERIC
                                                   : ITA_STOP_LIMIT,
                           iteration, error};
  free (b);
  free (v);
  return status;
}
