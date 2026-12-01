/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file baseline.c
    \brief Baseline estimation/subtraction, separated from filtering and background decomposition.
 */
#include "itauba/signal.h"
#include "internal.h"

/* Construct AsLS baseline options. */
ita_baseline_options
ita_baseline_default (void)
{
  ita_baseline_options options = {ITA_BASELINE_ASLS, 1e5, .01, 3, 51, {100, 0, 1e-8}};
  return options;
}

/* Evaluate the actual asymmetric residual-plus-curvature objective used to detect increases. */
static double
asls_objective (const double *x, const double *b, size_t n, double lambda, double p)
{
  long double objective = 0;
  for (size_t j = 0; j < n; ++j) {
    long double r = (long double)x[j] - b[j];
    objective += (r > 0 ? p : 1 - p) * r * r;
    if (j >= 2) {
      long double d = (long double)b[j] - 2 * (long double)b[j - 1] + b[j - 2];
      objective += lambda * d * d;
    }
  }
  return (double)objective;
}

/* Symmetric positive-definite band-two LDL' solve; seven contiguous work vectors.
   Alternate sign weights and pentadiagonal LDL solves; retain the last baseline when the bound is
   exhausted. */
static ita_status
asls_row (const double *x, size_t n, const ita_baseline_options *o, double *b, ita_report *report)
{
  if (!ita_product (n, 7, sizeof (double)))
    return ITA_OVERFLOW;
  double *work = calloc (n * 7, sizeof (double));
  if (!work)
    return ITA_ALLOC;
  double *weights = work, *diag = work + n, *one = work + 2 * n, *two = work + 3 * n;
  double *rhs = work + 4 * n, *previous = work + 5 * n, *rough = work + 6 * n;
  for (size_t j = 0; j < n; ++j) {
    weights[j] = 1;
    b[j] = x[j];
  }
  double old = INFINITY;
  ita_status status = ITA_CONVERGENCE;
  *report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    memcpy (previous, b, n * sizeof (double));
    memset (one, 0, n * sizeof (double));
    memset (two, 0, n * sizeof (double));
    for (size_t j = 0; j < n; ++j) {
      diag[j] = weights[j];
      rhs[j] = weights[j] * x[j];
    }
    for (size_t j = 0; j + 2 < n; ++j) {
      diag[j] += o->lambda;
      diag[j + 1] += 4 * o->lambda;
      diag[j + 2] += o->lambda;
      one[j + 1] -= 2 * o->lambda;
      one[j + 2] -= 2 * o->lambda;
      two[j + 2] += o->lambda;
    }
    for (size_t j = 0; j < n; ++j) {
      if (j >= 2)
        two[j] /= diag[j - 2];
      if (j >= 1)
        one[j] = (one[j] - (j >= 2 ? two[j] * diag[j - 2] * one[j - 1] : 0)) / diag[j - 1];
      if (j >= 1)
        diag[j] -= one[j] * one[j] * diag[j - 1];
      if (j >= 2)
        diag[j] -= two[j] * two[j] * diag[j - 2];
      if (!(diag[j] > 0) || !isfinite (diag[j])) {
        status = ITA_NUMERIC;
        break;
      }
      rough[j] =
          rhs[j] - (j >= 1 ? one[j] * rough[j - 1] : 0) - (j >= 2 ? two[j] * rough[j - 2] : 0);
    }
    if (status == ITA_NUMERIC) {
      report->reason = ITA_STOP_NUMERIC;
      break;
    }
    for (size_t j = 0; j < n; ++j)
      b[j] = rough[j] / diag[j];
    for (size_t j = n; j-- > 0;) {
      if (j + 1 < n)
        b[j] -= one[j + 1] * b[j + 1];
      if (j + 2 < n)
        b[j] -= two[j + 2] * b[j + 2];
    }
    double objective = asls_objective (x, b, n, o->lambda, o->asymmetry), change = 0, norm = 0;
    for (size_t j = 0; j < n; ++j) {
      change = fmax (change, fabs (b[j] - previous[j]));
      norm = fmax (norm, fabs (previous[j]));
      weights[j] = x[j] > b[j] ? o->asymmetry : 1 - o->asymmetry;
    }
    report->iterations = iter + 1;
    report->objective = objective;
    if (!isfinite (objective)) {
      status = ITA_NUMERIC;
      report->reason = ITA_STOP_NUMERIC;
      break;
    }
    if (iter && objective > old + 1e-8 * fmax (1, old)) {
      status = ITA_INCREASE;
      report->reason = ITA_STOP_INCREASE;
      break;
    }
    if (o->control.abs_tol > 0 && objective <= o->control.abs_tol) {
      status = ITA_OK;
      report->reason = ITA_STOP_ABSOLUTE;
      break;
    }
    if (o->control.rel_tol > 0 && iter && change <= o->control.rel_tol * fmax (norm, DBL_MIN)) {
      status = ITA_OK;
      report->reason = ITA_STOP_RELATIVE;
      break;
    }
    old = objective;
  }
  free (work);
  return status;
}

/* Fit scaled physical-coordinate polynomials, then clip targets to suppress positive peaks. */
static ita_status
polynomial_row (const double *x, size_t n, const double *axis, const ita_baseline_options *o,
                double *b, ita_report *report)
{
  size_t p = o->order + 1;
  if (!ita_product (n, p, sizeof (double)))
    return ITA_OVERFLOW;
  double *design = malloc (n * p * sizeof (double)), *target = malloc (n * sizeof (double));
  double *beta = malloc (p * sizeof (double)), *previous = calloc (n, sizeof (double));
  if (!design || !target || !beta || !previous) {
    free (design);
    free (target);
    free (beta);
    free (previous);
    return ITA_ALLOC;
  }
  for (size_t j = 0; j < n; ++j) {
    double t = (double)(2 * ita_axis_fraction (ita_coordinate (axis, j), ita_coordinate (axis, 0),
                                               ita_coordinate (axis, n - 1)) -
                        1),
           power = 1;
    for (size_t k = 0; k < p; ++k) {
      design[j * p + k] = power;
      power *= t;
    }
  }
  memcpy (target, x, n * sizeof (double));
  *report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  ita_status status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    status = ita_lstsq (design, n, p, target, beta);
    if (status != ITA_OK) {
      report->reason = ITA_STOP_NUMERIC;
      break;
    }
    double change = 0, norm = 0, rss = 0;
    for (size_t j = 0; j < n; ++j) {
      b[j] = ita_dot (design + j * p, beta, p);
      change = fmax (change, fabs (b[j] - previous[j]));
      norm = fmax (norm, fabs (previous[j]));
      double r = x[j] - b[j];
      rss += r * r;
      target[j] = fmin (x[j], b[j]);
      previous[j] = b[j];
    }
    report->iterations = iter + 1;
    report->objective = rss;
    if (!isfinite (rss)) {
      status = ITA_NUMERIC;
      report->reason = ITA_STOP_NUMERIC;
      break;
    }
    if (o->control.abs_tol > 0 && change <= o->control.abs_tol) {
      report->reason = ITA_STOP_ABSOLUTE;
      break;
    }
    if (iter && o->control.rel_tol > 0 && change <= o->control.rel_tol * fmax (norm, DBL_MIN)) {
      report->reason = ITA_STOP_RELATIVE;
      break;
    }
    status = ITA_CONVERGENCE;
  }
  free (design);
  free (target);
  free (beta);
  free (previous);
  return status;
}

/* Build the lower hull or apply min/max opening; neither method needs optimisation iterations. */
static ita_status
direct_baseline (const double *x, size_t n, const double *axis, const ita_baseline_options *o,
                 double *b)
{
  if (o->method == ITA_BASELINE_RUBBERBAND) {
    size_t *hull = malloc (n * sizeof (size_t)), count = 0;
    if (!hull)
      return ITA_ALLOC;
    for (size_t j = 0; j < n; ++j) {
      while (count >= 2) {
        size_t a = hull[count - 2], c = hull[count - 1];
        long double f = ita_axis_fraction (ita_coordinate (axis, c), ita_coordinate (axis, a),
                                           ita_coordinate (axis, j));
        long double line = (1 - f) * x[a] + f * x[j];
        if (!isfinite (line)) {
          free (hull);
          return ITA_NUMERIC;
        }
        /* This comparison has the same sign as the orientation determinant,
           without multiplying potentially enormous coordinate differences. */
        if (line > x[c])
          break;
        --count;
      }
      hull[count++] = j;
    }
    for (size_t h = 1; h < count; ++h) {
      size_t left = hull[h - 1], right = hull[h];
      for (size_t j = left; j <= right; ++j) {
        long double f = ita_axis_fraction (ita_coordinate (axis, j), ita_coordinate (axis, left),
                                           ita_coordinate (axis, right));
        b[j] = (double)((1 - f) * x[left] + f * x[right]);
      }
    }
    free (hull);
  } else {
    double *eroded = malloc (n * sizeof (double));
    if (!eroded)
      return ITA_ALLOC;
    size_t radius = o->window / 2;
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j - radius : 0, stop = radius < n - 1 - j ? j + radius : n - 1;
      eroded[j] = x[start];
      for (size_t k = start + 1; k <= stop; ++k)
        eroded[j] = fmin (eroded[j], x[k]);
    }
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j - radius : 0, stop = radius < n - 1 - j ? j + radius : n - 1;
      b[j] = eroded[start];
      for (size_t k = start + 1; k <= stop; ++k)
        b[j] = fmax (b[j], eroded[k]);
    }
    free (eroded);
  }
  return ITA_OK;
}

/* Estimate an independently owned baseline for every row. */
ita_status
ita_baseline (const double *x, size_t rows, size_t cols, const double *axis,
              const ita_baseline_options *options, ita_matrix **out, ita_report *reports)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_baseline_options defaults = ita_baseline_default ();
  const ita_baseline_options *o = options ? options : &defaults;
  if (cols < 3 || !ita_valid (x, rows, cols) || (axis && !ita_axis (axis, cols)) ||
      o->method < ITA_BASELINE_ASLS || o->method > ITA_BASELINE_OPENING)
    return ITA_INVALID;
  if ((o->method == ITA_BASELINE_ASLS || o->method == ITA_BASELINE_POLYNOMIAL) &&
      !ita_control_valid (&o->control))
    return ITA_INVALID;
  if (o->method == ITA_BASELINE_ASLS &&
      (!(o->lambda > 0) || !isfinite (o->lambda) || !(o->asymmetry > 0 && o->asymmetry < 1)))
    return ITA_INVALID;
  if (o->method == ITA_BASELINE_POLYNOMIAL && o->order >= cols)
    return ITA_INVALID;
  if (o->method == ITA_BASELINE_OPENING && (o->window < 3 || !(o->window % 2) || o->window > cols))
    return ITA_INVALID;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z), overall = ITA_OK;
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < rows; ++i) {
    ita_report report = {ITA_STOP_DIRECT, 0, 0};
    if (o->method == ITA_BASELINE_ASLS)
      status = asls_row (x + i * cols, cols, o, z->data + i * cols, &report);
    else if (o->method == ITA_BASELINE_POLYNOMIAL)
      status = polynomial_row (x + i * cols, cols, axis, o, z->data + i * cols, &report);
    else {
      status = direct_baseline (x + i * cols, cols, axis, o, z->data + i * cols);
      for (size_t j = 0; j < cols; ++j) {
        double r = x[i * cols + j] - z->data[i * cols + j];
        report.objective += r * r;
      }
      if (!isfinite (report.objective)) {
        status = ITA_NUMERIC;
        report.reason = ITA_STOP_NUMERIC;
      }
    }
    if (reports)
      reports[i] = report;
    if (status == ITA_INCREASE)
      overall = status;
    else if (status == ITA_CONVERGENCE) {
      if (overall == ITA_OK)
        overall = status;
    } else if (status != ITA_OK) {
      ita_matrix_free (z);
      return status;
    }
  }
  if (!ita_valid (z->data, rows, cols)) {
    ita_matrix_free (z);
    return ITA_NUMERIC;
  }
  *out = z;
  return overall;
}

/* Subtract estimated baselines while preserving signed residuals. */
ita_status
ita_baseline_correct (const double *x, size_t rows, size_t cols, const double *axis,
                      const ita_baseline_options *options, ita_matrix **out, ita_report *reports)
{
  ita_status status = ita_baseline (x, rows, cols, axis, options, out, reports);
  if ((status == ITA_OK || status == ITA_CONVERGENCE || status == ITA_INCREASE) && out && *out)
    for (size_t j = 0; j < rows * cols; ++j)
      (*out)->data[j] = x[j] - (*out)->data[j];
  if (out && *out && !ita_valid ((*out)->data, rows, cols)) {
    ita_matrix_free (*out);
    *out = NULL;
    return ITA_NUMERIC;
  }
  return status;
}
