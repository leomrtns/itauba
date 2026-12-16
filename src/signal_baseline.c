/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file signal_baseline.c
   \brief Baseline estimation/subtraction, separated from filtering and background decomposition. */
#include "itauba/signal.h"
#include "internal.h"

ita_baseline_options
ita_baseline_default (void)
{
  ita_baseline_options options = {ITA_BASELINE_ASLS, 1e5, .01, 3, 51, {100, 0, 1e-8}};
  return options;
}

/* Select tolerances in the units used by the chosen iteration. */
ita_baseline_options
ita_baseline_options_for (ita_baseline_method method)
{
  ita_baseline_options options = ita_baseline_default ();
  options.method = method;
  if (method == ITA_BASELINE_ARPLS || method == ITA_BASELINE_AIRPLS)
    options.control = (ita_control){50, 0, 1e-3};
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

/* Solve (W + lambda D'D)b = Wx by symmetric band-two LDL' using four n-entry work vectors.
   pivot_tol bounds cancellation against each original diagonal. Update b only after a complete solve. */
static ita_status
whittaker_row (const double *x, size_t n, const double *weights, double lambda, double pivot_tol, double *b,
               double *work)
{
  double *diag = work, *one = work + n, *two = work + 2 * n, *rhs = work + 3 * n;
  memset (one, 0, n * sizeof (double));
  memset (two, 0, n * sizeof (double));
  for (size_t j = 0; j < n; ++j) {
    diag[j] = weights[j];
    rhs[j] = weights[j] * x[j];
  }
  for (size_t j = 0; j + 2 < n; ++j) {
    diag[j] += lambda;
    diag[j + 1] += 4 * lambda;
    diag[j + 2] += lambda;
    one[j + 1] -= 2 * lambda;
    one[j + 2] -= 2 * lambda;
    two[j + 2] += lambda;
  }
  /* Store the multipliers in the matrix bands and substitute into the right-hand side in place. */
  for (size_t j = 0; j < n; ++j) {
    double pivot_floor = pivot_tol * diag[j];
    if (j >= 2) two[j] /= diag[j - 2];
    if (j >= 1) one[j] = (one[j] - (j >= 2 ? two[j] * diag[j - 2] * one[j - 1] : 0)) / diag[j - 1];
    if (j >= 1) diag[j] -= one[j] * one[j] * diag[j - 1];
    if (j >= 2) diag[j] -= two[j] * two[j] * diag[j - 2];
    if (!(diag[j] > pivot_floor) || !isfinite (diag[j])) return ITA_NUMERIC;
    rhs[j] = rhs[j] - (j >= 1 ? one[j] * rhs[j - 1] : 0) - (j >= 2 ? two[j] * rhs[j - 2] : 0);
  }
  for (size_t j = n; j-- > 0;) {
    rhs[j] /= diag[j];
    if (j + 1 < n) rhs[j] -= one[j + 1] * rhs[j + 1];
    if (j + 2 < n) rhs[j] -= two[j + 2] * rhs[j + 2];
    if (!isfinite (rhs[j])) return ITA_NUMERIC;
  }
  memcpy (b, rhs, n * sizeof (double));
  return ITA_OK;
}

/* Alternate sign weights and band solves, retaining the last baseline at the iteration limit. */
static ita_status
asls_row (const double *x, size_t n, const ita_baseline_options *o, double *b, ita_report *report)
{
  if (!ita_product (n, 6, sizeof (double))) return ITA_OVERFLOW;
  double *work = malloc (n * 6 * sizeof (double));
  if (!work) return ITA_ALLOC;
  double *weights = work, *previous = work + n;
  for (size_t j = 0; j < n; ++j) { weights[j] = 1; b[j] = x[j]; }
  double old = INFINITY;
  ita_status status = ITA_CONVERGENCE;
  *report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    memcpy (previous, b, n * sizeof (double));
    status = whittaker_row (x, n, weights, o->lambda, 0, b, work + 2 * n);
    if (status != ITA_OK) { report->reason = ITA_STOP_NUMERIC; break; }
    status = ITA_CONVERGENCE;
    double objective = asls_objective (x, b, n, o->lambda, o->asymmetry), change = 0, norm = 0;
    for (size_t j = 0; j < n; ++j) {
      change = fmax (change, fabs (b[j] - previous[j]));
      norm = fmax (norm, fabs (previous[j]));
      weights[j] = x[j] > b[j] ? o->asymmetry : 1 - o->asymmetry;
    }
    report->iterations = iter + 1;
    report->objective = objective;
    if (!isfinite (objective)) { status = ITA_NUMERIC; report->reason = ITA_STOP_NUMERIC; break; }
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

/* Baek et al. (2015): use the sample distribution below the baseline to reweight the next solve. */
static ita_status
arpls_reweight (const double *x, const double *b, size_t n, double *weights, const ita_baseline_options *o,
                ita_report *report)
{
  size_t negative = 0;
  long double mean = 0, scatter = 0, objective = 0;
  for (size_t j = 0; j < n; ++j) {
    long double r = (long double)x[j] - b[j];
    if (r < 0) {
      long double delta = r - mean;
      ++negative;
      mean += delta / negative;
      scatter += delta * (r - mean);
    }
    objective += weights[j] * r * r;
    if (j >= 2) {
      long double d = ((long double)b[j] - b[j - 1]) - ((long double)b[j - 1] - b[j - 2]);
      objective += o->lambda * d * d;
    }
  }
  report->objective = (double)objective;
  if (!isfinite (report->objective) || !isfinite (scatter)) return ITA_NUMERIC;

  long double sd = negative > 1 ? sqrtl (scatter / (negative - 1)) : 0;
  long double change_squared = 0, norm_squared = 0;
  for (size_t j = 0; j < n; ++j) {
    long double centered = (long double)x[j] - b[j] + mean;
    /* Evaluate the logistic in its stable tail. A zero spread uses the limiting step.
       With no negative residuals, retain the weights because the centre is undefined. */
    long double exponent = sd > 0 ? 2 * (centered / sd) - 4 : -4;
    if (sd == 0 && centered != 0) exponent = copysignl (INFINITY, centered);
    long double tail = expl (-fabsl (exponent));
    double next = negative ? (double)((exponent > 0 ? tail : 1) / (1 + tail)) : weights[j];
    long double delta = (long double)next - weights[j];
    change_squared += delta * delta;
    norm_squared += (long double)weights[j] * weights[j];
    weights[j] = next;
  }
  long double change = sqrtl (change_squared);
  if (o->control.abs_tol > 0 && change <= o->control.abs_tol) {
    report->reason = ITA_STOP_ABSOLUTE;
    return ITA_OK;
  }
  if (o->control.rel_tol > 0 && change <= o->control.rel_tol * sqrtl (norm_squared)) {
    report->reason = ITA_STOP_RELATIVE;
    return ITA_OK;
  }
  return ITA_CONVERGENCE;
}

/* Zhang et al. (2010), equation 9 with the authors' absolute-value correction.
   The endpoint convention follows the authors' Python implementation. */
static ita_status
airpls_reweight (const double *x, const double *b, size_t n, double *weights, const ita_baseline_options *o,
                long double data_norm, double *lambda, ita_report *report)
{
  long double mass = 0, smallest = INFINITY, largest = 0;
  for (size_t j = 0; j < n; ++j) {
    long double difference = (long double)b[j] - x[j];
    if (difference > 0) {
      mass += difference;
      smallest = fminl (difference, smallest);
      largest = fmaxl (difference, largest);
    }
  }
  report->objective = (double)mass;
  if (!isfinite (report->objective)) return ITA_NUMERIC;
  if (mass == 0 || (o->control.abs_tol > 0 && mass <= o->control.abs_tol)) {
    report->reason = ITA_STOP_ABSOLUTE;
    return ITA_OK;
  }
  if (o->control.rel_tol > 0 && mass / data_norm <= o->control.rel_tol) {
    report->reason = ITA_STOP_RELATIVE;
    return ITA_OK;
  }
  if (report->iterations == o->control.max_iter) return ITA_CONVERGENCE;

  /* Scale the entire next system, including its penalty, by the same factor.
     Subtracting the largest exponent keeps every weight in [0,1]. */
  long double iteration = report->iterations, shift = iteration * (largest / mass);
  *lambda = (double)expl (logl (o->lambda) - shift);
  if (!(*lambda > 0)) {
    report->reason = ITA_STOP_NUMERIC;
    return ITA_CONVERGENCE;
  }
  for (size_t j = 0; j < n; ++j) {
    long double difference = (long double)b[j] - x[j];
    weights[j] = difference > 0 ? (double)expl (iteration * (difference / mass) - shift) : 0;
  }
  weights[0] = weights[n - 1] = (double)expl (-iteration * (smallest / mass) - shift);
  return ITA_CONVERGENCE;
}

/* Refit the same Whittaker system with the adaptive weights and report the final solved iterate. */
static ita_status
adaptive_row (const double *x, size_t n, const ita_baseline_options *o, double *b, ita_report *report)
{
  /* A line is already an exact solution. This also avoids estimating noise from its solve's round-off. */
  long double slope = (long double)x[1] - x[0];
  size_t j = 2;
  while (j < n && (long double)x[j] - x[j - 1] == slope) ++j;
  if (j == n && isfinite (slope)) {
    memcpy (b, x, n * sizeof (double));
    *report = (ita_report){ITA_STOP_DIRECT, 0, 0};
    return ITA_OK;
  }

  *report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  long double data_norm = 0;
  if (o->method == ITA_BASELINE_AIRPLS) {
    for (j = 0; j < n; ++j) data_norm += fabsl (x[j]);
    if (!isfinite (data_norm)) { report->reason = ITA_STOP_NUMERIC; return ITA_NUMERIC; }
  }
  if (!ita_product (n, 6, sizeof (double))) return ITA_OVERFLOW;
  double *weights = malloc (n * 6 * sizeof (double));
  if (!weights) return ITA_ALLOC;
  /* Removing a line leaves the penalty and every residual unchanged. This keeps the fit
     from estimating noise from the round-off of a large constant or sloping background. */
  double *centered = weights + 5 * n;
  for (j = 0; j < n; ++j) {
    long double fraction = (long double)j / (n - 1);
    long double line = (1 - fraction) * x[0] + fraction * x[n - 1];
    centered[j] = (double)((long double)x[j] - line);
    weights[j] = 1;
  }
  double lambda = o->lambda;
  ita_status status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    status = whittaker_row (centered, n, weights, lambda, 8 * DBL_EPSILON, b, weights + n);
    if (status != ITA_OK) {
      /* When the new weights cannot anchor the penalty's null space, preserve the last completed solve. */
      report->reason = ITA_STOP_NUMERIC;
      if (iter) status = ITA_CONVERGENCE;
      break;
    }
    report->iterations = iter + 1;
    if (o->method == ITA_BASELINE_ARPLS)
      status = arpls_reweight (centered, b, n, weights, o, report);
    else
      status = airpls_reweight (centered, b, n, weights, o, data_norm, &lambda, report);
    if (status != ITA_CONVERGENCE || report->reason == ITA_STOP_NUMERIC) break;
  }
  if (status == ITA_OK || status == ITA_CONVERGENCE) {
    for (j = 0; j < n; ++j) {
      long double fraction = (long double)j / (n - 1);
      long double line = (1 - fraction) * x[0] + fraction * x[n - 1];
      b[j] = (double)((long double)b[j] + line);
      if (!isfinite (b[j])) { status = ITA_NUMERIC; break; }
    }
  }
  if (status == ITA_NUMERIC) report->reason = ITA_STOP_NUMERIC;
  free (weights);
  return status;
}

/* Fit scaled physical-coordinate polynomials, then clip targets to suppress positive peaks. */
static ita_status
polynomial_row (const double *x, size_t n, const double *axis, const ita_baseline_options *o, double *b,
                ita_report *report)
{
  size_t p = o->order + 1;
  if (!ita_product (n, p, sizeof (double))) return ITA_OVERFLOW;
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
    for (size_t k = 0; k < p; ++k) { design[j * p + k] = power; power *= t; }
  }
  memcpy (target, x, n * sizeof (double));
  *report = (ita_report){ITA_STOP_LIMIT, 0, INFINITY};
  ita_status status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    status = ita_lstsq (design, n, p, target, beta);
    if (status != ITA_OK) { report->reason = ITA_STOP_NUMERIC; break; }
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
    if (!isfinite (rss)) { status = ITA_NUMERIC; report->reason = ITA_STOP_NUMERIC; break; }
    if (o->control.abs_tol > 0 && change <= o->control.abs_tol) { report->reason = ITA_STOP_ABSOLUTE; break; }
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
direct_baseline (const double *x, size_t n, const double *axis, const ita_baseline_options *o, double *b)
{
  if (o->method == ITA_BASELINE_RUBBERBAND) {
    size_t *hull = malloc (n * sizeof (size_t)), count = 0;
    if (!hull) return ITA_ALLOC;
    for (size_t j = 0; j < n; ++j) {
      while (count >= 2) {
        size_t a = hull[count - 2], c = hull[count - 1];
        long double f =
            ita_axis_fraction (ita_coordinate (axis, c), ita_coordinate (axis, a), ita_coordinate (axis, j));
        long double line = (1 - f) * x[a] + f * x[j];
        if (!isfinite (line)) { free (hull); return ITA_NUMERIC; }
        /* This comparison has the same sign as the orientation determinant, without multiplying potentially enormous coordinate
           differences. */
        if (line > x[c]) break;
        --count;
      }
      hull[count++] = j;
    }
    for (size_t h = 1; h < count; ++h) {
      size_t left = hull[h - 1], right = hull[h];
      for (size_t j = left; j <= right; ++j) {
        long double f =
            ita_axis_fraction (ita_coordinate (axis, j), ita_coordinate (axis, left), ita_coordinate (axis, right));
        b[j] = (double)((1 - f) * x[left] + f * x[right]);
      }
    }
    free (hull);
  } else {
    double *eroded = malloc (n * sizeof (double));
    if (!eroded) return ITA_ALLOC;
    size_t radius = o->window / 2;
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j - radius : 0, stop = radius < n - 1 - j ? j + radius : n - 1;
      eroded[j] = x[start];
      for (size_t k = start + 1; k <= stop; ++k) eroded[j] = fmin (eroded[j], x[k]);
    }
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j - radius : 0, stop = radius < n - 1 - j ? j + radius : n - 1;
      b[j] = eroded[start];
      for (size_t k = start + 1; k <= stop; ++k) b[j] = fmax (b[j], eroded[k]);
    }
    free (eroded);
  }
  return ITA_OK;
}

ita_status
ita_baseline (const double *x, size_t rows, size_t cols, const double *axis, const ita_baseline_options *options,
              ita_matrix **out, ita_report *reports)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_baseline_options defaults = ita_baseline_default ();
  const ita_baseline_options *o = options ? options : &defaults;
  int adaptive = o->method == ITA_BASELINE_ARPLS || o->method == ITA_BASELINE_AIRPLS;
  int penalised = adaptive || o->method == ITA_BASELINE_ASLS;
  if (cols < 3 || !ita_valid (x, rows, cols) || (axis && !ita_axis (axis, cols)) || o->method < ITA_BASELINE_ASLS ||
      o->method > ITA_BASELINE_AIRPLS)
    return ITA_INVALID;
  if ((penalised || o->method == ITA_BASELINE_POLYNOMIAL) && !ita_control_valid (&o->control))
    return ITA_INVALID;
  if (penalised && (!(o->lambda > 0) || !isfinite (o->lambda)))
    return ITA_INVALID;
  if (o->method == ITA_BASELINE_ASLS && !(o->asymmetry > 0 && o->asymmetry < 1))
    return ITA_INVALID;
  if (o->method == ITA_BASELINE_POLYNOMIAL && o->order >= cols) return ITA_INVALID;
  if (o->method == ITA_BASELINE_OPENING && (o->window < 3 || !(o->window % 2) || o->window > cols)) return ITA_INVALID;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new (rows, cols, &z), overall = ITA_OK;
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < rows; ++i) {
    ita_report report = {ITA_STOP_DIRECT, 0, 0};
    if (o->method == ITA_BASELINE_ASLS) status = asls_row (x + i * cols, cols, o, z->data + i * cols, &report);
    else if (adaptive) status = adaptive_row (x + i * cols, cols, o, z->data + i * cols, &report);
    else if (o->method == ITA_BASELINE_POLYNOMIAL)
      status = polynomial_row (x + i * cols, cols, axis, o, z->data + i * cols, &report);
    else {
      status = direct_baseline (x + i * cols, cols, axis, o, z->data + i * cols);
      for (size_t j = 0; j < cols; ++j) {
        double r = x[i * cols + j] - z->data[i * cols + j];
        report.objective += r * r;
      }
      if (!isfinite (report.objective)) { status = ITA_NUMERIC; report.reason = ITA_STOP_NUMERIC; }
    }
    if (reports) reports[i] = report;
    if (status == ITA_INCREASE) overall = status;
    else if (status == ITA_CONVERGENCE) {
      if (overall == ITA_OK) overall = status;
    } else if (status != ITA_OK) {
      ita_matrix_free (z);
      return status;
    }
  }
  if (!ita_valid (z->data, rows, cols)) { ita_matrix_free (z); return ITA_NUMERIC; }
  *out = z;
  return overall;
}

ita_status
ita_baseline_correct (const double *x, size_t rows, size_t cols, const double *axis,
                      const ita_baseline_options *options, ita_matrix **out, ita_report *reports)
{
  ita_status status = ita_baseline (x, rows, cols, axis, options, out, reports);
  if (!out || !*out) return status;
  double *data = (*out)->data;
  for (size_t j = 0; j < rows * cols; ++j) {
    data[j] = x[j] - data[j];
    if (!isfinite (data[j])) {
      ita_matrix_free (*out);
      *out = NULL;
      return ITA_NUMERIC;
    }
  }
  return status;
}
