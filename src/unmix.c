/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   Constrained least squares by feasible active-set steps and QR subproblems. */
/*! \file unmix.c
   \brief Feasible constrained coefficient fits and MCR outer alternation; nested solver limits
   retain complete iterates. */
#include "itauba/unmix.h"
#include "internal.h"

/* Form signed reconstruction errors and accumulate their sum of squares for one observation. */
static double
residual (const double *x, const double *s, size_t p, size_t k, const double *a, double *r)
{
  double rss = 0;
  for (size_t j = 0; j < p; ++j) {
    long double value = x[j];
    for (size_t h = 0; h < k; ++h) value -= (long double)a[h] * s[h * p + j];
    r[j] = (double)value;
    rss += r[j] * r[j];
  }
  return rss;
}

/* Solve the active least-squares problem. For closure, express the first coefficient as one minus the rest. */
static ita_status
subset_solve (const double *s, size_t p, size_t k, const double *x, const unsigned char *active, int closure,
              double *candidate, double *design, double *target, double *coef, size_t *ids)
{
  size_t count = 0;
  for (size_t h = 0; h < k; ++h) if (active[h]) ids[count++] = h;
  memset (candidate, 0, k * sizeof (double));
  if (!count) return ITA_OK;
  size_t offset = closure ? 1 : 0, columns = count - offset;
  if (!columns) { candidate[ids[0]] = 1; return ITA_OK; }
  for (size_t j = 0; j < p; ++j) {
    double anchor = closure ? s[ids[0] * p + j] : 0;
    target[j] = x[j] - anchor;
    for (size_t h = 0; h < columns; ++h) design[j * columns + h] = s[ids[h + offset] * p + j] - anchor;
  }
  ita_status status = ita_lstsq (design, p, columns, target, coef);
  if (status != ITA_OK) return status;
  double sum = 0;
  for (size_t h = 0; h < columns; ++h) { candidate[ids[h + offset]] = coef[h]; sum += coef[h]; }
  if (closure) candidate[ids[0]] = 1 - sum;
  return ITA_OK;
}

/* Maintain feasibility while adding/removing active coefficients, checking limits and KKT stationarity. */
static ita_status
solve_row (const double *x, const double *s, size_t p, size_t k, ita_fit_method method, const ita_control *c, double *a,
           ita_report *report)
{
  ita_status status = ITA_ALLOC;
  memset (a, 0, k * sizeof (double));
  *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  double *r = malloc (p * sizeof (double)), *candidate = malloc (k * sizeof (double));
  double *design = malloc (p * k * sizeof (double)), *target = malloc (p * sizeof (double));
  double *coef = malloc (k * sizeof (double));
  unsigned char *active = calloc (k, sizeof (unsigned char));
  size_t *ids = malloc (k * sizeof (size_t));
  int closure = method == ITA_FCLS;
  if (!r || !candidate || !design || !target || !coef || !active || !ids) goto done;
  if (method == ITA_UCLS) {
    memset (active, 1, k * sizeof (unsigned char));
    status = subset_solve (s, p, k, x, active, 0, a, design, target, coef, ids);
    report->reason = status == ITA_OK ? ITA_STOP_DIRECT : ITA_STOP_NUMERIC;
    report->objective = residual (x, s, p, k, a, r);
    if (!isfinite (report->objective)) status = ITA_NUMERIC;
    goto done;
  }
  if (closure) {
    size_t first = 0;
    double best = INFINITY;
    for (size_t h = 0; h < k; ++h) {
      double value = 0;
      for (size_t j = 0; j < p; ++j) value += (x[j] - s[h * p + j]) * (x[j] - s[h * p + j]);
      if (value < best) { best = value; first = h; }
    }
    a[first] = 1;
    active[first] = 1;
  }
  double old = residual (x, s, p, k, a, r);
  if (!isfinite (old)) { status = ITA_NUMERIC; goto done; }
  /* KKT comparisons are scale relative; QR is applied to the original design. */
  double design_norm = 0, target_norm = ita_dot (x, x, p);
  for (size_t h = 0; h < k; ++h) design_norm = fmax (design_norm, ita_dot (s + h * p, s + h * p, p));
  if (!(design_norm > 0) || !isfinite (design_norm) || !isfinite (target_norm)) { status = ITA_NUMERIC; goto done; }
  double kkt_tol = 128 * DBL_EPSILON *
                   fmax (DBL_MIN, sqrt (design_norm) * (sqrt (target_norm) + (closure ? sqrt (design_norm) : 0)));
  if (c->abs_tol > 0 && old <= c->abs_tol) { report->reason = ITA_STOP_ABSOLUTE; status = ITA_OK; goto finished; }
  for (;;) {
    size_t enter = k;
    double largest = kkt_tol, level = 0;
    if (closure) {
      for (size_t h = 0; h < k; ++h) if (active[h]) level += a[h] * ita_dot (s + h * p, r, p);
    }
    for (size_t h = 0; h < k; ++h) if (!active[h]) {
      double violation = ita_dot (s + h * p, r, p) - level;
      if (violation > largest) { largest = violation; enter = h; }
    }
    /* Check stationarity even after the last permitted addition. */
    if (enter == k) { report->reason = ITA_STOP_RELATIVE; status = ITA_OK; break; }
    if (report->iterations == c->max_iter) { report->reason = ITA_STOP_LIMIT; status = ITA_CONVERGENCE; break; }
    active[enter] = 1;
    status = subset_solve (s, p, k, x, active, closure, candidate, design, target, coef, ids);
    if (status != ITA_OK) goto done;
    /* Walk towards the unrestricted face optimum, removing blocking variables. Every step remains feasible, including FCLS's equality
       constraint. */
    for (size_t inner = 0; inner <= k; ++inner) {
      double alpha = 1;
      size_t block = k;
      for (size_t h = 0; h < k; ++h) if (active[h] && candidate[h] <= 0) {
        double fraction = a[h] / (a[h] - candidate[h]);
        if (fraction < alpha) { alpha = fraction; block = h; }
      }
      if (block == k) { memcpy (a, candidate, k * sizeof (double)); break; }
      for (size_t h = 0; h < k; ++h) a[h] += alpha * (candidate[h] - a[h]);
      active[block] = 0;
      a[block] = 0;
      status = subset_solve (s, p, k, x, active, closure, candidate, design, target, coef, ids);
      if (status != ITA_OK) goto done;
      if (inner == k) { status = ITA_NUMERIC; goto done; }
    }
    double value = residual (x, s, p, k, a, r);
    report->iterations++;
    if (!isfinite (value)) { status = ITA_NUMERIC; goto done; }
    if (value > old + 512 * DBL_EPSILON * fmax (DBL_MIN, old + target_norm)) {
      report->reason = ITA_STOP_INCREASE;
      status = ITA_INCREASE;
      old = value;
      goto finished;
    }
    double improvement = old - value;
    old = value;
    if (c->abs_tol > 0 && value <= c->abs_tol) { report->reason = ITA_STOP_ABSOLUTE; status = ITA_OK; break; }
    if (c->rel_tol > 0 && improvement >= 0 && improvement <= c->rel_tol * fmax (value, DBL_MIN)) {
      report->reason = ITA_STOP_RELATIVE;
      status = ITA_OK;
      break;
    }
  }
finished:
  report->objective = old;
done:
  if (status != ITA_OK && status != ITA_CONVERGENCE && status != ITA_INCREASE) { report->reason = ITA_STOP_NUMERIC; }
  free (r);
  free (candidate);
  free (design);
  free (target);
  free (coef);
  free (active);
  free (ids);
  return status;
}

/* Validate full row rank through the same pivoted QR used by coefficient subproblems. */
static ita_status
check_design (const double *s, size_t p, size_t k)
{
  double *design = malloc (p * k * sizeof (double)), *y = calloc (p, sizeof (double)),
         *coef = malloc (k * sizeof (double));
  if (!design || !y || !coef) { free (design); free (y); free (coef); return ITA_ALLOC; }
  for (size_t j = 0; j < p; ++j)
    for (size_t h = 0; h < k; ++h) design[j * k + h] = s[h * p + j];
  ita_status status = ita_lstsq (design, p, k, y, coef);
  free (design);
  free (y);
  free (coef);
  return status;
}

typedef struct {
  double *target, *design;
  const double *weights; /* Square roots of the current Huber majoriser's weights. */
} mcr_fit_scratch;

/* Apply one row of weights. Omitted targets may contain NaN. */
static int
weight_row (const double *x, const double *s, const double *weights, size_t p, size_t k, double *target, double *design)
{
  int any = 0;
  for (size_t j = 0; j < p; ++j) { any |= weights[j] > 0; target[j] = weights[j] > 0 ? weights[j] * x[j] : 0; }
  for (size_t h = 0; h < k; ++h)
    for (size_t j = 0; j < p; ++j) design[h * p + j] = weights[j] * s[h * p + j];
  return any;
}

/* Fit each row. Scratch can pad the target for ridge or form a weighted Huber design. */
static ita_status
fit_rows (const double *x, size_t n, size_t p, const double *s, size_t q, size_t k, ita_fit_method method,
          const ita_control *control, double *a, ita_report *report, const mcr_fit_scratch *scratch)
{
  *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  const double *weights = scratch ? scratch->weights : NULL;
  if (!weights) {
    ita_status status = check_design (s, q, k);
    if (status != ITA_OK) return status;
    if (scratch) memset (scratch->target + p, 0, (q - p) * sizeof (double));
  }
  ita_status overall = ITA_OK;
  report->objective = 0;
  report->reason = method == ITA_UCLS ? ITA_STOP_DIRECT : ITA_STOP_RELATIVE;
  for (size_t i = 0; i < n; ++i) {
    ita_report row;
    const double *target = x + i * p, *design = s;
    if (weights) {
      if (!weight_row (target, s, weights + i * p, p, k, scratch->target, scratch->design)) {
        for (size_t h = 0; h < k; ++h) a[i * k + h] = method == ITA_FCLS ? 1.0 / k : 0;
        continue;
      }
      design = scratch->design;
      target = scratch->target;
      if (!ita_valid (target, 1, p) || !ita_valid (design, k, p)) return ITA_NUMERIC;
      ita_status status = check_design (design, q, k);
      if (status != ITA_OK) return status;
    } else if (scratch) {
      memcpy (scratch->target, target, p * sizeof (double));
      target = scratch->target;
    }
    ita_status status = solve_row (target, design, q, k, method, control, a + i * k, &row);
    if (status != ITA_OK && status != ITA_CONVERGENCE) { *report = row; return status; }
    report->iterations = report->iterations > row.iterations ? report->iterations : row.iterations;
    report->objective += row.objective;
    if (!isfinite (report->objective)) { report->reason = ITA_STOP_NUMERIC; return ITA_NUMERIC; }
    if (status == ITA_CONVERGENCE) {
      overall = status;
      report->reason = ITA_STOP_LIMIT;
    } else if (overall == ITA_OK && row.reason == ITA_STOP_ABSOLUTE) report->reason = ITA_STOP_ABSOLUTE;
  }
  return overall;
}

ita_status
ita_fit_into (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
              const ita_control *control, double *a, ita_report *report)
{
  ita_control defaults = ita_control_default ();
  const ita_control *c = control ? control : &defaults;
  if (report) *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  if (!a || !report || !ita_valid (x, n, p) || !ita_valid (s, k, p) || k > p || !ita_product (n, k, sizeof (double)) ||
      !ita_control_valid (c) || method < ITA_UCLS || method > ITA_FCLS)
    return ITA_INVALID;
  return fit_rows (x, n, p, s, p, k, method, c, a, report, NULL);
}

void
ita_unmix_result_free (ita_unmix_result *result)
{
  if (result) {
    ita_matrix_free (result->a);
    ita_matrix_free (result->s);
    ita_matrix_free (result->residual);
    free (result->history);
    free (result);
  }
}

/* Allocate all factor/residual matrices together and unwind partial construction on failure. */
static ita_status
result_new (size_t n, size_t p, size_t k, ita_unmix_result **out)
{
  *out = calloc (1, sizeof (**out));
  if (!*out) return ITA_ALLOC;
  ita_status status = ita_matrix_new (n, k, &(*out)->a);
  if (status == ITA_OK) status = ita_matrix_new (k, p, &(*out)->s);
  if (status == ITA_OK) status = ita_matrix_new (n, p, &(*out)->residual);
  if (status != ITA_OK) { ita_unmix_result_free (*out); *out = NULL; }
  return status;
}

/* Recompute the entire signed residual matrix after a complete factor update. */
static double
result_residual (const double *x, ita_unmix_result *result)
{
  size_t n = result->a->rows, k = result->a->cols, p = result->s->cols;
  double rss = 0;
  for (size_t i = 0; i < n; ++i)
    rss += residual (x + i * p, result->s->data, p, k, result->a->data + i * k, result->residual->data + i * p);
  return rss;
}

ita_status
ita_fit (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
         const ita_control *control, ita_unmix_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !ita_valid (s, k, p) || k > p) return ITA_INVALID;
  ita_unmix_result *result = NULL;
  ita_status status = result_new (n, p, k, &result);
  if (status != ITA_OK) return status;
  memcpy (result->s->data, s, k * p * sizeof (double));
  status = ita_fit_into (x, n, p, s, k, method, control, result->a->data, &result->report);
  if (status != ITA_OK && status != ITA_CONVERGENCE) { ita_unmix_result_free (result); return status; }
  result->report.objective = result_residual (x, result);
  if (!isfinite (result->report.objective)) { ita_unmix_result_free (result); return ITA_NUMERIC; }
  result->history = malloc (sizeof (double));
  if (!result->history) { ita_unmix_result_free (result); return ITA_ALLOC; }
  result->history[0] = result->report.objective;
  result->history_length = 1;
  *out = result;
  return status;
}

ita_mcr_options
ita_mcr_options_default (void)
{
  ita_mcr_options options = {0};
  options.nonnegative = 1;
  options.seed = 1;
  options.control = (ita_control){200, 1e-16, 1e-8};
  options.inner = (ita_control){1000, 0, 1e-12};
  return options;
}

typedef struct {
  const ita_mcr_options *base;
  const ita_huber_mcr_options *huber;
  double lambda_a, lambda_s, smoothness;
  int legacy_domain; /* Classical and ridge MCR bound k by n and restrict the sign of X. */
} mcr_problem;

typedef struct {
  double *design, *target, *coef, *weights;
  long double *smooth_residual;
} mcr_workspace;

/* Combine the cell mask with the channel weight. */
static double
huber_weight (const ita_huber_mcr_options *options, size_t cell, size_t p)
{
  if (options->observed && !options->observed[cell]) return 0;
  return options->weights ? options->weights[cell % p] : 1;
}

/* Use a quadratic tangent in r^2 at the current residual. */
static void
huber_weights (const ita_huber_mcr_options *options, size_t n, size_t p, const double *residuals, double *weights)
{
  for (size_t z = 0; z < n * p; ++z) {
    weights[z] = sqrt (huber_weight (options, z, p));
    if (weights[z] && residuals && fabs (residuals[z]) > options->delta)
      weights[z] *= sqrt (options->delta) / sqrt (fabs (residuals[z]));
  }
}

/* Evaluate included residuals with the quadratic centre and linear tail. */
static double
huber_objective (const double *x, ita_unmix_result *result, const ita_huber_mcr_options *options)
{
  size_t n = result->a->rows, p = result->s->cols, k = result->s->rows;
  long double value = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      size_t z = i * p + j;
      double weight = huber_weight (options, z, p);
      if (!weight) { result->residual->data[z] = NAN; continue; }
      long double error = x[z];
      for (size_t h = 0; h < k; ++h) error -= (long double)result->a->data[i * k + h] * result->s->data[h * p + j];
      result->residual->data[z] = (double)error;
      if (!isfinite (result->residual->data[z])) return INFINITY;
      long double magnitude = fabsl (error);
      if (magnitude <= options->delta) {
        long double scaled = sqrtl (weight) * magnitude;
        value += scaled * scaled;
      } else {
        long double scaled = sqrtl (weight) * sqrtl (options->delta) * sqrtl (magnitude);
        value += scaled * scaled * (2 - options->delta / magnitude);
      }
    }
  return (double)value;
}

/* Add sqrt(weight)*I to a design stored by columns. */
static void
ridge_rows (double *design, size_t rows, size_t cols, double weight)
{
  double diagonal = sqrt (weight);
  for (size_t h = 0; h < cols; ++h) {
    double *extra = design + h * (rows + cols) + rows;
    memset (extra, 0, cols * sizeof (double));
    extra[h] = diagonal;
  }
}

/* Fit contributions using the common constrained least-squares solver. */
static ita_status
mcr_contributions (const double *x, const mcr_problem *problem, ita_unmix_result *result, const mcr_workspace *work)
{
  const ita_mcr_options *o = problem->base;
  ita_fit_method method = o->closure ? ITA_FCLS : o->nonnegative ? ITA_NNLS : ITA_UCLS;
  const double *s = result->s->data;
  double *a = result->a->data, *design = work->design;
  ita_report *report = &result->inner_report;
  size_t n = result->a->rows, p = result->s->cols, k = result->s->rows;
  mcr_fit_scratch scratch = {work->target, design, work->weights};
  if (work->weights) return fit_rows (x, n, p, s, p, k, method, &o->inner, a, report, &scratch);
  if (problem->lambda_a == 0) return ita_fit_into (x, n, p, s, k, method, &o->inner, a, report);

  size_t q = p + k;
  for (size_t h = 0; h < k; ++h) memcpy (design + h * q, s + h * p, p * sizeof (double));
  ridge_rows (design, p, k, problem->lambda_a);
  return fit_rows (x, n, p, design, q, k, method, &o->inner, a, report, &scratch);
}

/* Fit each free ordinate after subtracting the fixed contribution. */
static ita_status
mcr_spectra (const double *x, const mcr_problem *problem, ita_unmix_result *result, const mcr_workspace *work)
{
  const ita_mcr_options *o = problem->base;
  const double *a = result->a->data, *weights = work->weights;
  double *s = result->s->data, *design = work->design, *target = work->target;
  size_t n = result->a->rows, p = result->s->cols, k = result->s->rows, free_count = k - o->fixed_count;
  size_t extra = problem->lambda_s > 0 ? free_count : 0, rows = n + extra;
  ita_fit_method method = o->nonnegative ? ITA_NNLS : ITA_UCLS;
  if (!weights) {
    for (size_t h = 0; h < free_count; ++h)
      for (size_t i = 0; i < n; ++i) design[h * rows + i] = a[i * k + o->fixed_count + h];
    if (extra) {
      ridge_rows (design, n, free_count, problem->lambda_s);
      memset (target + n, 0, extra * sizeof (double));
    }
    ita_status status = check_design (design, rows, free_count);
    if (status != ITA_OK) return status;
  }
  for (size_t j = 0; j < p; ++j) {
    int any = !weights;
    for (size_t i = 0; i < n; ++i) {
      double weight = weights ? weights[i * p + j] : 1;
      target[i] = 0;
      if (weight) {
        any = 1;
        target[i] = x[i * p + j];
        for (size_t h = 0; h < o->fixed_count; ++h) target[i] -= a[i * k + h] * s[h * p + j];
        target[i] *= weight;
      }
      if (weights)
        for (size_t h = 0; h < free_count; ++h) design[h * rows + i] = weight * a[i * k + o->fixed_count + h];
    }
    if (!any) continue;
    if (weights) {
      if (!ita_valid (target, 1, n) || !ita_valid (design, free_count, n)) return ITA_NUMERIC;
      ita_status status = check_design (design, rows, free_count);
      if (status != ITA_OK) return status;
    }
    ita_status status =
        solve_row (target, design, rows, free_count, method, &o->inner, work->coef, &result->inner_report);
    if (status != ITA_OK) return status;
    for (size_t h = 0; h < free_count; ++h) s[(o->fixed_count + h) * p + j] = work->coef[h];
  }
  return ITA_OK;
}

/* Evaluate one second difference. */
static long double
second_difference (const double *row, size_t j)
{
  return ((long double)row[j] - row[j + 1]) + ((long double)row[j + 2] - row[j + 1]);
}

/* Add the penalties on the free spectra. */
static long double
spectral_penalty (long double value, const ita_unmix_result *result, const mcr_problem *problem)
{
  size_t k = result->s->rows, p = result->s->cols, fixed = problem->base->fixed_count;
  if (problem->lambda_s > 0) {
    long double scale = sqrtl (problem->lambda_s);
    for (size_t z = fixed * p; z < k * p; ++z) {
      long double scaled = scale * result->s->data[z];
      value += scaled * scaled;
    }
  }
  if (problem->smoothness > 0) {
    long double scale = sqrtl (problem->smoothness);
    for (size_t h = fixed; h < k; ++h)
      for (size_t j = 0; j + 2 < p; ++j) {
        long double scaled = scale * second_difference (result->s->data + h * p, j);
        value += scaled * scaled;
      }
  }
  return value;
}

/* The spectral subproblem holds A fixed, so its ridge penalty is constant. */
static double
smooth_objective (const ita_unmix_result *result, const mcr_problem *problem, const long double *r)
{
  long double rss = 0;
  for (size_t z = 0; z < result->residual->rows * result->residual->cols; ++z) rss += r[z] * r[z];
  return (double)spectral_penalty (rss, result, problem);
}

/* Solve the coupled spectral subproblem by exact cyclic coordinate minimisation. */
static ita_status
mcr_smooth_spectra (const mcr_problem *problem, ita_unmix_result *result, long double *r)
{
  const ita_mcr_options *o = problem->base;
  const double *a = result->a->data;
  double *s = result->s->data;
  size_t n = result->a->rows, p = result->s->cols, k = result->s->rows;
  for (size_t z = 0; z < n * p; ++z) r[z] = result->residual->data[z];
  ita_report *report = &result->inner_report;
  double old = smooth_objective (result, problem, r);
  *report = (ita_report){ITA_STOP_NONE, 0, old};
  if (!isfinite (old)) { report->reason = ITA_STOP_NUMERIC; return ITA_NUMERIC; }
  if (o->inner.abs_tol > 0 && old <= o->inner.abs_tol) { report->reason = ITA_STOP_ABSOLUTE; return ITA_OK; }

  for (size_t sweep = 0; sweep < o->inner.max_iter; ++sweep) {
    int changed = 0;
    for (size_t h = o->fixed_count; h < k; ++h) {
      double *row = s + h * p;
      long double diagonal = problem->lambda_s;
      for (size_t i = 0; i < n; ++i) diagonal += (long double)a[i * k + h] * a[i * k + h];
      for (size_t j = 0; j < p; ++j) {
        /* Form the half-gradient and half-curvature along this coordinate. */
        long double gradient = (long double)problem->lambda_s * row[j], curvature = diagonal;
        for (size_t i = 0; i < n; ++i) gradient -= a[i * k + h] * r[i * p + j];
        size_t first = j > 1 ? j - 2 : 0;
        for (size_t t = first; t <= j && t + 2 < p; ++t) {
          int coefficient = j - t == 1 ? -2 : 1;
          gradient += (long double)problem->smoothness * coefficient * second_difference (row, t);
          curvature += (long double)problem->smoothness * coefficient * coefficient;
        }
        if (!(curvature > 0) || !isfinite (curvature) || !isfinite (gradient)) {
          report->reason = ITA_STOP_NUMERIC;
          return ITA_NUMERIC;
        }
        long double next = row[j] - gradient / curvature;
        if (o->nonnegative && next < 0) next = 0;
        double ordinate = (double)next;
        if (!isfinite (ordinate)) { report->reason = ITA_STOP_NUMERIC; return ITA_NUMERIC; }
        long double change = (long double)ordinate - row[j];
        if (change != 0) {
          row[j] = ordinate;
          changed = 1;
          for (size_t i = 0; i < n; ++i) r[i * p + j] -= change * a[i * k + h];
        }
      }
    }
    double value = smooth_objective (result, problem, r);
    *report = (ita_report){ITA_STOP_NONE, sweep + 1, value};
    if (!isfinite (value)) { report->reason = ITA_STOP_NUMERIC; return ITA_NUMERIC; }
    if (value > old + 1e-10 * fmax (old, DBL_MIN)) { report->reason = ITA_STOP_INCREASE; return ITA_INCREASE; }
    if (o->inner.abs_tol > 0 && value <= o->inner.abs_tol) { report->reason = ITA_STOP_ABSOLUTE; return ITA_OK; }
    double improvement = old - value;
    if (!changed ||
        (o->inner.rel_tol > 0 && improvement >= 0 && improvement <= o->inner.rel_tol * fmax (old, DBL_MIN))) {
      report->reason = ITA_STOP_RELATIVE;
      return ITA_OK;
    }
    old = value;
  }
  report->reason = ITA_STOP_LIMIT;
  return ITA_CONVERGENCE;
}

/* Store raw residuals and report the full loss. */
static double
mcr_objective (const double *x, ita_unmix_result *result, const mcr_problem *problem)
{
  if (problem->huber) return huber_objective (x, result, problem->huber);
  long double value = result_residual (x, result);
  if (problem->lambda_a > 0) {
    long double scale = sqrtl (problem->lambda_a);
    for (size_t z = 0; z < result->a->rows * result->a->cols; ++z) {
      long double scaled = scale * result->a->data[z];
      value += scaled * scaled;
    }
  }
  return (double)spectral_penalty (value, result, problem);
}

/* Check Huber's data domain only on cells that contribute to the loss. */
static ita_status
validate_huber (const double *x, size_t n, size_t p, const ita_huber_mcr_options *options)
{
  if (!x || !ita_product (n, p, sizeof (double)) || !isfinite (options->delta) || !(options->delta > 0))
    return ITA_INVALID;
  if (options->weights)
    for (size_t j = 0; j < p; ++j) if (!isfinite (options->weights[j]) || options->weights[j] < 0) return ITA_INVALID;
  int included = 0;
  for (size_t z = 0; z < n * p; ++z) if (huber_weight (options, z, p) > 0) {
    if (!isfinite (x[z])) return ITA_INVALID;
    included = 1;
  }
  return included ? ITA_OK : ITA_RANK;
}

/* Alternate fits and keep complete outer iterates. */
static ita_status
mcr_solve (const double *x, size_t n, size_t p, size_t k, const mcr_problem *problem, ita_unmix_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  const ita_mcr_options *o = problem->base;
  const ita_huber_mcr_options *huber = problem->huber;
  double lambda_a = problem->lambda_a, lambda_s = problem->lambda_s, smoothness = problem->smoothness;
  if (!k || k > p || o->fixed_count > k || k - o->fixed_count > n || (problem->legacy_domain && k > n) ||
      !isfinite (lambda_a) || lambda_a < 0 || !isfinite (lambda_s) || lambda_s < 0 || !isfinite (smoothness) ||
      smoothness < 0 || (o->fixed_count && !ita_valid (o->fixed, o->fixed_count, p)) ||
      (o->initial_s && !ita_valid (o->initial_s, k, p)) || !ita_control_valid (&o->control) ||
      !ita_control_valid (&o->inner) || (o->closure && !o->nonnegative) || o->control.max_iter == SIZE_MAX)
    return ITA_INVALID;
  ita_status status = huber ? validate_huber (x, n, p, huber) : ita_valid (x, n, p) ? ITA_OK : ITA_INVALID;
  if (status != ITA_OK) return status;
  if (!ita_product (o->control.max_iter + 1, 1, sizeof (double))) return ITA_OVERFLOW;
  if (o->nonnegative) {
    if (problem->legacy_domain)
      for (size_t z = 0; z < n * p; ++z) if (x[z] < 0) return ITA_INVALID;
    for (size_t z = 0; z < o->fixed_count * p; ++z) if (o->fixed[z] < 0) return ITA_INVALID;
    if (o->initial_s)
      for (size_t z = 0; z < k * p; ++z) if (o->initial_s[z] < 0) return ITA_INVALID;
  }
  size_t free_count = k - o->fixed_count;
  int smooth = free_count && smoothness > 0;
  if (smooth && (!lambda_a || !lambda_s)) return ITA_INVALID;
  if (smooth && !ita_product (n, p, sizeof (long double))) return ITA_OVERFLOW;
  size_t extra_a = lambda_a > 0 ? k : 0, extra_s = lambda_s > 0 ? free_count : 0;
  if (p > SIZE_MAX - extra_a || n > SIZE_MAX - extra_s) return ITA_OVERFLOW;
  size_t contribution_rows = p + extra_a, signal_rows = n + extra_s;
  size_t max_dim = signal_rows > contribution_rows ? signal_rows : contribution_rows;
  if (!ita_product (max_dim, k, sizeof (double))) return ITA_OVERFLOW;
  ita_unmix_result *result = NULL;
  status = result_new (n, p, k, &result);
  if (status != ITA_OK) return status;
  mcr_workspace work = {malloc (max_dim * k * sizeof (double)), malloc (max_dim * sizeof (double)),
                        malloc (k * sizeof (double)), huber ? malloc (n * p * sizeof (double)) : NULL,
                        smooth ? malloc (n * p * sizeof (long double)) : NULL};
  double *previous_s = malloc (k * p * sizeof (double)), *previous_a = malloc (n * k * sizeof (double));
  result->history = malloc ((o->control.max_iter + 1) * sizeof (double));
  if (!work.design || !work.target || !work.coef || (huber && !work.weights) || (smooth && !work.smooth_residual) ||
      !previous_s || !previous_a || !result->history) {
    status = ITA_ALLOC;
    goto failed;
  }
  if (o->initial_s) memcpy (result->s->data, o->initial_s, k * p * sizeof (double));
  else {
    ita_rng rng;
    ita_rng_seed (&rng, o->seed);
    double scale = 0;
    for (size_t z = 0; z < n * p; ++z) if (!huber || huber_weight (huber, z, p) > 0) scale = fmax (scale, fabs (x[z]));
    if (scale == 0) scale = 1;
    for (size_t z = 0; z < k * p; ++z) result->s->data[z] = scale * (0.1 + ita_rng_uniform (&rng));
  }
  if (o->fixed_count) memcpy (result->s->data, o->fixed, o->fixed_count * p * sizeof (double));
  if (huber) huber_weights (huber, n, p, NULL, work.weights);
  status = mcr_contributions (x, problem, result, &work);
  if (status != ITA_OK && status != ITA_CONVERGENCE) goto failed;
  double old = mcr_objective (x, result, problem);
  if (!isfinite (old)) { status = ITA_NUMERIC; goto failed; }
  result->history[0] = old;
  result->history_length = 1;
  result->report = (ita_report){ITA_STOP_NONE, 0, old};
  if (status == ITA_CONVERGENCE) { result->report.reason = ITA_STOP_LIMIT; goto retained; }
  int direct = !free_count && !huber;
  if (direct || (o->control.abs_tol > 0 && old <= o->control.abs_tol)) {
    result->report.reason = direct ? ITA_STOP_DIRECT : ITA_STOP_ABSOLUTE;
    status = ITA_OK;
    goto retained;
  }
  for (size_t iteration = 0; iteration < o->control.max_iter; ++iteration) {
    memcpy (previous_s, result->s->data, k * p * sizeof (double));
    memcpy (previous_a, result->a->data, n * k * sizeof (double));
    /* Freeze the same Huber quadratic throughout both factor updates. */
    if (huber) huber_weights (huber, n, p, result->residual->data, work.weights);
    if (free_count) {
      status =
          smooth ? mcr_smooth_spectra (problem, result, work.smooth_residual) : mcr_spectra (x, problem, result, &work);
      if (status == ITA_CONVERGENCE || (!problem->legacy_domain && status == ITA_INCREASE)) goto restore;
      if (status != ITA_OK) goto failed;
    }
    status = mcr_contributions (x, problem, result, &work);
    if (status == ITA_CONVERGENCE || (!problem->legacy_domain && status == ITA_INCREASE)) goto restore;
    if (status != ITA_OK) goto failed;
    double value = mcr_objective (x, result, problem);
    if (!isfinite (value)) { status = ITA_NUMERIC; goto failed; }
    result->history[result->history_length++] = value;
    result->report = (ita_report){ITA_STOP_NONE, iteration + 1, value};
    if (value > old + 1e-10 * fmax (DBL_MIN, old)) {
      result->report.reason = ITA_STOP_INCREASE;
      status = ITA_INCREASE;
      goto retained;
    }
    double improvement = old - value;
    if (o->control.abs_tol > 0 && value <= o->control.abs_tol) {
      result->report.reason = ITA_STOP_ABSOLUTE;
      status = ITA_OK;
      goto retained;
    }
    if (o->control.rel_tol > 0 && improvement >= 0 && improvement <= o->control.rel_tol * fmax (old, DBL_MIN)) {
      result->report.reason = ITA_STOP_RELATIVE;
      status = ITA_OK;
      goto retained;
    }
    old = value;
  }
  result->report.reason = ITA_STOP_LIMIT;
  status = ITA_CONVERGENCE;
  goto retained;
restore:
  memcpy (result->s->data, previous_s, k * p * sizeof (double));
  memcpy (result->a->data, previous_a, n * k * sizeof (double));
  result->report.reason = status == ITA_INCREASE ? ITA_STOP_INCREASE : ITA_STOP_LIMIT;
retained:
  *out = result;
  goto done;
failed:
  ita_unmix_result_free (result);
done:
  free (work.design);
  free (work.target);
  free (work.coef);
  free (work.weights);
  free (work.smooth_residual);
  free (previous_s);
  free (previous_a);
  return status;
}

ita_status
ita_mcr (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *options, ita_unmix_result **out)
{
  ita_mcr_options defaults = ita_mcr_options_default ();
  mcr_problem problem = {.base = options ? options : &defaults, .legacy_domain = 1};
  return mcr_solve (x, n, p, k, &problem, out);
}

ita_ridge_mcr_options
ita_ridge_mcr_options_default (void)
{
  return (ita_ridge_mcr_options){ita_mcr_options_default (), 1e-3, 1e-3};
}

ita_status
ita_ridge_mcr (const double *x, size_t n, size_t p, size_t k, const ita_ridge_mcr_options *options,
               ita_unmix_result **out)
{
  ita_ridge_mcr_options defaults = ita_ridge_mcr_options_default ();
  const ita_ridge_mcr_options *o = options ? options : &defaults;
  mcr_problem problem = {&o->mcr, NULL, o->lambda_a, o->lambda_s, 0, 1};
  return mcr_solve (x, n, p, k, &problem, out);
}

ita_huber_mcr_options
ita_huber_mcr_options_default (void)
{
  return (ita_huber_mcr_options){ita_mcr_options_default (), 1, NULL, NULL};
}

ita_status
ita_huber_mcr (const double *x, size_t n, size_t p, size_t k, const ita_huber_mcr_options *options,
               ita_unmix_result **out)
{
  ita_huber_mcr_options defaults = ita_huber_mcr_options_default ();
  const ita_huber_mcr_options *o = options ? options : &defaults;
  mcr_problem problem = {.base = &o->mcr, .huber = o};
  return mcr_solve (x, n, p, k, &problem, out);
}

ita_smooth_mcr_options
ita_smooth_mcr_options_default (void)
{
  return (ita_smooth_mcr_options){ita_mcr_options_default (), 1, 1e-3, 1e-3};
}

ita_status
ita_smooth_mcr (const double *x, size_t n, size_t p, size_t k, const ita_smooth_mcr_options *options,
                ita_unmix_result **out)
{
  ita_smooth_mcr_options defaults = ita_smooth_mcr_options_default ();
  const ita_smooth_mcr_options *o = options ? options : &defaults;
  mcr_problem problem = {&o->mcr, NULL, o->lambda_a, o->lambda_s, o->smoothness, 0};
  return mcr_solve (x, n, p, k, &problem, out);
}
