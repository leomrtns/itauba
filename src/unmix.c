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
  double kkt_tol =
      128 * DBL_EPSILON *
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

/* Fit each row. A padded design has q>p and caller-owned scratch to append its zero targets. */
static ita_status
fit_rows (const double *x, size_t n, size_t p, const double *s, size_t q, size_t k, ita_fit_method method,
          const ita_control *control, double *a, ita_report *report, double *scratch)
{
  *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  ita_status status = check_design (s, q, k);
  if (status != ITA_OK) return status;
  if (scratch) memset (scratch + p, 0, (q - p) * sizeof (double));
  ita_status overall = ITA_OK;
  report->objective = 0;
  report->reason = method == ITA_UCLS ? ITA_STOP_DIRECT : ITA_STOP_RELATIVE;
  for (size_t i = 0; i < n; ++i) {
    ita_report row;
    const double *target = x + i * p;
    if (scratch) { memcpy (scratch, target, p * sizeof (double)); target = scratch; }
    status = solve_row (target, s, q, k, method, control, a + i * k, &row);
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

/* Add the ridge rows to a design stored with columns as contiguous arrays. */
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

/* Fit contributions with an optional augmented design, reusing the outer solver's workspace. */
static ita_status
mcr_contributions (const double *x, const ita_control *control, ita_fit_method method, double lambda_a,
                   ita_unmix_result *result, double *design, double *target, ita_report *report)
{
  const double *s = result->s->data;
  size_t n = result->a->rows, p = result->s->cols, k = result->s->rows;
  if (lambda_a == 0) return ita_fit_into (x, n, p, s, k, method, control, result->a->data, report);

  size_t q = p + k;
  for (size_t h = 0; h < k; ++h) memcpy (design + h * q, s + h * p, p * sizeof (double));
  ridge_rows (design, p, k, lambda_a);
  return fit_rows (x, n, p, design, q, k, method, control, result->a->data, report, target);
}

/* Keep data-only residuals in the result and compute the full objective for the stopping rule and history. */
static double
mcr_objective (const double *x, ita_unmix_result *result, size_t fixed_count, double lambda_a, double lambda_s)
{
  long double value = result_residual (x, result);
  size_t k = result->s->rows, p = result->s->cols;
  if (lambda_a > 0) {
    long double scale = sqrtl (lambda_a);
    for (size_t z = 0; z < result->a->rows * k; ++z) {
      long double scaled = scale * result->a->data[z];
      value += scaled * scaled;
    }
  }
  if (lambda_s > 0) {
    long double scale = sqrtl (lambda_s);
    for (size_t z = fixed_count * p; z < k * p; ++z) {
      long double scaled = scale * result->s->data[z];
      value += scaled * scaled;
    }
  }
  return (double)value;
}

/* Alternate fits, recording complete objectives. A nested limit restores the saved complete factors. */
static ita_status
mcr_solve (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *o, double lambda_a, double lambda_s,
           ita_unmix_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!isfinite (lambda_a) || lambda_a < 0 || !isfinite (lambda_s) || lambda_s < 0 || !ita_valid (x, n, p) || !k ||
      k > n || k > p || o->fixed_count > k || (o->fixed_count && !ita_valid (o->fixed, o->fixed_count, p)) ||
      (o->initial_s && !ita_valid (o->initial_s, k, p)) || !ita_control_valid (&o->control) ||
      !ita_control_valid (&o->inner) || (o->closure && !o->nonnegative) || o->control.max_iter == SIZE_MAX)
    return ITA_INVALID;
  if (!ita_product (o->control.max_iter + 1, 1, sizeof (double))) return ITA_OVERFLOW;
  if (o->nonnegative) {
    for (size_t z = 0; z < n * p; ++z) if (x[z] < 0) return ITA_INVALID;
    for (size_t z = 0; z < o->fixed_count * p; ++z) if (o->fixed[z] < 0) return ITA_INVALID;
    if (o->initial_s)
      for (size_t z = 0; z < k * p; ++z) if (o->initial_s[z] < 0) return ITA_INVALID;
  }
  size_t free_count = k - o->fixed_count;
  size_t extra_a = lambda_a > 0 ? k : 0;
  size_t extra_s = lambda_s > 0 ? free_count : 0;
  if (p > SIZE_MAX - extra_a || n > SIZE_MAX - extra_s) return ITA_OVERFLOW;
  size_t contribution_rows = p + extra_a, signal_rows = n + extra_s;
  size_t max_dim = signal_rows > contribution_rows ? signal_rows : contribution_rows;
  if (!ita_product (max_dim, k, sizeof (double))) return ITA_OVERFLOW;
  ita_unmix_result *result = NULL;
  ita_status status = result_new (n, p, k, &result);
  if (status != ITA_OK) return status;
  double *design = NULL, *target = NULL, *coef = NULL, *previous_s = NULL, *previous_a = NULL;
  design = malloc (max_dim * k * sizeof (double));
  target = malloc (max_dim * sizeof (double));
  coef = malloc (k * sizeof (double));
  previous_s = malloc (k * p * sizeof (double));
  previous_a = malloc (n * k * sizeof (double));
  result->history = malloc ((o->control.max_iter + 1) * sizeof (double));
  if (!design || !target || !coef || !previous_s || !previous_a || !result->history) {
    status = ITA_ALLOC;
    goto failed;
  }
  if (o->initial_s) memcpy (result->s->data, o->initial_s, k * p * sizeof (double));
  else {
    ita_rng rng;
    ita_rng_seed (&rng, o->seed);
    double scale = 0;
    for (size_t z = 0; z < n * p; ++z) scale = fmax (scale, fabs (x[z]));
    if (scale == 0) scale = 1;
    for (size_t z = 0; z < k * p; ++z) result->s->data[z] = scale * (0.1 + ita_rng_uniform (&rng));
  }
  if (o->fixed_count) memcpy (result->s->data, o->fixed, o->fixed_count * p * sizeof (double));
  ita_fit_method method = o->closure ? ITA_FCLS : o->nonnegative ? ITA_NNLS : ITA_UCLS;
  ita_fit_method signal_method = o->nonnegative ? ITA_NNLS : ITA_UCLS;
  ita_report inner;
  status = mcr_contributions (x, &o->inner, method, lambda_a, result, design, target, &inner);
  result->inner_report = inner;
  if (status != ITA_OK && status != ITA_CONVERGENCE) goto failed;
  double old = mcr_objective (x, result, o->fixed_count, lambda_a, lambda_s);
  if (!isfinite (old)) { status = ITA_NUMERIC; goto failed; }
  result->history[0] = old;
  result->history_length = 1;
  result->report = (ita_report){ITA_STOP_NONE, 0, old};
  if (status == ITA_CONVERGENCE) { result->report.reason = ITA_STOP_LIMIT; goto retained; }
  if (!free_count || (o->control.abs_tol > 0 && old <= o->control.abs_tol)) {
    result->report.reason = !free_count ? ITA_STOP_DIRECT : ITA_STOP_ABSOLUTE;
    status = ITA_OK;
    goto retained;
  }
  for (size_t iteration = 0; iteration < o->control.max_iter; ++iteration) {
    memcpy (previous_s, result->s->data, k * p * sizeof (double));
    memcpy (previous_a, result->a->data, n * k * sizeof (double));
    /* The free-signal design is shared by all ordinates in this update. */
    for (size_t h = 0; h < free_count; ++h)
      for (size_t i = 0; i < n; ++i) design[h * signal_rows + i] = result->a->data[i * k + o->fixed_count + h];
    if (extra_s) { ridge_rows (design, n, free_count, lambda_s); memset (target + n, 0, extra_s * sizeof (double)); }
    status = check_design (design, signal_rows, free_count);
    if (status != ITA_OK) goto failed;
    /* Fit free signal ordinates independently with the fixed contribution removed. */
    for (size_t j = 0; j < p; ++j) {
      for (size_t i = 0; i < n; ++i) {
        target[i] = x[i * p + j];
        for (size_t h = 0; h < o->fixed_count; ++h)
          target[i] -= result->a->data[i * k + h] * result->s->data[h * p + j];
      }
      status = solve_row (target, design, signal_rows, free_count, signal_method, &o->inner, coef, &inner);
      result->inner_report = inner;
      if (status != ITA_OK) {
        if (status == ITA_CONVERGENCE) goto inner_limited;
        goto failed;
      }
      for (size_t h = 0; h < free_count; ++h) result->s->data[(o->fixed_count + h) * p + j] = coef[h];
    }
    status = mcr_contributions (x, &o->inner, method, lambda_a, result, design, target, &inner);
    result->inner_report = inner;
    if (status != ITA_OK) {
      if (status == ITA_CONVERGENCE) goto inner_limited;
      goto failed;
    }
    double value = mcr_objective (x, result, o->fixed_count, lambda_a, lambda_s);
    result->history[result->history_length++] = value;
    result->report = (ita_report){ITA_STOP_NONE, iteration + 1, value};
    if (!isfinite (value)) { status = ITA_NUMERIC; goto failed; }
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
inner_limited:
  memcpy (result->s->data, previous_s, k * p * sizeof (double));
  memcpy (result->a->data, previous_a, n * k * sizeof (double));
  result->report.reason = ITA_STOP_LIMIT;
retained:
  *out = result;
  goto done;
failed:
  ita_unmix_result_free (result);
done:
  free (design);
  free (target);
  free (coef);
  free (previous_s);
  free (previous_a);
  return status;
}

/* Fit the classical objective without penalties. */
ita_status
ita_mcr (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *options, ita_unmix_result **out)
{
  ita_mcr_options defaults = ita_mcr_options_default ();
  return mcr_solve (x, n, p, k, options ? options : &defaults, 0, 0, out);
}

/* Construct ridge controls for unit-scale data. */
ita_ridge_mcr_options
ita_ridge_mcr_options_default (void)
{
  return (ita_ridge_mcr_options){ita_mcr_options_default (), 1e-3, 1e-3};
}

/* Fit contributions and free spectra against the ridge-regularised objective. */
ita_status
ita_ridge_mcr (const double *x, size_t n, size_t p, size_t k, const ita_ridge_mcr_options *options,
               ita_unmix_result **out)
{
  ita_ridge_mcr_options defaults = ita_ridge_mcr_options_default ();
  const ita_ridge_mcr_options *o = options ? options : &defaults;
  return mcr_solve (x, n, p, k, &o->mcr, o->lambda_a, o->lambda_s, out);
}
