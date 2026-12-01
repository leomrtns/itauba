/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   Constrained least squares by feasible active-set steps and QR subproblems. */
/*! \file unmix.c
    \brief Feasible constrained coefficient fits and MCR outer alternation; nested solver limits
   retain complete iterates.
 */
#include "itauba/unmix.h"
#include "internal.h"

/* Form signed reconstruction errors and accumulate their sum of squares for one observation. */
static double
residual (const double *x, const double *s, size_t p, size_t k, const double *a, double *r)
{
  double rss = 0;
  for (size_t j = 0; j < p; ++j) {
    long double value = x[j];
    for (size_t h = 0; h < k; ++h)
      value -= (long double)a[h] * s[h * p + j];
    r[j] = (double)value;
    rss += r[j] * r[j];
  }
  return rss;
}

/* Solve one passive NNLS/simplex face by QR; eliminate an anchor coefficient to enforce closure. */
static ita_status
subset_solve (const double *s, size_t p, size_t k, const double *x, const unsigned char *active,
              int closure, double *candidate, double *design, double *target, double *coef,
              size_t *ids)
{
  size_t count = 0;
  for (size_t h = 0; h < k; ++h)
    if (active[h])
      ids[count++] = h;
  memset (candidate, 0, k * sizeof (double));
  if (!count)
    return ITA_OK;
  size_t columns = count - (closure ? 1 : 0);
  if (!columns) {
    candidate[ids[0]] = 1;
    return ITA_OK;
  }
  for (size_t j = 0; j < p; ++j) {
    target[j] = x[j] - (closure ? s[ids[0] * p + j] : 0);
    for (size_t h = 0; h < columns; ++h)
      design[j * columns + h] =
          s[ids[h + (closure ? 1 : 0)] * p + j] - (closure ? s[ids[0] * p + j] : 0);
  }
  ita_status status = ita_lstsq (design, p, columns, target, coef);
  if (status != ITA_OK)
    return status;
  double sum = 0;
  for (size_t h = 0; h < columns; ++h) {
    candidate[ids[h + (closure ? 1 : 0)]] = coef[h];
    sum += coef[h];
  }
  if (closure)
    candidate[ids[0]] = 1 - sum;
  return ITA_OK;
}

/* Maintain feasibility while adding/removing active coefficients, checking limits and KKT
 * stationarity. */
static ita_status
solve_row (const double *x, const double *s, size_t p, size_t k, ita_fit_method method,
           const ita_control *c, double *a, ita_report *report)
{
  double *r = NULL, *candidate = NULL, *design = NULL, *target = NULL, *coef = NULL,
         *gradient = NULL;
  unsigned char *active = NULL;
  size_t *ids = NULL;
  ita_status status = ITA_ALLOC;
  memset (a, 0, k * sizeof (double));
  *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  r = malloc (p * sizeof (double));
  candidate = calloc (k, sizeof (double));
  design = malloc (p * k * sizeof (double));
  target = malloc (p * sizeof (double));
  coef = malloc (k * sizeof (double));
  gradient = malloc (k * sizeof (double));
  active = calloc (k, sizeof (unsigned char));
  ids = malloc (k * sizeof (size_t));
  if (!r || !candidate || !design || !target || !coef || !gradient || !active || !ids)
    goto done;
  if (method == ITA_UCLS) {
    memset (active, 1, k * sizeof (unsigned char));
    status = subset_solve (s, p, k, x, active, 0, a, design, target, coef, ids);
    report->reason = status == ITA_OK ? ITA_STOP_DIRECT : ITA_STOP_NUMERIC;
    report->objective = residual (x, s, p, k, a, r);
    if (!isfinite (report->objective))
      status = ITA_NUMERIC;
    goto done;
  }
  if (method == ITA_FCLS) {
    size_t first = 0;
    double best = INFINITY;
    for (size_t h = 0; h < k; ++h) {
      double value = 0;
      for (size_t j = 0; j < p; ++j)
        value += (x[j] - s[h * p + j]) * (x[j] - s[h * p + j]);
      if (value < best) {
        best = value;
        first = h;
      }
    }
    a[first] = 1;
    active[first] = 1;
  }
  double old = residual (x, s, p, k, a, r);
  if (!isfinite (old)) {
    status = ITA_NUMERIC;
    goto done;
  }
  /* KKT comparisons are scale relative; QR is applied to the original design. */
  double design_norm = 0, target_norm = ita_dot (x, x, p);
  for (size_t h = 0; h < k; ++h)
    design_norm = fmax (design_norm, ita_dot (s + h * p, s + h * p, p));
  if (!(design_norm > 0) || !isfinite (design_norm) || !isfinite (target_norm)) {
    status = ITA_NUMERIC;
    goto done;
  }
  double kkt_tol =
      128 * DBL_EPSILON *
      fmax (DBL_MIN, sqrt (design_norm) *
                         (sqrt (target_norm) + (method == ITA_FCLS ? sqrt (design_norm) : 0)));
  if (c->abs_tol > 0 && old <= c->abs_tol) {
    report->reason = ITA_STOP_ABSOLUTE;
    status = ITA_OK;
    goto finished;
  }
  status = ITA_CONVERGENCE;
  for (size_t iteration = 0; iteration < c->max_iter; ++iteration) {
    size_t enter = k;
    double largest = kkt_tol, level = 0;
    if (method == ITA_FCLS) {
      for (size_t h = 0; h < k; ++h)
        if (active[h])
          level += a[h] * ita_dot (s + h * p, r, p);
    }
    for (size_t h = 0; h < k; ++h) {
      gradient[h] = ita_dot (s + h * p, r, p);
      if (!active[h] && gradient[h] - level > largest) {
        largest = gradient[h] - level;
        enter = h;
      }
    }
    /* Active coefficients already minimise the residual on their face. */
    if (enter == k) {
      report->reason = ITA_STOP_RELATIVE;
      status = ITA_OK;
      break;
    }
    active[enter] = 1;
    status =
        subset_solve (s, p, k, x, active, method == ITA_FCLS, candidate, design, target, coef, ids);
    if (status != ITA_OK)
      goto done;
    /* Walk towards the unrestricted face optimum, removing blocking variables.
       Every step remains feasible, including FCLS's equality constraint. */
    for (size_t inner = 0; inner <= k; ++inner) {
      double alpha = 1;
      size_t block = k;
      for (size_t h = 0; h < k; ++h)
        if (active[h] && candidate[h] <= 0) {
          double fraction = a[h] / (a[h] - candidate[h]);
          if (fraction < alpha) {
            alpha = fraction;
            block = h;
          }
        }
      if (block == k) {
        memcpy (a, candidate, k * sizeof (double));
        break;
      }
      for (size_t h = 0; h < k; ++h)
        a[h] += alpha * (candidate[h] - a[h]);
      active[block] = 0;
      a[block] = 0;
      status = subset_solve (s, p, k, x, active, method == ITA_FCLS, candidate, design, target,
                             coef, ids);
      if (status != ITA_OK)
        goto done;
      if (inner == k) {
        status = ITA_NUMERIC;
        goto done;
      }
    }
    double value = residual (x, s, p, k, a, r);
    report->iterations = iteration + 1;
    if (!isfinite (value)) {
      status = ITA_NUMERIC;
      goto done;
    }
    if (value > old + 512 * DBL_EPSILON * fmax (DBL_MIN, old + target_norm)) {
      report->reason = ITA_STOP_INCREASE;
      status = ITA_INCREASE;
      old = value;
      goto finished;
    }
    double improvement = old - value;
    old = value;
    if (c->abs_tol > 0 && value <= c->abs_tol) {
      report->reason = ITA_STOP_ABSOLUTE;
      status = ITA_OK;
      break;
    }
    if (c->rel_tol > 0 && improvement >= 0 && improvement <= c->rel_tol * fmax (value, DBL_MIN)) {
      report->reason = ITA_STOP_RELATIVE;
      status = ITA_OK;
      break;
    }
    status = ITA_CONVERGENCE;
  }
  if (status == ITA_CONVERGENCE) {
    /* A solution obtained by the last permitted active-set addition is checked
       for KKT stationarity before reporting a limit. */
    double level = 0, violation = 0;
    if (method == ITA_FCLS)
      for (size_t h = 0; h < k; ++h)
        level += a[h] * ita_dot (s + h * p, r, p);
    for (size_t h = 0; h < k; ++h)
      if (!active[h])
        violation = fmax (violation, ita_dot (s + h * p, r, p) - level);
    if (violation <= kkt_tol) {
      status = ITA_OK;
      report->reason = ITA_STOP_RELATIVE;
    } else
      report->reason = ITA_STOP_LIMIT;
  }
finished:
  report->objective = old;
done:
  if (status != ITA_OK && status != ITA_CONVERGENCE && status != ITA_INCREASE) {
    report->reason = ITA_STOP_NUMERIC;
  }
  free (r);
  free (candidate);
  free (design);
  free (target);
  free (coef);
  free (gradient);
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
  if (!design || !y || !coef) {
    free (design);
    free (y);
    free (coef);
    return ITA_ALLOC;
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t h = 0; h < k; ++h)
      design[j * k + h] = s[h * p + j];
  ita_status status = ita_lstsq (design, p, k, y, coef);
  free (design);
  free (y);
  free (coef);
  return status;
}

/* Fit fixed references into caller-owned coefficient storage. */
ita_status
ita_fit_into (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
              const ita_control *control, double *a, ita_report *report)
{
  ita_control defaults = ita_control_default ();
  const ita_control *c = control ? control : &defaults;
  if (report)
    *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  if (!a || !report || !ita_valid (x, n, p) || !ita_valid (s, k, p) || k > p ||
      !ita_product (n, k, sizeof (double)) || !ita_control_valid (c) || method < ITA_UCLS ||
      method > ITA_FCLS)
    return ITA_INVALID;
  ita_status status = check_design (s, p, k);
  if (status != ITA_OK)
    return status;
  ita_status overall = ITA_OK;
  report->objective = 0;
  report->reason = method == ITA_UCLS ? ITA_STOP_DIRECT : ITA_STOP_RELATIVE;
  for (size_t i = 0; i < n; ++i) {
    ita_report row;
    status = solve_row (x + i * p, s, p, k, method, c, a + i * k, &row);
    if (status != ITA_OK && status != ITA_CONVERGENCE) {
      *report = row;
      return status;
    }
    report->iterations = report->iterations > row.iterations ? report->iterations : row.iterations;
    report->objective += row.objective;
    if (!isfinite (report->objective)) {
      report->reason = ITA_STOP_NUMERIC;
      return ITA_NUMERIC;
    }
    if (status == ITA_CONVERGENCE) {
      overall = status;
      report->reason = ITA_STOP_LIMIT;
    } else if (overall == ITA_OK && row.reason == ITA_STOP_ABSOLUTE)
      report->reason = ITA_STOP_ABSOLUTE;
  }
  return overall;
}

/* Destroy fixed-fitting or MCR factors, residuals and history. */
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
  if (!*out)
    return ITA_ALLOC;
  ita_status status = ita_matrix_new (n, k, &(*out)->a);
  if (status == ITA_OK)
    status = ita_matrix_new (k, p, &(*out)->s);
  if (status == ITA_OK)
    status = ita_matrix_new (n, p, &(*out)->residual);
  if (status != ITA_OK) {
    ita_unmix_result_free (*out);
    *out = NULL;
  }
  return status;
}

/* Recompute the entire signed residual matrix after a complete factor update. */
static double
result_residual (const double *x, ita_unmix_result *result)
{
  size_t n = result->a->rows, k = result->a->cols, p = result->s->cols;
  double rss = 0;
  for (size_t i = 0; i < n; ++i)
    rss += residual (x + i * p, result->s->data, p, k, result->a->data + i * k,
                     result->residual->data + i * p);
  return rss;
}

/* Fit contributions against an exact fixed reference matrix. */
ita_status
ita_fit (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
         const ita_control *control, ita_unmix_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !ita_valid (s, k, p) || k > p)
    return ITA_INVALID;
  ita_unmix_result *result = NULL;
  ita_status status = result_new (n, p, k, &result);
  if (status != ITA_OK)
    return status;
  memcpy (result->s->data, s, k * p * sizeof (double));
  status = ita_fit_into (x, n, p, s, k, method, control, result->a->data, &result->report);
  if (status != ITA_OK && status != ITA_CONVERGENCE) {
    ita_unmix_result_free (result);
    return status;
  }
  result->report.objective = result_residual (x, result);
  if (!isfinite (result->report.objective)) {
    ita_unmix_result_free (result);
    return ITA_NUMERIC;
  }
  result->history = malloc (sizeof (double));
  if (!result->history) {
    ita_unmix_result_free (result);
    return ITA_ALLOC;
  }
  result->history[0] = result->report.objective;
  result->history_length = 1;
  *out = result;
  return status;
}

/* Construct bounded nonnegative MCR options. */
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

/* Alternate contribution and free-signal fits with optional fixed references.
   Fit initial contributions, alternate free signals and contributions, then record complete outer
   RSS. A nested limit restores the saved complete factors; no partial update enters history. */
ita_status
ita_mcr (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *options,
         ita_unmix_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_mcr_options defaults = ita_mcr_options_default ();
  const ita_mcr_options *o = options ? options : &defaults;
  if (!ita_valid (x, n, p) || !k || k > n || k > p || o->fixed_count > k ||
      (o->fixed_count && !ita_valid (o->fixed, o->fixed_count, p)) ||
      (o->initial_s && !ita_valid (o->initial_s, k, p)) || !ita_control_valid (&o->control) ||
      !ita_control_valid (&o->inner) || (o->closure && !o->nonnegative) ||
      o->control.max_iter == SIZE_MAX)
    return ITA_INVALID;
  if (!ita_product (o->control.max_iter + 1, 1, sizeof (double)))
    return ITA_OVERFLOW;
  if (o->nonnegative) {
    for (size_t z = 0; z < n * p; ++z)
      if (x[z] < 0)
        return ITA_INVALID;
    for (size_t z = 0; z < o->fixed_count * p; ++z)
      if (o->fixed[z] < 0)
        return ITA_INVALID;
    if (o->initial_s)
      for (size_t z = 0; z < k * p; ++z)
        if (o->initial_s[z] < 0)
          return ITA_INVALID;
  }
  ita_unmix_result *result = NULL;
  ita_status status = result_new (n, p, k, &result);
  if (status != ITA_OK)
    return status;
  double *design = NULL, *target = NULL, *coef = NULL, *previous_s = NULL, *previous_a = NULL;
  size_t free_count = k - o->fixed_count;
  size_t max_dim = n > p ? n : p;
  if (!ita_product (max_dim, k, sizeof (double))) {
    status = ITA_OVERFLOW;
    goto failed;
  }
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
  if (o->initial_s)
    memcpy (result->s->data, o->initial_s, k * p * sizeof (double));
  else {
    ita_rng rng;
    ita_rng_seed (&rng, o->seed);
    double scale = 0;
    for (size_t z = 0; z < n * p; ++z)
      scale = fmax (scale, fabs (x[z]));
    if (scale == 0)
      scale = 1;
    for (size_t z = 0; z < k * p; ++z)
      result->s->data[z] = scale * (0.1 + ita_rng_uniform (&rng));
  }
  if (o->fixed_count)
    memcpy (result->s->data, o->fixed, o->fixed_count * p * sizeof (double));
  ita_fit_method method = o->closure ? ITA_FCLS : o->nonnegative ? ITA_NNLS : ITA_UCLS;
  ita_report inner;
  status = ita_fit_into (x, n, p, result->s->data, k, method, &o->inner, result->a->data, &inner);
  result->inner_report = inner;
  if (status != ITA_OK) {
    result->report = (ita_report){ITA_STOP_LIMIT, 0, inner.objective};
    if (status == ITA_CONVERGENCE)
      goto retained;
    goto failed;
  }
  double old = result_residual (x, result);
  if (!isfinite (old)) {
    status = ITA_NUMERIC;
    goto failed;
  }
  result->history[0] = old;
  result->history_length = 1;
  result->report = (ita_report){ITA_STOP_NONE, 0, old};
  if (!free_count || (o->control.abs_tol > 0 && old <= o->control.abs_tol)) {
    result->report.reason = !free_count ? ITA_STOP_DIRECT : ITA_STOP_ABSOLUTE;
    status = ITA_OK;
    goto retained;
  }
  status = ITA_CONVERGENCE;
  for (size_t iteration = 0; iteration < o->control.max_iter; ++iteration) {
    memcpy (previous_s, result->s->data, k * p * sizeof (double));
    memcpy (previous_a, result->a->data, n * k * sizeof (double));
    /* Fit free signal ordinates independently with the fixed contribution removed. */
    for (size_t j = 0; j < p; ++j) {
      for (size_t i = 0; i < n; ++i) {
        target[i] = x[i * p + j];
        for (size_t h = 0; h < o->fixed_count; ++h)
          target[i] -= result->a->data[i * k + h] * result->s->data[h * p + j];
        for (size_t h = 0; h < free_count; ++h)
          design[h * n + i] = result->a->data[i * k + o->fixed_count + h];
      }
      ita_fit_method signal_method = o->nonnegative ? ITA_NNLS : ITA_UCLS;
      status = check_design (design, n, free_count);
      if (status == ITA_OK)
        status = solve_row (target, design, n, free_count, signal_method, &o->inner, coef, &inner);
      result->inner_report = inner;
      if (status != ITA_OK) {
        if (status == ITA_CONVERGENCE)
          goto inner_limited;
        goto failed;
      }
      for (size_t h = 0; h < free_count; ++h)
        result->s->data[(o->fixed_count + h) * p + j] = coef[h];
    }
    status = ita_fit_into (x, n, p, result->s->data, k, method, &o->inner, result->a->data, &inner);
    result->inner_report = inner;
    if (status != ITA_OK) {
      if (status == ITA_CONVERGENCE)
        goto inner_limited;
      goto failed;
    }
    double value = result_residual (x, result);
    result->history[result->history_length++] = value;
    result->report = (ita_report){ITA_STOP_NONE, iteration + 1, value};
    if (!isfinite (value)) {
      status = ITA_NUMERIC;
      goto failed;
    }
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
    if (o->control.rel_tol > 0 && improvement >= 0 &&
        improvement <= o->control.rel_tol * fmax (old, DBL_MIN)) {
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
  result->report.objective = result_residual (x, result);
  if (!isfinite (result->report.objective)) {
    status = ITA_NUMERIC;
    goto failed;
  }
  if (!result->history_length) {
    result->history[0] = result->report.objective;
    result->history_length = 1;
  }
  *out = result;
  free (design);
  free (target);
  free (coef);
  free (previous_s);
  free (previous_a);
  return status;
failed:
  free (design);
  free (target);
  free (coef);
  free (previous_s);
  free (previous_a);
  ita_unmix_result_free (result);
  return status;
}
