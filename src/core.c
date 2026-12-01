/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#include "internal.h"

int ita_product(size_t a, size_t b, size_t bytes)
{ return bytes && a && b && a <= SIZE_MAX / bytes && b <= SIZE_MAX / bytes / a; }

int ita_valid(const double *x, size_t rows, size_t cols)
{
  if (!x || !ita_product(rows, cols, sizeof(double))) return 0;
  for (size_t i = 0; i < rows * cols; ++i) if (!isfinite(x[i])) return 0;
  return 1;
}

int ita_axis(const double *t, size_t n)
{
  if (!ita_valid(t, 1, n)) return 0;
  for (size_t j = 1; j < n; ++j) if (!(t[j] > t[j - 1])) return 0;
  return 1;
}

int ita_control_valid(const ita_control *c)
{
  return c && c->max_iter && isfinite(c->abs_tol) && c->abs_tol >= 0 &&
         isfinite(c->rel_tol) && c->rel_tol >= 0;
}

double ita_dot(const double *x, const double *y, size_t n)
{
  long double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += (long double)x[i] * y[i];
  return (double)sum;
}

const char *ita_status_string(ita_status status)
{
  switch (status) {
    case ITA_OK: return "success";
    case ITA_INVALID: return "invalid argument";
    case ITA_ALLOC: return "allocation failed";
    case ITA_OVERFLOW: return "dimension overflow";
    case ITA_RANK: return "rank deficient design";
    case ITA_NUMERIC: return "numerical failure";
    case ITA_CONVERGENCE: return "iteration limit";
    case ITA_INCREASE: return "unacceptable objective increase";
    default: return "unknown status";
  }
}

ita_control ita_control_default(void)
{ ita_control c = {1000, 0, 1e-8}; return c; }

ita_status ita_matrix_new(size_t rows, size_t cols, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!rows || !cols) return ITA_INVALID;
  if (!ita_product(rows, cols, sizeof(double))) return ITA_OVERFLOW;
  ita_matrix *m = calloc(1, sizeof(*m));
  if (!m) return ITA_ALLOC;
  m->data = calloc(rows * cols, sizeof(double));
  if (!m->data) { free(m); return ITA_ALLOC; }
  m->rows = rows; m->cols = cols; *out = m;
  return ITA_OK;
}

ita_status ita_matrix_copy(const double *x, size_t rows, size_t cols, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x, rows, cols)) return ITA_INVALID;
  ita_status status = ita_matrix_new(rows, cols, out);
  if (status == ITA_OK) memcpy((*out)->data, x, rows * cols * sizeof(double));
  return status;
}

void ita_matrix_free(ita_matrix *matrix)
{ if (matrix) { free(matrix->data); free(matrix); } }
void ita_free(void *pointer) { free(pointer); }

ita_status ita_lstsq(const double *a, size_t m, size_t n, const double *y, double *x)
{
  if (!x || m < n || !ita_valid(a, m, n) || !ita_valid(y, m, 1)) return ITA_INVALID;
  double scale = 0;
  for (size_t j = 0; j < m * n; ++j) scale = fmax(scale, fabs(a[j]));
  if (!scale) return ITA_RANK;
  double *q = malloc(m * n * sizeof(double)), *b = malloc(m * sizeof(double));
  double *z = calloc(n, sizeof(double));
  size_t *permutation = malloc(n * sizeof(size_t));
  ita_status status = ITA_OK;
  if (!q || !b || !z || !permutation) { status = ITA_ALLOC; goto done; }
  for (size_t j = 0; j < m * n; ++j) q[j] = a[j] / scale;
  for (size_t j = 0; j < m; ++j) {
    b[j] = y[j] / scale;
    if (!isfinite(b[j])) { status = ITA_NUMERIC; goto done; }
  }
  for (size_t j = 0; j < n; ++j) permutation[j] = j;
  double leading = 0;
  for (size_t j = 0; j < n; ++j) {
    size_t pivot = j;
    double norm = 0;
    for (size_t col = j; col < n; ++col) {
      double candidate = 0;
      for (size_t row = j; row < m; ++row) candidate = hypot(candidate, q[row * n + col]);
      if (candidate > norm) { norm = candidate; pivot = col; }
    }
    if (!j) leading = norm;
    if (norm <= leading * 16 * DBL_EPSILON * fmax((double)m, (double)n)) {
      status = ITA_RANK; goto done;
    }
    if (pivot != j) {
      size_t index = permutation[j]; permutation[j] = permutation[pivot]; permutation[pivot] = index;
      for (size_t row = 0; row < m; ++row) {
        double value = q[row * n + j]; q[row * n + j] = q[row * n + pivot]; q[row * n + pivot] = value;
      }
    }
    double alpha = q[j * n + j], beta = -copysign(norm, alpha);
    double tau = (beta - alpha) / beta, divisor = alpha - beta;
    q[j * n + j] = beta;
    for (size_t row = j + 1; row < m; ++row) q[row * n + j] /= divisor;
    for (size_t col = j + 1; col < n; ++col) {
      long double dot = q[j * n + col];
      for (size_t row = j + 1; row < m; ++row) dot += (long double)q[row * n + j] * q[row * n + col];
      double value = tau * (double)dot;
      q[j * n + col] -= value;
      for (size_t row = j + 1; row < m; ++row) q[row * n + col] -= q[row * n + j] * value;
    }
    long double dot = b[j];
    for (size_t row = j + 1; row < m; ++row) dot += (long double)q[row * n + j] * b[row];
    double value = tau * (double)dot;
    b[j] -= value;
    for (size_t row = j + 1; row < m; ++row) b[row] -= q[row * n + j] * value;
  }
  for (size_t jj = n; jj > 0; --jj) {
    size_t j = jj - 1;
    long double value = b[j];
    for (size_t col = j + 1; col < n; ++col) value -= (long double)q[j * n + col] * z[col];
    z[j] = (double)(value / q[j * n + j]);
    if (!isfinite(z[j])) { status = ITA_NUMERIC; goto done; }
  }
  for (size_t j = 0; j < n; ++j) x[permutation[j]] = z[j];
done:
  free(q); free(b); free(z); free(permutation);
  return status;
}

ita_status ita_svd(const double *a, size_t m, size_t n, double *u, double *s,
                   double *vt, const ita_control *control, ita_report *report)
{
  ita_control defaults = {100, 0, 8 * DBL_EPSILON};
  const ita_control *c = control ? control : &defaults;
  if (report) *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  if (!u || !s || !vt || !ita_valid(a, m, n) || !ita_control_valid(c)) return ITA_INVALID;
  if (m < n) {
    double *transposed = calloc(m * n, sizeof(double));
    double *left = malloc(m * n * sizeof(double)), *right = malloc(m * m * sizeof(double));
    if (!transposed || !left || !right) { free(transposed); free(left); free(right); return ITA_ALLOC; }
    for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j) transposed[j * m + i] = a[i * n + j];
    ita_status status = ita_svd(transposed, n, m, left, s, right, c, report);
    if (status == ITA_OK) {
      for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < m; ++j) u[i * m + j] = right[j * m + i];
      for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j) vt[i * n + j] = left[j * m + i];
    }
    free(transposed); free(left); free(right); return status;
  }
  double *b = malloc(m * n * sizeof(double)), *v = calloc(n * n, sizeof(double));
  if (!b || !v) { free(b); free(v); return ITA_ALLOC; }
  double scale = 0;
  for (size_t i = 0; i < m * n; ++i) scale = fmax(scale, fabs(a[i]));
  for (size_t i = 0; i < m * n; ++i) b[i] = scale ? a[i] / scale : 0;
  for (size_t i = 0; i < n; ++i) v[i * n + i] = 1;
  ita_status status = ITA_CONVERGENCE;
  double error = 0;
  size_t iteration = 0;
  for (; iteration < c->max_iter; ++iteration) {
    error = 0;
    for (size_t p = 0; p < n; ++p) for (size_t q = p + 1; q < n; ++q) {
      long double alpha = 0, beta = 0, gamma = 0;
      for (size_t i = 0; i < m; ++i) {
        alpha += (long double)b[i * n + p] * b[i * n + p];
        beta += (long double)b[i * n + q] * b[i * n + q];
        gamma += (long double)b[i * n + p] * b[i * n + q];
      }
      if (!alpha || !beta) continue;
      double correlation = (double)(fabsl(gamma) / sqrtl(alpha * beta));
      error = fmax(error, correlation);
      if (correlation <= fmax(4 * DBL_EPSILON, c->rel_tol)) continue;
      long double zeta = (beta - alpha) / (2 * gamma);
      double tangent = (double)(copysignl(1, zeta) / (fabsl(zeta) + hypotl(1, zeta)));
      double cosine = 1 / hypot(1, tangent), sine = cosine * tangent;
      for (size_t i = 0; i < m; ++i) {
        double x = b[i * n + p], y = b[i * n + q];
        b[i * n + p] = cosine * x - sine * y; b[i * n + q] = sine * x + cosine * y;
      }
      for (size_t i = 0; i < n; ++i) {
        double x = v[i * n + p], y = v[i * n + q];
        v[i * n + p] = cosine * x - sine * y; v[i * n + q] = sine * x + cosine * y;
      }
    }
    if (error <= fmax(4 * DBL_EPSILON, c->rel_tol) || (c->abs_tol > 0 && error <= c->abs_tol)) {
      status = ITA_OK; ++iteration; break;
    }
  }
  if (status == ITA_OK) {
    for (size_t j = 0; j < n; ++j) {
      double norm = 0;
      for (size_t i = 0; i < m; ++i) norm = hypot(norm, b[i * n + j]);
      s[j] = norm * scale;
      if (!isfinite(s[j])) { status = ITA_NUMERIC; break; }
      for (size_t i = 0; i < m; ++i) u[i * n + j] = norm ? b[i * n + j] / norm : 0;
      for (size_t i = 0; i < n; ++i) vt[j * n + i] = v[i * n + j];
    }
    for (size_t j = 0; j < n; ++j) {
      size_t best = j;
      for (size_t k = j + 1; k < n; ++k) if (s[k] > s[best]) best = k;
      if (best == j) continue;
      double value = s[j]; s[j] = s[best]; s[best] = value;
      for (size_t i = 0; i < m; ++i) { value = u[i * n + j]; u[i * n + j] = u[i * n + best]; u[i * n + best] = value; }
      for (size_t i = 0; i < n; ++i) { value = vt[j * n + i]; vt[j * n + i] = vt[best * n + i]; vt[best * n + i] = value; }
    }
  }
  if (report) *report = (ita_report){status == ITA_OK ? ITA_STOP_RELATIVE : status == ITA_NUMERIC ? ITA_STOP_NUMERIC : ITA_STOP_LIMIT, iteration, error};
  free(b); free(v); return status;
}

static int compare_double(const void *a, const void *b)
{ double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
double ita_quantile(double *scratch, size_t n, double q)
{
  if (!scratch || !n || !isfinite(q) || q < 0 || q > 1) return NAN;
  qsort(scratch, n, sizeof(double), compare_double);
  double position = q * (n - 1);
  size_t i = (size_t)position;
  long double fraction = position - i;
  return i + 1 == n ? scratch[i] :
         (double)((1 - fraction) * scratch[i] + fraction * scratch[i + 1]);
}

void ita_rng_seed(ita_rng *rng, uint64_t seed) { if (rng) rng->state = seed; }
double ita_rng_uniform(ita_rng *rng)
{
  if (!rng) return NAN;
  /* SplitMix64 state transition; algorithm of Steele, Lea and Flood (2014).
     Constants specify the mathematical generator, no external source copied. */
  uint64_t value = (rng->state += UINT64_C(0x9e3779b97f4a7c15));
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  value ^= value >> 31;
  return ((double)(value >> 12) + 0.5) * 0x1p-52;
}
double ita_rng_normal(ita_rng *rng)
{ return sqrt(-2 * log(ita_rng_uniform(rng))) * cos(6.2831853071795864769 * ita_rng_uniform(rng)); }

double ita_rng_gamma(ita_rng *rng, double shape)
{
  if (!rng || !isfinite(shape) || shape <= 0) return NAN;
  if (shape < 1) return ita_rng_gamma(rng, shape + 1) * pow(ita_rng_uniform(rng), 1 / shape);
  double d = shape - 1.0 / 3, c = 1 / sqrt(9 * d);
  for (size_t i = 0; i < 1000000; ++i) {
    double z = ita_rng_normal(rng), v = 1 + c * z;
    if (v <= 0) continue;
    v = v * v * v;
    double u = ita_rng_uniform(rng);
    if (u < 1 - 0.0331 * z * z * z * z || log(u) < 0.5 * z * z + d * (1 - v + log(v))) return d * v;
  }
  return NAN;
}

double ita_rng_trunc_normal(ita_rng *rng, double mean, double sd)
{
  if (!rng || !isfinite(mean) || !isfinite(sd) || sd <= 0) return NAN;
  double a = -mean / sd;
  if (!isfinite(a)) return NAN;
  if (a <= 0) {
    for (size_t i = 0; i < 1000000; ++i) {
      double z = ita_rng_normal(rng);
      if (z >= a) return mean + sd * z;
    }
  } else {
    double alpha = a / 2 + hypot(a, 2) / 2;
    for (size_t i = 0; i < 1000000; ++i) {
      double excess = -log(ita_rng_uniform(rng)) / alpha, delta = excess + a - alpha;
      if (-log(ita_rng_uniform(rng)) >= delta * delta / 2) return sd * excess;
    }
  }
  return NAN;
}
