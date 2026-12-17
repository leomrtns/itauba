/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   State-space filtering, Gaussian smoothing and posterior path sampling. */
/*! \file kalman.c
   \brief Gaussian and Student-t filtering, RTS and FFBS. */
#include "itauba/kalman.h"
#include "internal.h"

/* Check all time/state/measurement allocation products before constructing a state-space result. */
static int
dimensions (size_t n, size_t p, size_t d)
{
  return ita_product (d, d, sizeof (double)) && ita_product (p, p, sizeof (double)) &&
         ita_product (n, d * d, sizeof (double)) && ita_product (n, p * p, sizeof (double)) &&
         ita_product (p, d, sizeof (double));
}

/* Check address arithmetic for constant or strided model-matrix sequences. */
static int
blocks_fit (size_t count, size_t stride, size_t block)
{
  if (!count || !block) return 0;
  if (!stride) return block <= SIZE_MAX / sizeof (double);
  return stride >= block && count - 1 <= (SIZE_MAX / sizeof (double) - block) / stride;
}

/* Locate a borrowed constant or per-step model block; strides are in doubles. */
static const double *
block_at (const double *array, size_t stride, size_t step)
{
  return array + stride * step;
}

/* Check shared input shapes, block strides and observed measurements before allocating. */
static int
model_inputs_valid (const double *y, size_t n, size_t p, const unsigned char *observed, const ita_kalman_model *model)
{
  if (!model || !y || !dimensions (n, p, model->states)) return 0;
  size_t d = model->states, dd = d * d, pp = p * p;
  if (!ita_valid (model->initial_mean, 1, d) || !ita_valid (model->initial_covariance, d, d) || !model->observation ||
      !model->measurement_covariance || !blocks_fit (n, model->observation_stride, p * d) ||
      !blocks_fit (n, model->measurement_stride, pp) ||
      (n > 1 && (!model->transition || !model->process_covariance ||
                 !blocks_fit (n - 1, model->transition_stride, dd) || !blocks_fit (n - 1, model->process_stride, dd))))
    return 0;
  for (size_t h = 0; h < n * p; ++h) {
    if (observed && observed[h] > 1) return 0;
    if ((!observed || observed[h]) && !isfinite (y[h])) return 0;
  }
  return 1;
}

/* Remove antisymmetric round-off from covariance updates without changing their intended model. */
static void
symmetrise (double *a, size_t d)
{
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < i; ++j) {
      double mean = .5 * a[i * d + j] + .5 * a[j * d + i];
      a[i * d + j] = a[j * d + i] = mean;
    }
}

/* Multiply dense row-major matrices using explicit rectangular dimensions and extended accumulation. */
static void
multiply (const double *a, const double *b, size_t m, size_t inner, size_t n, double *out)
{
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      long double value = 0;
      for (size_t h = 0; h < inner; ++h) value += (long double)a[i * inner + h] * b[h * n + j];
      out[i * n + j] = (double)value;
    }
}

/* Form A B' with an optional starting matrix. base may alias out. */
static void
product_transpose (const double *a, const double *b, size_t m, size_t inner, size_t n, const double *base, double *out)
{
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      long double value = base ? base[i * n + j] : 0;
      for (size_t h = 0; h < inner; ++h) value += (long double)a[i * inner + h] * b[j * inner + h];
      out[i * n + j] = (double)value;
    }
}

/* Use the Joseph form for both a measurement update and a backward conditional covariance. */
static void
joseph_covariance (const double *prior, const double *noise, const double *gain, const double *transform,
                   size_t states, size_t measured, double *work, double *temp, double *out)
{
  multiply (gain, transform, states, measured, states, work);
  for (size_t i = 0; i < states; ++i)
    for (size_t j = 0; j < states; ++j)
      work[i * states + j] = (i == j ? 1.0 : 0.0) - work[i * states + j];
  multiply (work, prior, states, states, states, temp);
  product_transpose (temp, work, states, states, states, NULL, out);
  multiply (gain, noise, states, measured, measured, temp);
  product_transpose (temp, gain, states, measured, states, out, out);
  symmetrise (out, states);
}

/* Check finite symmetric covariance input and measure its scale for numerical tests. */
static int
symmetry (const double *a, size_t n, double *scale)
{
  if (!ita_valid (a, n, n)) return 0;
  *scale = 0;
  for (size_t h = 0; h < n * n; ++h) *scale = fmax (*scale, fabs (a[h]));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j) if (fabs (a[i * n + j] - a[j * n + i]) > 128 * DBL_EPSILON * (*scale)) return 0;
  return 1;
}

/* Cyclic Jacobi diagonalisation of a symmetric matrix, scaled before rotations. Negative eigenvalues beyond roundoff reject an invalid
   covariance. Use bounded symmetric Jacobi rotations to validate/factor PSD covariance, including deterministic directions. */
static ita_status
psd_eigen (const double *a, size_t n, double *lambda, double *vectors)
{
  double scale;
  if (!symmetry (a, n, &scale)) return ITA_INVALID;
  double *b = malloc (n * n * sizeof (double));
  if (!b) return ITA_ALLOC;
  memset (vectors, 0, n * n * sizeof (double));
  for (size_t i = 0; i < n; ++i) vectors[i * n + i] = 1;
  if (!scale) { memset (lambda, 0, n * sizeof (double)); free (b); return ITA_OK; }
  for (size_t h = 0; h < n * n; ++h) b[h] = a[h] / scale;
  symmetrise (b, n);
  int converged = n == 1;
  for (size_t sweep = 0; sweep < 100 && !converged; ++sweep) {
    double largest = 0, diagonal = 0;
    for (size_t i = 0; i < n; ++i) {
      diagonal = fmax (diagonal, fabs (b[i * n + i]));
      for (size_t j = 0; j < i; ++j) largest = fmax (largest, fabs (b[i * n + j]));
    }
    if (largest <= 32 * DBL_EPSILON * fmax (DBL_MIN, diagonal)) { converged = 1; break; }
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        double cross = b[i * n + j];
        if (fabs (cross) <= DBL_EPSILON * fmax (DBL_MIN, diagonal)) continue;
        double tau = (b[j * n + j] - b[i * n + i]) / (2 * cross);
        double tangent = copysign (1 / (fabs (tau) + hypot (1, tau)), tau);
        double cosine = 1 / hypot (1, tangent), sine = tangent * cosine;
        b[i * n + i] -= tangent * cross;
        b[j * n + j] += tangent * cross;
        b[i * n + j] = b[j * n + i] = 0;
        for (size_t h = 0; h < n; ++h) {
          if (h != i && h != j) {
            double first = b[h * n + i], second = b[h * n + j];
            b[h * n + i] = b[i * n + h] = cosine * first - sine * second;
            b[h * n + j] = b[j * n + h] = sine * first + cosine * second;
          }
          double first = vectors[h * n + i], second = vectors[h * n + j];
          vectors[h * n + i] = cosine * first - sine * second;
          vectors[h * n + j] = sine * first + cosine * second;
        }
      }
  }
  if (!converged) { free (b); return ITA_CONVERGENCE; }
  double largest = 0;
  for (size_t i = 0; i < n; ++i) largest = fmax (largest, fabs (b[i * n + i]));
  double tolerance = 256 * DBL_EPSILON * (double)n * fmax (DBL_MIN, largest);
  for (size_t i = 0; i < n; ++i) {
    if (b[i * n + i] < -tolerance) { free (b); return ITA_INVALID; }
    lambda[i] = fmax (0, b[i * n + i]) * scale;
    if (!isfinite (lambda[i])) { free (b); return ITA_NUMERIC; }
  }
  free (b);
  return ITA_OK;
}

/* Cholesky-factor a strictly positive covariance and accumulate its log determinant. */
static ita_status
spd_factor (const double *a, size_t n, double *lower, double *logdet)
{
  double scale;
  if (!symmetry (a, n, &scale) || !(scale > 0)) return ITA_INVALID;
  memset (lower, 0, n * n * sizeof (double));
  *logdet = (double)n * log (scale);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      long double value = a[i * n + j] / scale;
      for (size_t h = 0; h < j; ++h) value -= (long double)lower[i * n + h] * lower[j * n + h];
      if (i == j) {
        if (!(value > 0) || !isfinite ((double)value)) return ITA_INVALID;
        lower[i * n + j] = sqrt ((double)value);
        *logdet += 2 * log (lower[i * n + j]);
      } else lower[i * n + j] = (double)(value / lower[j * n + j]);
    }
  double root = sqrt (scale);
  for (size_t i = 0; i < n * n; ++i) lower[i] *= root;
  return ITA_OK;
}

/* Solve two triangular systems instead of explicitly inverting the innovation covariance. */
static ita_status
spd_solve (const double *lower, size_t n, const double *b, double *out)
{
  for (size_t i = 0; i < n; ++i) {
    long double value = b[i];
    for (size_t j = 0; j < i; ++j) value -= (long double)lower[i * n + j] * out[j];
    out[i] = (double)(value / lower[i * n + i]);
  }
  for (size_t ii = n; ii > 0; --ii) {
    size_t i = ii - 1;
    long double value = out[i];
    for (size_t j = i + 1; j < n; ++j) value -= (long double)lower[j * n + i] * out[j];
    out[i] = (double)(value / lower[i * n + i]);
    if (!isfinite (out[i])) return ITA_NUMERIC;
  }
  return ITA_OK;
}

void
ita_kalman_result_free (ita_kalman_result *r)
{
  if (!r) return;
  free (r->predicted_mean);
  free (r->predicted_covariance);
  free (r->filtered_mean);
  free (r->filtered_covariance);
  free (r->innovation);
  free (r->innovation_covariance);
  free (r->observed_count);
  free (r->transition);
  free (r->process_covariance);
  free (r);
}

/* Allocate retained prediction/filter/innovation arrays atomically for later smoothing or sampling. */
static ita_status
filter_new (size_t n, size_t p, size_t d, ita_kalman_result **out)
{
  ita_kalman_result *r = calloc (1, sizeof (*r));
  if (!r) return ITA_ALLOC;
  r->steps = n;
  r->variables = p;
  r->states = d;
  r->predicted_mean = malloc (n * d * sizeof (double));
  r->filtered_mean = malloc (n * d * sizeof (double));
  r->predicted_covariance = malloc (n * d * d * sizeof (double));
  r->filtered_covariance = malloc (n * d * d * sizeof (double));
  r->innovation = malloc (n * p * sizeof (double));
  r->innovation_covariance = malloc (n * p * p * sizeof (double));
  r->observed_count = calloc (n, sizeof (size_t));
  if (n > 1) {
    r->transition = malloc ((n - 1) * d * d * sizeof (double));
    r->process_covariance = malloc ((n - 1) * d * d * sizeof (double));
  }
  if (!r->predicted_mean || !r->filtered_mean || !r->predicted_covariance || !r->filtered_covariance ||
      !r->innovation || !r->innovation_covariance || !r->observed_count ||
      (n > 1 && (!r->transition || !r->process_covariance))) {
    ita_kalman_result_free (r);
    return ITA_ALLOC;
  }
  for (size_t h = 0; h < n * p; ++h) r->innovation[h] = NAN;
  for (size_t h = 0; h < n * p * p; ++h) r->innovation_covariance[h] = NAN;
  *out = r;
  return ITA_OK;
}

/* Filter ordered multivariate observations with a supplied Gaussian state model. At each time step predict moments, select observed
   coordinates and apply a Joseph-form update. Retain copied transition/covariance information so backward passes do not borrow the model. */
ita_status
ita_kalman_filter (const double *y, size_t n, size_t p, const unsigned char *observed, const ita_kalman_model *model,
                   ita_kalman_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!model_inputs_valid (y, n, p, observed, model)) return ITA_INVALID;
  size_t d = model->states, dd = d * d, pp = p * p;
  ita_status status = ITA_ALLOC;
  ita_kalman_result *r = NULL;
  double *work = NULL, *temp = NULL, *gain = NULL, *innovation = NULL, *cov = NULL, *noise = NULL, *lower = NULL,
         *rhs = NULL;
  double *eigenvalues = NULL, *vectors = NULL, *active_h = NULL;
  size_t *ids = NULL;
  size_t m = d > p ? d : p;
  if (!ita_product (m, m, sizeof (double))) return ITA_OVERFLOW;
  work = malloc (m * m * sizeof (double));
  temp = malloc (m * m * sizeof (double));
  gain = malloc (d * p * sizeof (double));
  innovation = malloc (p * sizeof (double));
  cov = malloc (pp * sizeof (double));
  noise = malloc (pp * sizeof (double));
  lower = malloc (pp * sizeof (double));
  rhs = malloc (m * sizeof (double));
  eigenvalues = malloc (d * sizeof (double));
  vectors = malloc (dd * sizeof (double));
  active_h = malloc (p * d * sizeof (double));
  ids = malloc (p * sizeof (size_t));
  if (!work || !temp || !gain || !innovation || !cov || !noise || !lower || !rhs || !eigenvalues || !vectors ||
      !active_h || !ids)
    goto done;
  status = psd_eigen (model->initial_covariance, d, eigenvalues, vectors);
  if (status != ITA_OK) goto done;
  status = filter_new (n, p, d, &r);
  if (status != ITA_OK) goto done;
  for (size_t t = 0; t < n; ++t) {
    double *mp = r->predicted_mean + t * d, *cp = r->predicted_covariance + t * dd;
    double *mf = r->filtered_mean + t * d, *cf = r->filtered_covariance + t * dd;
    const double *h = block_at (model->observation, model->observation_stride, t);
    const double *measurement = block_at (model->measurement_covariance, model->measurement_stride, t);
    if (!ita_valid (h, p, d)) { status = ITA_INVALID; goto done; }
    double logdet;
    status = spd_factor (measurement, p, lower, &logdet);
    if (status != ITA_OK) goto done;
    if (!t) {
      memcpy (mp, model->initial_mean, d * sizeof (double));
      memcpy (cp, model->initial_covariance, dd * sizeof (double));
    } else {
      const double *f = block_at (model->transition, model->transition_stride, t - 1);
      const double *q = block_at (model->process_covariance, model->process_stride, t - 1);
      if (!ita_valid (f, d, d)) { status = ITA_INVALID; goto done; }
      status = psd_eigen (q, d, eigenvalues, vectors);
      if (status != ITA_OK) goto done;
      memcpy (r->transition + (t - 1) * dd, f, dd * sizeof (double));
      memcpy (r->process_covariance + (t - 1) * dd, q, dd * sizeof (double));
      multiply (f, r->filtered_mean + (t - 1) * d, d, d, 1, mp);
      multiply (f, r->filtered_covariance + (t - 1) * dd, d, d, d, temp);
      product_transpose (temp, f, d, d, d, q, cp);
    }
    symmetrise (cp, d);
    if (!ita_valid (mp, 1, d) || !ita_valid (cp, d, d)) { status = ITA_NUMERIC; goto done; }
    size_t count = 0;
    for (size_t j = 0; j < p; ++j) if (!observed || observed[t * p + j]) ids[count++] = j;
    r->observed_count[t] = count;
    memcpy (mf, mp, d * sizeof (double));
    memcpy (cf, cp, dd * sizeof (double));
    if (!count) continue;
    for (size_t i = 0; i < count; ++i) {
      memcpy (active_h + i * d, h + ids[i] * d, d * sizeof (double));
      long double value = y[t * p + ids[i]];
      for (size_t b = 0; b < d; ++b) value -= (long double)h[ids[i] * d + b] * mp[b];
      innovation[i] = r->innovation[t * p + ids[i]] = (double)value;
      for (size_t j = 0; j < count; ++j) noise[i * count + j] = measurement[ids[i] * p + ids[j]];
    }
    /* work=P H' (d*count), innovation covariance=H P H'+R. */
    product_transpose (cp, active_h, d, d, count, NULL, work);
    multiply (active_h, work, count, d, count, cov);
    for (size_t i = 0; i < count; ++i)
      for (size_t j = 0; j < count; ++j) {
        cov[i * count + j] += noise[i * count + j];
        r->innovation_covariance[(t * p + ids[i]) * p + ids[j]] = cov[i * count + j];
      }
    symmetrise (cov, count);
    status = spd_factor (cov, count, lower, &logdet);
    if (status != ITA_OK) {
      if (status == ITA_INVALID) status = ITA_NUMERIC;
      goto done;
    }
    status = spd_solve (lower, count, innovation, rhs);
    if (status != ITA_OK) goto done;
    double quadratic = ita_dot (innovation, rhs, count);
    r->log_likelihood -= .5 * ((double)count * log (2 * acos (-1.0)) + logdet + quadratic);
    for (size_t i = 0; i < d; ++i) {
      status = spd_solve (lower, count, work + i * count, gain + i * count);
      if (status != ITA_OK) goto done;
      mf[i] += ita_dot (gain + i * count, innovation, count);
    }
    joseph_covariance (cp, noise, gain, active_h, d, count, work, temp, cf);
    if (!ita_valid (mf, 1, d) || !ita_valid (cf, d, d) || !isfinite (r->log_likelihood)) {
      status = ITA_NUMERIC;
      goto done;
    }
  }
  *out = r;
  r = NULL;
  status = ITA_OK;
done:
  ita_kalman_result_free (r);
  free (work);
  free (temp);
  free (gain);
  free (innovation);
  free (cov);
  free (noise);
  free (lower);
  free (rhs);
  free (eigenvalues);
  free (vectors);
  free (active_h);
  free (ids);
  return status;
}

/* Validate result dimensions and required pointers before a backward state pass. */
static int
filter_valid (const ita_kalman_result *f)
{
  return f && dimensions (f->steps, f->variables, f->states) && ita_valid (f->predicted_mean, f->steps, f->states) &&
         ita_valid (f->filtered_mean, f->steps, f->states) &&
         ita_valid (f->predicted_covariance, f->steps, f->states * f->states) &&
         ita_valid (f->filtered_covariance, f->steps, f->states * f->states) &&
         (f->steps == 1 || (ita_valid (f->transition, f->steps - 1, f->states * f->states) &&
                            ita_valid (f->process_covariance, f->steps - 1, f->states * f->states)));
}

/* Form the backward gain J by solving predicted covariance times J'=F Pf in eigen coordinates. Skip numerical null modes. */
static ita_status
backward_gain (const ita_kalman_result *f, size_t t, double *gain, double *work, double *lambda, double *vectors)
{
  size_t d = f->states, dd = d * d;
  const double *pf = f->filtered_covariance + t * dd, *transition = f->transition + t * dd;
  const double *predicted = f->predicted_covariance + (t + 1) * dd;
  ita_status status = psd_eigen (predicted, d, lambda, vectors);
  if (status != ITA_OK) return status;
  double largest = 0;
  for (size_t i = 0; i < d; ++i) largest = fmax (largest, lambda[i]);
  double threshold = 256 * DBL_EPSILON * (double)d * largest;
  product_transpose (pf, transition, d, d, d, NULL, work);
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j < d; ++j) gain[i * d + j] = 0;
    for (size_t b = 0; b < d; ++b) if (lambda[b] > threshold) {
      long double projection = 0;
      for (size_t j = 0; j < d; ++j) projection += (long double)work[i * d + j] * vectors[j * d + b];
      double value = (double)(projection / lambda[b]);
      for (size_t j = 0; j < d; ++j) gain[i * d + j] += value * vectors[j * d + b];
    }
  }
  return ita_valid (gain, d, d) ? ITA_OK : ITA_NUMERIC;
}

void
ita_kalman_smooth_result_free (ita_kalman_smooth_result *result)
{
  if (result) { free (result->mean); free (result->covariance); free (result); }
}

ita_status
ita_kalman_smooth (const ita_kalman_result *f, ita_kalman_smooth_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!filter_valid (f)) return ITA_INVALID;
  size_t d = f->states, n = f->steps, dd = d * d;
  ita_kalman_smooth_result *r = calloc (1, sizeof (*r));
  double *gain = malloc (dd * sizeof (double)), *work = malloc (dd * sizeof (double));
  double *temp = malloc (dd * sizeof (double)), *difference = malloc (dd * sizeof (double));
  double *lambda = malloc (d * sizeof (double)), *vectors = malloc (dd * sizeof (double));
  ita_status status = ITA_ALLOC;
  if (!r || !gain || !work || !temp || !difference || !lambda || !vectors) goto done;
  r->steps = n;
  r->states = d;
  r->mean = malloc (n * d * sizeof (double));
  r->covariance = malloc (n * dd * sizeof (double));
  if (!r->mean || !r->covariance) goto done;
  memcpy (r->mean, f->filtered_mean, n * d * sizeof (double));
  memcpy (r->covariance, f->filtered_covariance, n * dd * sizeof (double));
  for (size_t tt = n - 1; tt > 0; --tt) {
    size_t t = tt - 1;
    status = backward_gain (f, t, gain, work, lambda, vectors);
    if (status != ITA_OK) goto done;
    for (size_t i = 0; i < d; ++i) {
      long double value = f->filtered_mean[t * d + i];
      for (size_t j = 0; j < d; ++j)
        value += (long double)gain[i * d + j] * (r->mean[(t + 1) * d + j] - f->predicted_mean[(t + 1) * d + j]);
      r->mean[t * d + i] = (double)value;
    }
    for (size_t h = 0; h < dd; ++h)
      difference[h] = r->covariance[(t + 1) * dd + h] - f->predicted_covariance[(t + 1) * dd + h];
    multiply (gain, difference, d, d, d, temp);
    product_transpose (temp, gain, d, d, d, f->filtered_covariance + t * dd, r->covariance + t * dd);
    symmetrise (r->covariance + t * dd, d);
  }
  if (!ita_valid (r->mean, n, d) || !ita_valid (r->covariance, n, dd)) { status = ITA_NUMERIC; goto done; }
  *out = r;
  r = NULL;
  status = ITA_OK;
done:
  ita_kalman_smooth_result_free (r);
  free (gain);
  free (work);
  free (temp);
  free (difference);
  free (lambda);
  free (vectors);
  return status;
}

/* Construct a covariance square root for Gaussian draws, retaining legitimate zero-variance directions. */
static ita_status
covariance_root (const double *covariance, size_t d, double *root, double *lambda, double *vectors)
{
  ita_status status = psd_eigen (covariance, d, lambda, vectors);
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j) root[i * d + j] = vectors[i * d + j] * sqrt (lambda[j]);
  return ITA_OK;
}

ita_student_t_filter_options
ita_student_t_filter_default (void)
{
  return (ita_student_t_filter_options){2048, 4, .5, 1};
}

void
ita_student_t_filter_result_free (ita_student_t_filter_result *r)
{
  if (!r) return;
  free (r->predicted_mean);
  free (r->predicted_covariance);
  free (r->filtered_mean);
  free (r->filtered_covariance);
  free (r->effective_sample_size);
  free (r->log_likelihood_increment);
  free (r->observed_count);
  free (r->resampled);
  free (r);
}

/* Allocate all returned moments and per-step diagnostics. */
static ita_status
student_result_new (size_t n, size_t p, size_t d, size_t particles, ita_student_t_filter_result **out)
{
  ita_student_t_filter_result *r = calloc (1, sizeof (*r));
  if (!r) return ITA_ALLOC;
  r->steps = n;
  r->variables = p;
  r->states = d;
  r->particles = particles;
  r->predicted_mean = malloc (n * d * sizeof (double));
  r->predicted_covariance = malloc (n * d * d * sizeof (double));
  r->filtered_mean = malloc (n * d * sizeof (double));
  r->filtered_covariance = malloc (n * d * d * sizeof (double));
  r->effective_sample_size = malloc (n * sizeof (double));
  r->log_likelihood_increment = calloc (n, sizeof (double));
  r->observed_count = malloc (n * sizeof (size_t));
  r->resampled = calloc (n, sizeof (unsigned char));
  if (!r->predicted_mean || !r->predicted_covariance || !r->filtered_mean || !r->filtered_covariance ||
      !r->effective_sample_size || !r->log_likelihood_increment || !r->observed_count || !r->resampled) {
    ita_student_t_filter_result_free (r);
    return ITA_ALLOC;
  }
  *out = r;
  return ITA_OK;
}

/* Stable log(1 + exp(x)) for a large or small positive ratio represented by its logarithm. */
static long double
log_one_plus_exp (long double x)
{
  return x > 0 ? x + log1pl (expl (-x)) : log1pl (expl (x));
}

/* The Student-t normaliser uses Gamma(x+k/2)/(Gamma(x)*x^(k/2)), x=nu/2.
   Reduce the integer part by recurrence. At large x the half-step Stirling
   expansion avoids subtracting two nearly equal log-gamma values. */
static long double
student_log_constant (double nu, size_t k, double logdet)
{
  long double x = .5L * nu, log_x = logl (nu) - logl (2.L);
  long double value = -.5L * (logdet + k * logl (2 * acosl (-1.L)));
  long double step = k % 2 ? .5L : 0;
  if (step) {
    if (x < 32) {
      value += logl (tgammal (x + .5L) / tgammal (x + 1)) + .5L * log_x;
    } else {
      long double inverse = 1 / x, square = inverse * inverse;
      value += inverse * (-.125L + square * (1 / 192.L - square / 640.L));
    }
  }
  for (size_t j = 0; j < k / 2; ++j)
    if (j + step > 0) value += log_one_plus_exp (logl (j + step) - log_x);
  return value;
}

/* Whiten y and H once. Each particle then needs only a matrix-vector residual. */
static ita_status
whiten_observations (const double *y, const double *h, size_t d, const size_t *ids, size_t k, const double *lower,
                     long double *whitened)
{
  size_t width = d + 1;
  for (size_t i = 0; i < k; ++i) {
    for (size_t j = 0; j < width; ++j) {
      long double value = j == d ? y[ids[i]] : h[ids[i] * d + j];
      for (size_t b = 0; b < i; ++b) value -= (long double)lower[i * k + b] * whitened[b * width + j];
      whitened[i * width + j] = value / lower[i * k + i];
      if (!isfinite (whitened[i * width + j])) return ITA_NUMERIC;
    }
  }
  return ITA_OK;
}

/* Accumulate a scaled sum of squared whitened residuals to evaluate the Student-t tail on a log scale. */
static long double
student_log_kernel (const double *state, size_t d, const long double *whitened, size_t k, double nu,
                    long double log_nu)
{
  long double scale = 0, square_sum = 0;
  for (size_t i = 0; i < k; ++i) {
    const long double *row = whitened + i * (d + 1);
    long double residual = row[d];
    for (size_t j = 0; j < d; ++j) residual -= row[j] * state[j];
    if (!isfinite (residual)) return NAN;
    long double magnitude = fabsl (residual);
    if (magnitude > scale) {
      long double ratio = scale / magnitude;
      square_sum = 1 + square_sum * ratio * ratio;
      scale = magnitude;
    } else if (scale) {
      long double ratio = magnitude / scale;
      square_sum += ratio * ratio;
    }
  }
  if (!scale) return 0;
  long double log_ratio = 2 * logl (scale) + logl (square_sum) - log_nu;
  return -(.5L * nu + .5L * k) * log_one_plus_exp (log_ratio);
}

/* Population moments of the weighted empirical state distribution. Centring at a particle
   preserves exactly constant coordinates even if summation rounds the total weight. */
static ita_status
particle_moments (const double *x, const long double *weights, size_t n, size_t d, double *mean, double *cov)
{
  long double mass = 0;
  for (size_t i = 0; i < n; ++i) mass += weights[i];
  for (size_t j = 0; j < d; ++j) {
    long double shift = 0;
    for (size_t i = 0; i < n; ++i)
      if (weights[i] > 0) shift += weights[i] * ((long double)x[i * d + j] - x[j]);
    mean[j] = (double)(x[j] + shift / mass);
    if (!isfinite (mean[j])) return ITA_NUMERIC;
  }
  for (size_t j = 0; j < d; ++j)
    for (size_t k = 0; k <= j; ++k) {
      long double value = 0;
      for (size_t i = 0; i < n; ++i)
        if (weights[i] > 0) {
          long double a = (long double)x[i * d + j] - mean[j], b = (long double)x[i * d + k] - mean[k];
          value += weights[i] * a * b;
        }
      cov[k * d + j] = cov[j * d + k] = (double)(value / mass);
      if (!isfinite (cov[j * d + k])) return ITA_NUMERIC;
    }
  return ITA_OK;
}

/* Normalise likelihood-weighted particles with log-sum-exp, retaining their previous weights
   in the likelihood estimator until resampling resets them. */
static ita_status
student_weight (const double *x, size_t particles, size_t d, const long double *whitened, size_t count, double nu,
                double logdet, long double *weights, long double *kernels, double *increment)
{
  const long double log_nu = logl (nu);
  long double maximum = -INFINITY;
  for (size_t i = 0; i < particles; ++i) {
    if (weights[i] > 0) {
      kernels[i] = student_log_kernel (x + i * d, d, whitened, count, nu, log_nu);
      if (isnan (kernels[i])) return ITA_NUMERIC;
      maximum = fmaxl (maximum, kernels[i]);
    } else kernels[i] = -INFINITY;
  }
  if (!isfinite (maximum)) return ITA_NUMERIC;
  long double sum = 0;
  for (size_t i = 0; i < particles; ++i) {
    weights[i] *= expl (kernels[i] - maximum);
    sum += weights[i];
  }
  for (size_t i = 0; i < particles; ++i) weights[i] /= sum;
  *increment = (double)(student_log_constant (nu, count, logdet) + maximum + logl (sum));
  return isfinite (*increment) ? ITA_OK : ITA_NUMERIC;
}

/* Select the next set of parents on one equally spaced grid through the weight CDF. */
static void
systematic_parents (const long double *weights, size_t n, ita_rng *rng, size_t *parents)
{
  long double mass = 0;
  for (size_t i = 0; i < n; ++i) mass += weights[i];
  const long double offset = ita_rng_uniform (rng);
  size_t parent = 0;
  long double cumulative = weights[0];
  for (size_t i = 0; i < n; ++i) {
    long double point = ((offset + i) / n) * mass;
    if (point >= mass) point = nextafterl (mass, 0);
    while (parent + 1 < n && cumulative <= point) cumulative += weights[++parent];
    parents[i] = parent;
  }
}

/* Bootstrap propagation with PSD Gaussian noise and Student-t observation weighting. */
ita_status
ita_student_t_filter (const double *y, size_t n, size_t p, const unsigned char *observed,
                      const ita_kalman_model *model, const ita_student_t_filter_options *options,
                      ita_student_t_filter_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_student_t_filter_options defaults = ita_student_t_filter_default ();
  const ita_student_t_filter_options *o = options ? options : &defaults;
  size_t particles = o->particles;
  double nu = o->degrees_of_freedom;
  if (!particles || !isfinite (nu) || !(nu > 0) ||
      !(o->resample_fraction >= 0 && o->resample_fraction <= 1) ||
      !model_inputs_valid (y, n, p, observed, model))
    return ITA_INVALID;
  size_t d = model->states, dd = d * d, pp = p * p;
  if (!ita_product (particles, d, sizeof (double)) || !ita_product (p, d + 1, sizeof (long double)) ||
      !ita_product (particles, 2, sizeof (long double)) || !ita_product (particles, 1, sizeof (size_t)))
    return ITA_OVERFLOW;

  double *cloud = malloc (particles * d * sizeof (double)), *next = malloc (particles * d * sizeof (double));
  double *root = malloc (dd * sizeof (double)), *vectors = malloc (dd * sizeof (double));
  double *lambda = malloc (d * sizeof (double)), *normal = malloc (d * sizeof (double));
  double *lower = malloc (pp * sizeof (double)), *subscale = malloc (pp * sizeof (double));
  size_t *ids = malloc (p * sizeof (size_t)), *parents = malloc (particles * sizeof (size_t));
  long double *weights = malloc (particles * 2 * sizeof (long double));
  long double *whitened = malloc (p * (d + 1) * sizeof (long double));
  ita_student_t_filter_result *r = NULL;
  ita_status status = ITA_ALLOC;
  if (!cloud || !next || !root || !vectors || !lambda || !normal || !lower || !subscale || !ids || !parents ||
      !weights || !whitened)
    goto done;
  status = student_result_new (n, p, d, particles, &r);
  if (status != ITA_OK) goto done;

  ita_rng rng;
  ita_rng_seed (&rng, o->seed);
  for (size_t i = 0; i < particles; ++i) weights[i] = 1.L / particles;
  double logdet = 0;
  int full_factor = 0;
  long double log_likelihood = 0;
  for (size_t t = 0; t < n; ++t) {
    const double *f = t ? block_at (model->transition, model->transition_stride, t - 1) : NULL;
    const double *h = block_at (model->observation, model->observation_stride, t);
    const double *scale = block_at (model->measurement_covariance, model->measurement_stride, t);
    if ((!t || model->observation_stride) && !ita_valid (h, p, d)) { status = ITA_INVALID; goto done; }
    if (t && (t == 1 || model->transition_stride) && !ita_valid (f, d, d)) { status = ITA_INVALID; goto done; }
    if (t <= 1 || model->process_stride) {
      const double *q = t ? block_at (model->process_covariance, model->process_stride, t - 1)
                          : model->initial_covariance;
      status = covariance_root (q, d, root, lambda, vectors);
      if (status != ITA_OK) goto done;
    }
    size_t count = 0;
    for (size_t j = 0; j < p; ++j) if (!observed || observed[t * p + j]) ids[count++] = j;
    r->observed_count[t] = count;
    if (!t || model->measurement_stride || (count == p && !full_factor)) {
      status = spd_factor (scale, p, lower, &logdet);
      if (status != ITA_OK) goto done;
      full_factor = 1;
    }
    if (count && count < p) {
      for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < count; ++j) subscale[i * count + j] = scale[ids[i] * p + ids[j]];
      status = spd_factor (subscale, count, lower, &logdet);
      if (status != ITA_OK) goto done;
      full_factor = 0;
    }

    int resample = t && r->resampled[t - 1];
    if (resample) systematic_parents (weights, particles, &rng, parents);
    for (size_t i = 0; i < particles; ++i) {
      const double *parent = cloud + (resample ? parents[i] : i) * d;
      for (size_t j = 0; j < d; ++j) normal[j] = lambda[j] > 0 ? ita_rng_normal (&rng) : 0;
      for (size_t j = 0; j < d; ++j) {
        long double value = t ? 0 : model->initial_mean[j];
        for (size_t k = 0; k < d; ++k) {
          if (t) value += (long double)f[j * d + k] * parent[k];
          value += (long double)root[j * d + k] * normal[k];
        }
        next[i * d + j] = (double)value;
      }
      if (resample) weights[i] = 1.L / particles;
    }
    double *swap = cloud;
    cloud = next;
    next = swap;
    if (!ita_valid (cloud, particles, d)) { status = ITA_NUMERIC; goto done; }

    double *mp = r->predicted_mean + t * d, *cp = r->predicted_covariance + t * dd;
    double *mf = r->filtered_mean + t * d, *cf = r->filtered_covariance + t * dd;
    status = particle_moments (cloud, weights, particles, d, mp, cp);
    if (status != ITA_OK) goto done;
    if (count) {
      status = whiten_observations (y + t * p, h, d, ids, count, lower, whitened);
      if (status != ITA_OK) goto done;
      status = student_weight (cloud, particles, d, whitened, count, nu, logdet, weights,
                               weights + particles, r->log_likelihood_increment + t);
      if (status != ITA_OK) goto done;
      log_likelihood += r->log_likelihood_increment[t];
      status = particle_moments (cloud, weights, particles, d, mf, cf);
      if (status != ITA_OK) goto done;
    } else {
      memcpy (mf, mp, d * sizeof (double));
      memcpy (cf, cp, dd * sizeof (double));
    }

    long double mass = 0, square_sum = 0;
    int equal = 1;
    for (size_t i = 0; i < particles; ++i) {
      mass += weights[i];
      square_sum += weights[i] * weights[i];
      equal &= weights[i] == weights[0];
    }
    double ess = equal ? (double)particles : (double)fminl (particles, fmaxl (1, mass * mass / square_sum));
    r->effective_sample_size[t] = ess;
    r->resampled[t] = t + 1 < n && ess < o->resample_fraction * (double)particles;
  }
  r->log_likelihood = (double)log_likelihood;
  if (!isfinite (r->log_likelihood)) { status = ITA_NUMERIC; goto done; }
  *out = r;
  r = NULL;
  status = ITA_OK;
done:
  ita_student_t_filter_result_free (r);
  free (cloud);
  free (next);
  free (root);
  free (vectors);
  free (lambda);
  free (normal);
  free (lower);
  free (subscale);
  free (ids);
  free (parents);
  free (weights);
  free (whitened);
  return status;
}

ita_status
ita_kalman_sample (const ita_kalman_result *f, size_t draws, ita_rng *rng, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!rng || !draws || !filter_valid (f)) return ITA_INVALID;
  size_t n = f->steps, d = f->states, dd = d * d;
  if (!ita_product (draws, n * d, sizeof (double))) return ITA_OVERFLOW;
  ita_matrix *result = NULL;
  double *gains = malloc (n * dd * sizeof (double)), *roots = malloc (n * dd * sizeof (double));
  double *work = malloc (dd * sizeof (double)), *conditional = malloc (dd * sizeof (double));
  double *lambda = malloc (d * sizeof (double)), *vectors = malloc (dd * sizeof (double));
  double *normal = malloc (d * sizeof (double));
  ita_status status = ITA_ALLOC;
  if (!gains || !roots || !work || !conditional || !lambda || !vectors || !normal) goto done;
  status = covariance_root (f->filtered_covariance + (n - 1) * dd, d, roots + (n - 1) * dd, lambda, vectors);
  if (status != ITA_OK) goto done;
  for (size_t t = 0; t + 1 < n; ++t) {
    double *gain = gains + t * dd;
    status = backward_gain (f, t, gain, work, lambda, vectors);
    if (status != ITA_OK) goto done;
    joseph_covariance (f->filtered_covariance + t * dd, f->process_covariance + t * dd, gain, f->transition + t * dd,
                       d, d, work, vectors, conditional);
    status = covariance_root (conditional, d, roots + t * dd, lambda, vectors);
    if (status != ITA_OK) goto done;
  }
  status = ita_matrix_new (draws, n * d, &result);
  if (status != ITA_OK) goto done;
  for (size_t draw = 0; draw < draws; ++draw) {
    double *path = result->data + draw * n * d;
    for (size_t tt = n; tt > 0; --tt) {
      size_t t = tt - 1;
      for (size_t j = 0; j < d; ++j) normal[j] = ita_rng_normal (rng);
      for (size_t i = 0; i < d; ++i) {
        long double value = f->filtered_mean[t * d + i];
        for (size_t j = 0; j < d; ++j) {
          value += (long double)roots[t * dd + i * d + j] * normal[j];
          if (t + 1 < n)
            value +=
                (long double)gains[t * dd + i * d + j] * (path[(t + 1) * d + j] - f->predicted_mean[(t + 1) * d + j]);
        }
        path[t * d + i] = (double)value;
      }
    }
  }
  if (!ita_valid (result->data, draws, n * d)) { status = ITA_NUMERIC; goto done; }
  *out = result;
  result = NULL;
  status = ITA_OK;
done:
  ita_matrix_free (result);
  free (gains);
  free (roots);
  free (work);
  free (conditional);
  free (lambda);
  free (vectors);
  free (normal);
  return status;
}
