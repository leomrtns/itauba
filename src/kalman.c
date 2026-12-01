/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT
   Linear Gaussian filtering, smoothing and posterior path sampling. */
/*! \file kalman.c
    \brief Linear Gaussian filtering, RTS and FFBS, including singular deterministic state
   directions.
 */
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
  if (!count || !block)
    return 0;
  if (!stride)
    return block <= SIZE_MAX / sizeof (double);
  return stride >= block && count - 1 <= (SIZE_MAX / sizeof (double) - block) / stride;
}

/* Locate a borrowed constant or per-step model block; strides are in doubles. */
static const double *
block_at (const double *array, size_t stride, size_t step)
{
  return array + stride * step;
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

/* Multiply dense row-major matrices using explicit rectangular dimensions and extended
 * accumulation. */
static void
multiply (const double *a, const double *b, size_t m, size_t inner, size_t n, double *out)
{
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      long double value = 0;
      for (size_t h = 0; h < inner; ++h)
        value += (long double)a[i * inner + h] * b[h * n + j];
      out[i * n + j] = (double)value;
    }
}

/* Check finite symmetric covariance input and measure its scale for numerical tests. */
static int
symmetry (const double *a, size_t n, double *scale)
{
  if (!ita_valid (a, n, n))
    return 0;
  *scale = 0;
  for (size_t h = 0; h < n * n; ++h)
    *scale = fmax (*scale, fabs (a[h]));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j)
      if (fabs (a[i * n + j] - a[j * n + i]) > 128 * DBL_EPSILON * (*scale))
        return 0;
  return 1;
}

/* Cyclic Jacobi diagonalisation of a symmetric matrix, scaled before rotations.
   Negative eigenvalues beyond roundoff reject an invalid covariance.
   Use bounded symmetric Jacobi rotations to validate/factor PSD covariance, including deterministic
   directions. */
static ita_status
psd_eigen (const double *a, size_t n, double *lambda, double *vectors)
{
  double scale;
  if (!symmetry (a, n, &scale))
    return ITA_INVALID;
  double *b = malloc (n * n * sizeof (double));
  if (!b)
    return ITA_ALLOC;
  memset (vectors, 0, n * n * sizeof (double));
  for (size_t i = 0; i < n; ++i)
    vectors[i * n + i] = 1;
  if (!scale) {
    memset (lambda, 0, n * sizeof (double));
    free (b);
    return ITA_OK;
  }
  for (size_t h = 0; h < n * n; ++h)
    b[h] = a[h] / scale;
  symmetrise (b, n);
  int converged = n == 1;
  for (size_t sweep = 0; sweep < 100 && !converged; ++sweep) {
    double largest = 0, diagonal = 0;
    for (size_t i = 0; i < n; ++i) {
      diagonal = fmax (diagonal, fabs (b[i * n + i]));
      for (size_t j = 0; j < i; ++j)
        largest = fmax (largest, fabs (b[i * n + j]));
    }
    if (largest <= 32 * DBL_EPSILON * fmax (DBL_MIN, diagonal)) {
      converged = 1;
      break;
    }
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        double cross = b[i * n + j];
        if (fabs (cross) <= DBL_EPSILON * fmax (DBL_MIN, diagonal))
          continue;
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
  if (!converged) {
    free (b);
    return ITA_CONVERGENCE;
  }
  double largest = 0;
  for (size_t i = 0; i < n; ++i)
    largest = fmax (largest, fabs (b[i * n + i]));
  double tolerance = 256 * DBL_EPSILON * (double)n * fmax (DBL_MIN, largest);
  for (size_t i = 0; i < n; ++i) {
    if (b[i * n + i] < -tolerance) {
      free (b);
      return ITA_INVALID;
    }
    lambda[i] = fmax (0, b[i * n + i]) * scale;
    if (!isfinite (lambda[i])) {
      free (b);
      return ITA_NUMERIC;
    }
  }
  free (b);
  return ITA_OK;
}

/* Cholesky-factor a strictly positive covariance and accumulate its log determinant. */
static ita_status
spd_factor (const double *a, size_t n, double *lower, double *logdet)
{
  double scale;
  if (!symmetry (a, n, &scale) || !(scale > 0))
    return ITA_INVALID;
  memset (lower, 0, n * n * sizeof (double));
  *logdet = (double)n * log (scale);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      long double value = a[i * n + j] / scale;
      for (size_t h = 0; h < j; ++h)
        value -= (long double)lower[i * n + h] * lower[j * n + h];
      if (i == j) {
        if (!(value > 0) || !isfinite ((double)value))
          return ITA_INVALID;
        lower[i * n + j] = sqrt ((double)value);
        *logdet += 2 * log (lower[i * n + j]);
      } else
        lower[i * n + j] = (double)(value / lower[j * n + j]);
    }
  double root = sqrt (scale);
  for (size_t i = 0; i < n * n; ++i)
    lower[i] *= root;
  return ITA_OK;
}

/* Solve two triangular systems instead of explicitly inverting the innovation covariance. */
static ita_status
spd_solve (const double *lower, size_t n, const double *b, double *out)
{
  for (size_t i = 0; i < n; ++i) {
    long double value = b[i];
    for (size_t j = 0; j < i; ++j)
      value -= (long double)lower[i * n + j] * out[j];
    out[i] = (double)(value / lower[i * n + i]);
  }
  for (size_t ii = n; ii > 0; --ii) {
    size_t i = ii - 1;
    long double value = out[i];
    for (size_t j = i + 1; j < n; ++j)
      value -= (long double)lower[j * n + i] * out[j];
    out[i] = (double)(value / lower[i * n + i]);
    if (!isfinite (out[i]))
      return ITA_NUMERIC;
  }
  return ITA_OK;
}

/* Destroy a retained Kalman filter result. */
void
ita_kalman_result_free (ita_kalman_result *r)
{
  if (!r)
    return;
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

/* Allocate retained prediction/filter/innovation arrays atomically for later smoothing or sampling.
 */
static ita_status
filter_new (size_t n, size_t p, size_t d, ita_kalman_result **out)
{
  ita_kalman_result *r = calloc (1, sizeof (*r));
  if (!r)
    return ITA_ALLOC;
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
  if (!r->predicted_mean || !r->filtered_mean || !r->predicted_covariance ||
      !r->filtered_covariance || !r->innovation || !r->innovation_covariance ||
      !r->observed_count || (n > 1 && (!r->transition || !r->process_covariance))) {
    ita_kalman_result_free (r);
    return ITA_ALLOC;
  }
  for (size_t h = 0; h < n * p; ++h)
    r->innovation[h] = NAN;
  for (size_t h = 0; h < n * p * p; ++h)
    r->innovation_covariance[h] = NAN;
  *out = r;
  return ITA_OK;
}

/* Filter ordered multivariate observations with a supplied Gaussian state model.
   At each time step predict moments, select observed coordinates and apply a Joseph-form update.
   Retain copied transition/covariance information so backward passes do not borrow the model. */
ita_status
ita_kalman_filter (const double *y, size_t n, size_t p, const unsigned char *observed,
                   const ita_kalman_model *model, ita_kalman_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!model || !y || !dimensions (n, p, model->states))
    return ITA_INVALID;
  size_t d = model->states, dd = d * d, pp = p * p;
  if (!ita_valid (model->initial_mean, 1, d) || !ita_valid (model->initial_covariance, d, d) ||
      !model->observation || !model->measurement_covariance ||
      !blocks_fit (n, model->observation_stride, p * d) ||
      !blocks_fit (n, model->measurement_stride, pp) ||
      (n > 1 && (!model->transition || !model->process_covariance ||
                 !blocks_fit (n - 1, model->transition_stride, dd) ||
                 !blocks_fit (n - 1, model->process_stride, dd))))
    return ITA_INVALID;
  for (size_t h = 0; h < n * p; ++h) {
    if (observed && observed[h] > 1)
      return ITA_INVALID;
    if ((!observed || observed[h]) && !isfinite (y[h]))
      return ITA_INVALID;
  }
  ita_status status = ITA_ALLOC;
  ita_kalman_result *r = NULL;
  double *work = NULL, *temp = NULL, *gain = NULL, *innovation = NULL, *cov = NULL, *noise = NULL,
         *lower = NULL, *rhs = NULL;
  double *eigenvalues = NULL, *vectors = NULL, *active_h = NULL;
  size_t *ids = NULL;
  size_t m = d > p ? d : p;
  if (!ita_product (m, m, sizeof (double)))
    return ITA_OVERFLOW;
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
  if (!work || !temp || !gain || !innovation || !cov || !noise || !lower || !rhs || !eigenvalues ||
      !vectors || !active_h || !ids)
    goto done;
  status = psd_eigen (model->initial_covariance, d, eigenvalues, vectors);
  if (status != ITA_OK)
    goto done;
  status = filter_new (n, p, d, &r);
  if (status != ITA_OK)
    goto done;
  for (size_t t = 0; t < n; ++t) {
    double *mp = r->predicted_mean + t * d, *cp = r->predicted_covariance + t * dd;
    double *mf = r->filtered_mean + t * d, *cf = r->filtered_covariance + t * dd;
    const double *h = block_at (model->observation, model->observation_stride, t);
    const double *measurement =
        block_at (model->measurement_covariance, model->measurement_stride, t);
    if (!ita_valid (h, p, d)) {
      status = ITA_INVALID;
      goto done;
    }
    double logdet;
    status = spd_factor (measurement, p, lower, &logdet);
    if (status != ITA_OK)
      goto done;
    if (!t) {
      memcpy (mp, model->initial_mean, d * sizeof (double));
      memcpy (cp, model->initial_covariance, dd * sizeof (double));
    } else {
      const double *f = block_at (model->transition, model->transition_stride, t - 1);
      const double *q = block_at (model->process_covariance, model->process_stride, t - 1);
      if (!ita_valid (f, d, d)) {
        status = ITA_INVALID;
        goto done;
      }
      status = psd_eigen (q, d, eigenvalues, vectors);
      if (status != ITA_OK)
        goto done;
      memcpy (r->transition + (t - 1) * dd, f, dd * sizeof (double));
      memcpy (r->process_covariance + (t - 1) * dd, q, dd * sizeof (double));
      multiply (f, r->filtered_mean + (t - 1) * d, d, d, 1, mp);
      multiply (f, r->filtered_covariance + (t - 1) * dd, d, d, d, temp);
      for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) {
          long double value = q[i * d + j];
          for (size_t b = 0; b < d; ++b)
            value += (long double)temp[i * d + b] * f[j * d + b];
          cp[i * d + j] = (double)value;
        }
    }
    symmetrise (cp, d);
    if (!ita_valid (mp, 1, d) || !ita_valid (cp, d, d)) {
      status = ITA_NUMERIC;
      goto done;
    }
    size_t count = 0;
    for (size_t j = 0; j < p; ++j)
      if (!observed || observed[t * p + j])
        ids[count++] = j;
    r->observed_count[t] = count;
    memcpy (mf, mp, d * sizeof (double));
    memcpy (cf, cp, dd * sizeof (double));
    if (!count)
      continue;
    for (size_t i = 0; i < count; ++i) {
      memcpy (active_h + i * d, h + ids[i] * d, d * sizeof (double));
      long double value = y[t * p + ids[i]];
      for (size_t b = 0; b < d; ++b)
        value -= (long double)h[ids[i] * d + b] * mp[b];
      innovation[i] = r->innovation[t * p + ids[i]] = (double)value;
      for (size_t j = 0; j < count; ++j)
        noise[i * count + j] = measurement[ids[i] * p + ids[j]];
    }
    /* work=P H' (d*count), innovation covariance=H P H'+R. */
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < count; ++j) {
        long double value = 0;
        for (size_t b = 0; b < d; ++b)
          value += (long double)cp[i * d + b] * active_h[j * d + b];
        work[i * count + j] = (double)value;
      }
    multiply (active_h, work, count, d, count, cov);
    for (size_t i = 0; i < count; ++i)
      for (size_t j = 0; j < count; ++j) {
        cov[i * count + j] += noise[i * count + j];
        r->innovation_covariance[(t * p + ids[i]) * p + ids[j]] = cov[i * count + j];
      }
    symmetrise (cov, count);
    status = spd_factor (cov, count, lower, &logdet);
    if (status != ITA_OK) {
      if (status == ITA_INVALID)
        status = ITA_NUMERIC;
      goto done;
    }
    status = spd_solve (lower, count, innovation, rhs);
    if (status != ITA_OK)
      goto done;
    double quadratic = ita_dot (innovation, rhs, count);
    r->log_likelihood -= .5 * ((double)count * log (2 * acos (-1.0)) + logdet + quadratic);
    for (size_t i = 0; i < d; ++i) {
      status = spd_solve (lower, count, work + i * count, gain + i * count);
      if (status != ITA_OK)
        goto done;
      mf[i] += ita_dot (gain + i * count, innovation, count);
    }
    /* Joseph update avoids subtracting two nearly equal covariance matrices. */
    multiply (gain, active_h, d, count, d, work);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j)
        work[i * d + j] = (i == j ? 1.0 : 0.0) - work[i * d + j];
    multiply (work, cp, d, d, d, temp);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) {
        long double value = 0;
        for (size_t b = 0; b < d; ++b)
          value += (long double)temp[i * d + b] * work[j * d + b];
        cf[i * d + j] = (double)value;
      }
    multiply (gain, noise, d, count, count, temp);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) {
        long double value = cf[i * d + j];
        for (size_t b = 0; b < count; ++b)
          value += (long double)temp[i * count + b] * gain[j * count + b];
        cf[i * d + j] = (double)value;
      }
    symmetrise (cf, d);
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
  return f && dimensions (f->steps, f->variables, f->states) &&
         ita_valid (f->predicted_mean, f->steps, f->states) &&
         ita_valid (f->filtered_mean, f->steps, f->states) &&
         ita_valid (f->predicted_covariance, f->steps, f->states * f->states) &&
         ita_valid (f->filtered_covariance, f->steps, f->states * f->states) &&
         (f->steps == 1 ||
          (ita_valid (f->transition, f->steps - 1, f->states * f->states) &&
           ita_valid (f->process_covariance, f->steps - 1, f->states * f->states)));
}

/* Solve predicted covariance times J'=F Pf, using eigen coordinates when the
   predicted distribution is degenerate. No explicit inverse is constructed.
   Form the RTS/FFBS conditional gain with a PSD pseudoinverse when predictions are singular. */
static ita_status
backward_gain (const ita_kalman_result *f, size_t t, double *gain, double *conditional,
               double *work, double *lambda, double *vectors)
{
  size_t d = f->states, dd = d * d;
  const double *pf = f->filtered_covariance + t * dd, *transition = f->transition + t * dd;
  const double *predicted = f->predicted_covariance + (t + 1) * dd;
  ita_status status = psd_eigen (predicted, d, lambda, vectors);
  if (status != ITA_OK)
    return status;
  double largest = 0;
  for (size_t i = 0; i < d; ++i)
    largest = fmax (largest, lambda[i]);
  double threshold = 256 * DBL_EPSILON * (double)d * largest;
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j) {
      long double value = 0;
      for (size_t b = 0; b < d; ++b)
        value += (long double)pf[i * d + b] * transition[j * d + b];
      work[i * d + j] = (double)value;
    }
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j < d; ++j)
      gain[i * d + j] = 0;
    for (size_t b = 0; b < d; ++b)
      if (lambda[b] > threshold) {
        long double projection = 0;
        for (size_t j = 0; j < d; ++j)
          projection += (long double)work[i * d + j] * vectors[j * d + b];
        double value = (double)(projection / lambda[b]);
        for (size_t j = 0; j < d; ++j)
          gain[i * d + j] += value * vectors[j * d + b];
      }
  }
  if (!ita_valid (gain, d, d))
    return ITA_NUMERIC;
  if (conditional) {
    /* Conditional covariance in Joseph form, including singular Q. This avoids
       subtractive cancellation when a transition is nearly deterministic. */
    multiply (gain, transition, d, d, d, work);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j)
        work[i * d + j] = (i == j ? 1.0 : 0.0) - work[i * d + j];
    multiply (work, pf, d, d, d, vectors);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) {
        long double value = 0;
        for (size_t b = 0; b < d; ++b)
          value += (long double)vectors[i * d + b] * work[j * d + b];
        conditional[i * d + j] = (double)value;
      }
    multiply (gain, f->process_covariance + t * dd, d, d, d, vectors);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) {
        long double value = conditional[i * d + j];
        for (size_t b = 0; b < d; ++b)
          value += (long double)vectors[i * d + b] * gain[j * d + b];
        conditional[i * d + j] = (double)value;
      }
    symmetrise (conditional, d);
  }
  return ITA_OK;
}

/* Destroy all RTS posterior marginal arrays. */
void
ita_kalman_smooth_result_free (ita_kalman_smooth_result *result)
{
  if (result) {
    free (result->mean);
    free (result->covariance);
    free (result);
  }
}

/* Calculate RTS posterior marginal moments given all observations. */
ita_status
ita_kalman_smooth (const ita_kalman_result *f, ita_kalman_smooth_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!filter_valid (f))
    return ITA_INVALID;
  size_t d = f->states, n = f->steps, dd = d * d;
  ita_kalman_smooth_result *r = calloc (1, sizeof (*r));
  double *gain = malloc (dd * sizeof (double)), *work = malloc (dd * sizeof (double));
  double *temp = malloc (dd * sizeof (double)), *difference = malloc (dd * sizeof (double));
  double *lambda = malloc (d * sizeof (double)), *vectors = malloc (dd * sizeof (double));
  ita_status status = ITA_ALLOC;
  if (!r || !gain || !work || !temp || !difference || !lambda || !vectors)
    goto done;
  r->steps = n;
  r->states = d;
  r->mean = malloc (n * d * sizeof (double));
  r->covariance = malloc (n * dd * sizeof (double));
  if (!r->mean || !r->covariance)
    goto done;
  memcpy (r->mean, f->filtered_mean, n * d * sizeof (double));
  memcpy (r->covariance, f->filtered_covariance, n * dd * sizeof (double));
  for (size_t tt = n - 1; tt > 0; --tt) {
    size_t t = tt - 1;
    status = backward_gain (f, t, gain, NULL, work, lambda, vectors);
    if (status != ITA_OK)
      goto done;
    for (size_t i = 0; i < d; ++i) {
      long double value = f->filtered_mean[t * d + i];
      for (size_t j = 0; j < d; ++j)
        value += (long double)gain[i * d + j] *
                 (r->mean[(t + 1) * d + j] - f->predicted_mean[(t + 1) * d + j]);
      r->mean[t * d + i] = (double)value;
    }
    for (size_t h = 0; h < dd; ++h)
      difference[h] = r->covariance[(t + 1) * dd + h] - f->predicted_covariance[(t + 1) * dd + h];
    multiply (gain, difference, d, d, d, temp);
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) {
        long double value = f->filtered_covariance[t * dd + i * d + j];
        for (size_t b = 0; b < d; ++b)
          value += (long double)temp[i * d + b] * gain[j * d + b];
        r->covariance[t * dd + i * d + j] = (double)value;
      }
    symmetrise (r->covariance + t * dd, d);
  }
  if (!ita_valid (r->mean, n, d) || !ita_valid (r->covariance, n, dd)) {
    status = ITA_NUMERIC;
    goto done;
  }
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

/* Construct a covariance square root for Gaussian draws, retaining legitimate zero-variance
 * directions. */
static ita_status
covariance_root (const double *covariance, size_t d, double *root, double *lambda, double *vectors)
{
  ita_status status = psd_eigen (covariance, d, lambda, vectors);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j)
      root[i * d + j] = vectors[i * d + j] * sqrt (lambda[j]);
  return ITA_OK;
}

/* Sample complete correlated state trajectories by FFBS. */
ita_status
ita_kalman_sample (const ita_kalman_result *f, size_t draws, ita_rng *rng, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!rng || !draws || !filter_valid (f))
    return ITA_INVALID;
  size_t n = f->steps, d = f->states, dd = d * d;
  if (!ita_product (draws, n * d, sizeof (double)))
    return ITA_OVERFLOW;
  ita_matrix *result = NULL;
  double *gains = malloc (n * dd * sizeof (double)), *roots = malloc (n * dd * sizeof (double));
  double *work = malloc (dd * sizeof (double)), *conditional = malloc (dd * sizeof (double));
  double *lambda = malloc (d * sizeof (double)), *vectors = malloc (dd * sizeof (double));
  double *normal = malloc (d * sizeof (double));
  ita_status status = ITA_ALLOC;
  if (!gains || !roots || !work || !conditional || !lambda || !vectors || !normal)
    goto done;
  status = covariance_root (f->filtered_covariance + (n - 1) * dd, d, roots + (n - 1) * dd, lambda,
                            vectors);
  if (status != ITA_OK)
    goto done;
  for (size_t t = 0; t + 1 < n; ++t) {
    status = backward_gain (f, t, gains + t * dd, conditional, work, lambda, vectors);
    if (status != ITA_OK)
      goto done;
    status = covariance_root (conditional, d, roots + t * dd, lambda, vectors);
    if (status != ITA_OK)
      goto done;
  }
  status = ita_matrix_new (draws, n * d, &result);
  if (status != ITA_OK)
    goto done;
  for (size_t draw = 0; draw < draws; ++draw) {
    double *path = result->data + draw * n * d;
    for (size_t tt = n; tt > 0; --tt) {
      size_t t = tt - 1;
      for (size_t j = 0; j < d; ++j)
        normal[j] = ita_rng_normal (rng);
      for (size_t i = 0; i < d; ++i) {
        long double value = f->filtered_mean[t * d + i];
        for (size_t j = 0; j < d; ++j) {
          value += (long double)roots[t * dd + i * d + j] * normal[j];
          if (t + 1 < n)
            value += (long double)gains[t * dd + i * d + j] *
                     (path[(t + 1) * d + j] - f->predicted_mean[(t + 1) * d + j]);
        }
        path[t * d + i] = (double)value;
      }
    }
  }
  if (!ita_valid (result->data, draws, n * d)) {
    status = ITA_NUMERIC;
    goto done;
  }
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
