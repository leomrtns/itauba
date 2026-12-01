/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file extraction.c
    \brief VCA projection branches and the documented deterministic FIPPI variant; see analysis.h.
 */
#include "itauba/analysis.h"
#include "internal.h"

/* Construct reproducible vertex-component-analysis options. */
ita_vca_options
ita_vca_options_default (void)
{
  ita_vca_options options = {0, ITA_VCA_AUTO, {100, 0, 8 * DBL_EPSILON}};
  return options;
}

/* Construct deterministic iterative-purity options. */
ita_fippi_options
ita_fippi_options_default (void)
{
  ita_fippi_options options = {{1000, 0, 0}};
  return options;
}

/* Check selected original-row identities before adding another VCA vertex. */
static int
has_index (const size_t *ids, size_t count, size_t row)
{
  for (size_t i = 0; i < count; i++)
    if (ids[i] == row)
      return 1;
  return 0;
}

/* Copy selected observations into independently owned result storage. */
static ita_status
copy_selected (const double *x, size_t p, size_t count, ita_extract_result *result)
{
  ita_status status = ita_matrix_new (count, p, &result->signals);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < count; i++)
    memcpy (result->signals->data + i * p, x + result->indices[i] * p, p * sizeof (double));
  return ITA_OK;
}

/* Orthogonalise twice against q's orthonormal rows. The first VCA selection
   uses an auxiliary e_k direction; subsequent selections use selected vertices.
   Remove the selected span twice before normalising a candidate VCA search direction. */
static double
orthogonalise (double *v, size_t k, const double *q, size_t count)
{
  for (size_t pass = 0; pass < 2; pass++)
    for (size_t i = 0; i < count; i++) {
      double dot = ita_dot (v, q + i * k, k);
      for (size_t j = 0; j < k; j++)
        v[j] -= dot * q[i * k + j];
    }
  double norm = 0;
  for (size_t j = 0; j < k; j++)
    norm = hypot (norm, v[j]);
  return norm;
}

/* Project onto random directions outside the current span, then add a distinct extreme row. */
static ita_status
vca_vertices (const double *y, size_t n, size_t k, ita_rng *rng, size_t *ids, ita_report *report)
{
  if (!ita_product (k, k, sizeof (double)))
    return ITA_OVERFLOW;
  double *q = calloc (k * k, sizeof (double)), *direction = malloc (k * sizeof (double));
  if (!q || !direction) {
    free (q);
    free (direction);
    return ITA_ALLOC;
  }
  q[k - 1] = 1;
  double objective = 0;
  ita_status status = ITA_OK;
  for (size_t c = 0; c < k; c++) {
    double norm = 0;
    for (size_t attempt = 0; attempt < 64; attempt++) {
      for (size_t j = 0; j < k; j++)
        direction[j] = ita_rng_normal (rng);
      norm = orthogonalise (direction, k, q, c ? c : 1);
      if (norm > 128 * DBL_EPSILON)
        break;
    }
    if (!(norm > 128 * DBL_EPSILON) || !isfinite (norm)) {
      status = ITA_NUMERIC;
      break;
    }
    for (size_t j = 0; j < k; j++)
      direction[j] /= norm;
    size_t chosen = SIZE_MAX;
    double maximum = -1;
    for (size_t i = 0; i < n; i++)
      if (!has_index (ids, c, i)) {
        double projection = fabs (ita_dot (y + i * k, direction, k));
        if (projection > maximum) {
          maximum = projection;
          chosen = i;
        }
      }
    if (chosen == SIZE_MAX || !(maximum > 128 * DBL_EPSILON)) {
      status = ITA_RANK;
      break;
    }
    ids[c] = chosen;
    objective = maximum;
    /* The artificial initial e_k constraint is replaced by the first vertex. */
    memcpy (direction, y + chosen * k, k * sizeof (double));
    norm = orthogonalise (direction, k, q, c);
    if (!(norm > 128 * DBL_EPSILON) || !isfinite (norm)) {
      status = ITA_RANK;
      break;
    }
    for (size_t j = 0; j < k; j++)
      q[c * k + j] = direction[j] / norm;
    *report = (ita_report){ITA_STOP_DIRECT, c + 1, objective};
  }
  if (status != ITA_OK)
    report->reason = status == ITA_NUMERIC ? ITA_STOP_NUMERIC : ITA_STOP_NONE;
  free (q);
  free (direction);
  return status;
}

/* Select observed vertices with the documented VCA projection branches. */
ita_status
ita_vca (const double *x, size_t n, size_t p, size_t k, const ita_vca_options *supplied,
         ita_extract_result **out, ita_vca_diagnostics *diagnostics)
{
  if (diagnostics)
    *diagnostics = (ita_vca_diagnostics){NAN, NAN, ITA_VCA_AUTO, {ITA_STOP_NONE, 0, INFINITY}};
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_vca_options defaults = ita_vca_options_default ();
  const ita_vca_options *options = supplied ? supplied : &defaults;
  if (!ita_valid (x, n, p) || !k || k > n || k > p || options->branch < ITA_VCA_AUTO ||
      options->branch > ITA_VCA_HIGH_SNR || !ita_control_valid (&options->svd_control))
    return ITA_INVALID;
  ita_extract_result *result = calloc (1, sizeof (*result));
  if (!result)
    return ITA_ALLOC;
  result->indices = malloc (k * sizeof (size_t));
  if (!result->indices) {
    ita_extract_free (result);
    return ITA_ALLOC;
  }
  double scale = 0;
  for (size_t i = 0; i < n * p; i++)
    scale = fmax (scale, fabs (x[i]));
  ita_status status = ITA_OK;
  if (!(scale > 0)) {
    ita_extract_free (result);
    return ITA_RANK;
  }
  if (k == 1) {
    double maximum = -1;
    size_t chosen = 0;
    for (size_t i = 0; i < n; i++) {
      long double norm = 0;
      for (size_t j = 0; j < p; j++) {
        long double value = x[i * p + j] / scale;
        norm += value * value;
      }
      if (norm > maximum) {
        maximum = (double)norm;
        chosen = i;
      }
    }
    result->indices[0] = chosen;
    result->report = (ita_report){ITA_STOP_DIRECT, 1, maximum};
    if (diagnostics)
      diagnostics->branch = options->branch;
    status = copy_selected (x, p, 1, result);
    if (status == ITA_OK)
      *out = result;
    else
      ita_extract_free (result);
    return status;
  }
  double *scaled = malloc (n * p * sizeof (double)), *y = malloc (n * k * sizeof (double));
  ita_pca_result *centred = NULL;
  ita_report svd_report = {ITA_STOP_NONE, 0, INFINITY};
  if (!scaled || !y) {
    status = ITA_ALLOC;
    goto done;
  }
  for (size_t i = 0; i < n * p; i++)
    scaled[i] = x[i] / scale;
  status = ita_pca (scaled, n, p, k, &options->svd_control, &centred, &svd_report);
  if (diagnostics)
    diagnostics->svd_report = svd_report;
  if (status != ITA_OK)
    goto done;
  long double observed_power = 0, projected_power = 0;
  for (size_t i = 0; i < n * p; i++)
    observed_power += (long double)scaled[i] * scaled[i] / n;
  for (size_t j = 0; j < p; j++)
    projected_power += (long double)centred->mean[j] * centred->mean[j];
  for (size_t j = 0; j < k; j++)
    projected_power += (long double)centred->singular_values[j] * centred->singular_values[j] / n;
  long double noise = observed_power - projected_power;
  long double signal = projected_power - (long double)k / p * observed_power;
  long double roundoff = 128 * DBL_EPSILON * fmaxl (observed_power, projected_power);
  double snr;
  if (noise < -roundoff) {
    status = ITA_NUMERIC;
    goto done;
  }
  if (noise <= roundoff)
    snr = INFINITY;
  else if (signal <= 0)
    snr = -INFINITY;
  else
    snr = (double)(10 * log10l (signal / noise));
  double threshold = 15 + 10 * log10 ((double)k);
  ita_vca_branch branch = options->branch;
  if (branch == ITA_VCA_AUTO)
    branch = snr < threshold ? ITA_VCA_LOW_SNR : ITA_VCA_HIGH_SNR;
  if (diagnostics) {
    diagnostics->snr_db = snr;
    diagnostics->threshold_db = threshold;
    diagnostics->branch = branch;
  }
  if (branch == ITA_VCA_LOW_SNR) {
    if (!(centred->singular_values[k - 2] > centred->singular_values[0] * 1e-12)) {
      status = ITA_RANK;
      goto done;
    }
    double lift = 0;
    for (size_t i = 0; i < n; i++) {
      double norm = 0;
      for (size_t j = 0; j < k - 1; j++)
        norm = hypot (norm, centred->scores[i * k + j]);
      lift = fmax (lift, norm);
    }
    if (!(lift > 0) || !isfinite (lift)) {
      status = ITA_RANK;
      goto done;
    }
    for (size_t i = 0; i < n; i++) {
      for (size_t j = 0; j < k - 1; j++)
        y[i * k + j] = centred->scores[i * k + j] / lift;
      y[i * k + k - 1] = 1;
    }
  } else {
    size_t r = n < p ? n : p;
    double *u = malloc (n * r * sizeof (double)), *singular = malloc (r * sizeof (double));
    double *vt = malloc (r * p * sizeof (double)), *mean = calloc (k, sizeof (double));
    if (!u || !singular || !vt || !mean) {
      free (u);
      free (singular);
      free (vt);
      free (mean);
      status = ITA_ALLOC;
      goto done;
    }
    status = ita_svd (scaled, n, p, u, singular, vt, &options->svd_control, &svd_report);
    if (diagnostics)
      diagnostics->svd_report = svd_report;
    if (status == ITA_OK && !(singular[k - 1] > singular[0] * 1e-12))
      status = ITA_RANK;
    if (status == ITA_OK) {
      for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < k; j++) {
          y[i * k + j] = u[i * r + j] * singular[j];
          mean[j] += y[i * k + j] / n;
        }
      double norm_mean = sqrt (ita_dot (mean, mean, k)), maximum = 0;
      for (size_t i = 0; i < n; i++) {
        long double denominator = 0, norm2 = 0;
        for (size_t j = 0; j < k; j++) {
          denominator += (long double)mean[j] * y[i * k + j];
          norm2 += (long double)y[i * k + j] * y[i * k + j];
        }
        if (!(denominator > 128 * DBL_EPSILON * norm_mean * sqrtl (norm2))) {
          status = ITA_NUMERIC;
          break;
        }
        for (size_t j = 0; j < k; j++) {
          y[i * k + j] = (double)(y[i * k + j] / denominator);
          maximum = fmax (maximum, fabs (y[i * k + j]));
        }
      }
      if (status == ITA_OK) {
        if (!(maximum > 0) || !isfinite (maximum))
          status = ITA_NUMERIC;
        else
          for (size_t i = 0; i < n * k; i++)
            y[i] /= maximum;
      }
    }
    free (u);
    free (singular);
    free (vt);
    free (mean);
    if (status != ITA_OK)
      goto done;
  }
  ita_rng rng;
  ita_rng_seed (&rng, options->seed);
  status = vca_vertices (y, n, k, &rng, result->indices, &result->report);
  if (status == ITA_OK)
    status = copy_selected (x, p, k, result);
done:
  ita_pca_free (centred);
  free (scaled);
  free (y);
  if (status == ITA_OK)
    *out = result;
  else
    ita_extract_free (result);
  return status;
}

/* Grow an observed candidate set with iterative deterministic skewers. */
ita_status
ita_fippi (const double *x, size_t n, size_t p, size_t initial, const ita_fippi_options *supplied,
           ita_extract_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_fippi_options defaults = ita_fippi_options_default ();
  const ita_fippi_options *options = supplied ? supplied : &defaults;
  if (!ita_valid (x, n, p) || !initial || initial > n || initial > p ||
      !ita_control_valid (&options->control))
    return ITA_INVALID;
  ita_extract_result *seed = NULL;
  ita_status status = ita_extract (x, n, p, initial, ITA_ATGP, NULL, &seed);
  if (status != ITA_OK)
    return status;
  ita_extract_result *result = calloc (1, sizeof (*result));
  double *scaled = malloc (n * p * sizeof (double));
  unsigned char *member = calloc (n, sizeof (unsigned char));
  if (!result || !scaled || !member) {
    free (result);
    free (scaled);
    free (member);
    ita_extract_free (seed);
    return ITA_ALLOC;
  }
  result->indices = malloc (n * sizeof (size_t));
  result->counts = calloc (n, sizeof (size_t));
  if (!result->indices || !result->counts) {
    ita_extract_free (result);
    free (scaled);
    free (member);
    ita_extract_free (seed);
    return ITA_ALLOC;
  }
  double scale = 0;
  for (size_t i = 0; i < n * p; i++)
    scale = fmax (scale, fabs (x[i]));
  if (!(scale > 0)) {
    status = ITA_RANK;
    goto done;
  }
  for (size_t i = 0; i < n * p; i++)
    scaled[i] = x[i] / scale;
  size_t count = initial;
  memcpy (result->indices, seed->indices, initial * sizeof (size_t));
  for (size_t i = 0; i < initial; i++)
    member[result->indices[i]] = 1;
  status = ITA_CONVERGENCE;
  for (size_t iteration = 0; iteration < options->control.max_iter; iteration++) {
    memset (result->counts, 0, n * sizeof (size_t));
    size_t previous = count;
    for (size_t c = 0; c < previous; c++) {
      const double *direction = scaled + result->indices[c] * p;
      double minimum = INFINITY, maximum = -INFINITY;
      size_t lower = 0, upper = 0;
      for (size_t i = 0; i < n; i++) {
        double projection = ita_dot (scaled + i * p, direction, p);
        if (projection < minimum) {
          minimum = projection;
          lower = i;
        }
        if (projection > maximum) {
          maximum = projection;
          upper = i;
        }
      }
      result->counts[lower]++;
      result->counts[upper]++;
    }
    for (size_t i = 0; i < n; i++)
      if (result->counts[i] && !member[i]) {
        member[i] = 1;
        result->indices[count++] = i;
      }
    size_t added = count - previous;
    result->report = (ita_report){ITA_STOP_LIMIT, iteration + 1, (double)count};
    if (!added ||
        (options->control.rel_tol > 0 && (double)added / previous <= options->control.rel_tol)) {
      result->report.reason = ITA_STOP_RELATIVE;
      status = ITA_OK;
      break;
    }
    if (options->control.abs_tol > 0 && (double)added <= options->control.abs_tol) {
      result->report.reason = ITA_STOP_ABSOLUTE;
      status = ITA_OK;
      break;
    }
  }
  if (status == ITA_OK || status == ITA_CONVERGENCE) {
    ita_status copied = copy_selected (x, p, count, result);
    if (copied != ITA_OK)
      status = copied;
  }
done:
  ita_extract_free (seed);
  free (scaled);
  free (member);
  if (status == ITA_OK || status == ITA_CONVERGENCE)
    *out = result;
  else
    ita_extract_free (result);
  return status;
}
