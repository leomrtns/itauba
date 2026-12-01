/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file selection.c
    \brief N-FINDR, ATGP and PPI observed-row selection; PCA and local RNG are explicit
   prerequisites.
 */
#include "itauba/analysis.h"
#include "internal.h"
#include <prob_distribution.h>

/* Construct N-FINDR/PPI extraction options. */
ita_extract_options
ita_extract_options_default (void)
{
  ita_extract_options options;
  options.starts = 4;
  options.projections = 1000;
  options.seed = 0;
  options.control = ita_control_default ();
  options.control.max_iter = 100;
  options.control.abs_tol = 0;
  options.control.rel_tol = 1e-12;
  options.svd_control = (ita_control){100, 0, 8 * DBL_EPSILON};
  return options;
}

/* Destroy an observed-component extraction result. */
void
ita_extract_free (ita_extract_result *result)
{
  if (!result)
    return;
  ita_matrix_free (result->signals);
  free (result->indices);
  free (result->counts);
  free (result);
}

/* Test original-row identity to keep observed simplex vertices distinct. */
static int
selected (const size_t *ids, size_t count, size_t row)
{
  for (size_t i = 0; i < count; i++)
    if (ids[i] == row)
      return 1;
  return 0;
}

/* log |det([1,z])|. z columns have been standardised by singular value.
   Partial pivoting and logarithms avoid overflow/underflow of raw volumes.
   Compare simplex volume on the log scale with pivoted elimination, avoiding raw determinant
   overflow. */
static double
simplex_logdet (const double *z, size_t d, const size_t *ids, double *a)
{
  size_t k = d + 1;
  for (size_t i = 0; i < k; i++) {
    a[i * k] = 1;
    for (size_t j = 0; j < d; j++)
      a[i * k + j + 1] = z[ids[i] * d + j];
  }
  double result = 0;
  for (size_t j = 0; j < k; j++) {
    size_t pivot = j;
    for (size_t i = j + 1; i < k; i++)
      if (fabs (a[i * k + j]) > fabs (a[pivot * k + j]))
        pivot = i;
    double diagonal = fabs (a[pivot * k + j]);
    if (diagonal <= 32 * DBL_EPSILON)
      return -INFINITY;
    if (pivot != j)
      for (size_t c = j; c < k; c++) {
        double swap = a[pivot * k + c];
        a[pivot * k + c] = a[j * k + c];
        a[j * k + c] = swap;
      }
    result += log (diagonal);
    for (size_t i = j + 1; i < k; i++) {
      double factor = a[i * k + j] / a[j * k + j];
      for (size_t c = j + 1; c < k; c++)
        a[i * k + c] -= factor * a[j * k + c];
    }
  }
  return result;
}

/* Greedy affine independent fallback if random initial vertices are degenerate.
   Recover a nondegenerate initial simplex by greedily adding affine residual directions. */
static ita_status
affine_initialise (const double *z, size_t n, size_t d, size_t first, size_t *ids)
{
  double *residual = malloc (n * d * sizeof (double)), *basis = malloc (d * sizeof (double));
  if (!residual || !basis) {
    free (residual);
    free (basis);
    return ITA_ALLOC;
  }
  ids[0] = first;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < d; j++)
      residual[i * d + j] = z[i * d + j] - z[first * d + j];
  for (size_t c = 1; c <= d; c++) {
    size_t best = SIZE_MAX;
    double energy = -1;
    for (size_t i = 0; i < n; i++)
      if (!selected (ids, c, i)) {
        double norm = ita_dot (residual + i * d, residual + i * d, d);
        if (norm > energy) {
          best = i;
          energy = norm;
        }
      }
    if (best == SIZE_MAX || !(energy > DBL_EPSILON * DBL_EPSILON)) {
      free (residual);
      free (basis);
      return ITA_RANK;
    }
    ids[c] = best;
    for (size_t j = 0; j < d; j++)
      basis[j] = residual[best * d + j] / sqrt (energy);
    for (size_t i = 0; i < n; i++) {
      double projection = ita_dot (residual + i * d, basis, d);
      for (size_t j = 0; j < d; j++)
        residual[i * d + j] -= projection * basis[j];
    }
  }
  free (residual);
  free (basis);
  return ITA_OK;
}

/* Select residual-energy maxima after reorthogonalising against previously chosen observed
 * directions. */
static ita_status
extract_atgp (const double *x, size_t n, size_t p, size_t k, ita_extract_result *result)
{
  double *residual = malloc (n * p * sizeof (double)), *basis = malloc (p * sizeof (double));
  if (!residual || !basis) {
    free (residual);
    free (basis);
    return ITA_ALLOC;
  }
  double scale = 0;
  for (size_t i = 0; i < n * p; i++)
    scale = fmax (scale, fabs (x[i]));
  if (!(scale > 0)) {
    free (residual);
    free (basis);
    return ITA_RANK;
  }
  for (size_t i = 0; i < n * p; i++)
    residual[i] = x[i] / scale;
  double initial = 0;
  for (size_t c = 0; c < k; c++) {
    size_t best = SIZE_MAX;
    double energy = -1;
    for (size_t i = 0; i < n; i++)
      if (!selected (result->indices, c, i)) {
        double value = ita_dot (residual + i * p, residual + i * p, p);
        if (value > energy) {
          best = i;
          energy = value;
        }
      }
    if (!c)
      initial = energy;
    if (best == SIZE_MAX || energy <= initial * 1e-24) {
      free (residual);
      free (basis);
      return ITA_RANK;
    }
    result->indices[c] = best;
    for (size_t j = 0; j < p; j++)
      basis[j] = residual[best * p + j] / sqrt (energy);
    /* Reorthogonalise residuals against the new direction to limit cancellation. */
    for (size_t i = 0; i < n; i++)
      for (size_t pass = 0; pass < 2; pass++) {
        double dot = ita_dot (residual + i * p, basis, p);
        for (size_t j = 0; j < p; j++)
          residual[i * p + j] -= dot * basis[j];
      }
  }
  result->report = (ita_report){ITA_STOP_DIRECT, k, 0};
  for (size_t i = 0; i < n * p; i++)
    result->report.objective += residual[i] * residual[i];
  free (residual);
  free (basis);
  return ITA_OK;
}

/* Count extremes over local Gaussian projection directions and rank original observations by count.
 */
static ita_status
extract_ppi (const double *z, size_t n, size_t d, size_t k, const ita_extract_options *options,
             ita_rng *rng, ita_extract_result *result)
{
  double *direction = malloc (d * sizeof (double));
  result->counts = calloc (n, sizeof (size_t));
  if (!direction || !result->counts) {
    free (direction);
    return ITA_ALLOC;
  }
  for (size_t iteration = 0; iteration < options->projections; iteration++) {
    for (size_t j = 0; j < d; j++)
      direction[j] = ita_rng_normal (rng);
    double minimum = INFINITY, maximum = -INFINITY;
    size_t lower = 0, upper = 0;
    for (size_t i = 0; i < n; i++) {
      double projection = ita_dot (z + i * d, direction, d);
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
  for (size_t c = 0; c < k; c++) {
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < n; i++)
      if (!selected (result->indices, c, i))
        if (best == SIZE_MAX || result->counts[i] > result->counts[best])
          best = i;
    result->indices[c] = best;
  }
  result->report = (ita_report){ITA_STOP_DIRECT, options->projections,
                                (double)result->counts[result->indices[0]]};
  free (direction);
  return ITA_OK;
}

/* Exchange one simplex vertex at a time across starts; retain the winning monotone log-volume
 * search. */
static ita_status
extract_nfindr (const double *z, size_t n, size_t d, const ita_extract_options *options,
                ita_rng *rng, ita_extract_result *result)
{
  size_t k = d + 1;
  if (!ita_product (k, k, sizeof (double)))
    return ITA_OVERFLOW;
  size_t *ids = malloc (k * sizeof (size_t)), *permutation = malloc (n * sizeof (size_t));
  double *scratch = malloc (k * k * sizeof (double));
  if (!ids || !permutation || !scratch) {
    free (ids);
    free (permutation);
    free (scratch);
    return ITA_ALLOC;
  }
  double global = -INFINITY;
  ita_status status = ITA_OK, best_status = ITA_CONVERGENCE;
  for (size_t start = 0; start < options->starts; start++) {
    for (size_t i = 0; i < n; i++)
      permutation[i] = i;
    for (size_t i = 0; i < k; i++) {
      size_t row = i + (size_t)(ita_rng_uniform (rng) * (n - i));
      if (row >= n)
        row = n - 1;
      size_t swap = permutation[i];
      permutation[i] = permutation[row];
      permutation[row] = swap;
      ids[i] = permutation[i];
    }
    double volume = simplex_logdet (z, d, ids, scratch);
    if (!isfinite (volume)) {
      status = affine_initialise (z, n, d, ids[0], ids);
      if (status != ITA_OK)
        break;
      volume = simplex_logdet (z, d, ids, scratch);
      if (!isfinite (volume)) {
        status = ITA_RANK;
        break;
      }
    }
    ita_report report = {ITA_STOP_LIMIT, 0, volume};
    ita_status run_status = ITA_CONVERGENCE;
    for (size_t iteration = 0; iteration < options->control.max_iter; iteration++) {
      double previous = volume;
      for (size_t position = 0; position < k; position++) {
        for (size_t row = 0; row < n; row++)
          if (!selected (ids, k, row)) {
            size_t old = ids[position];
            ids[position] = row;
            double candidate = simplex_logdet (z, d, ids, scratch);
            /* Numerical ties are never exchanges; retained volume is monotone. */
            if (candidate > volume + 16 * DBL_EPSILON * fmax (1, fabs (volume)))
              volume = candidate;
            else
              ids[position] = old;
          }
      }
      double gain = volume - previous;
      report.iterations = iteration + 1;
      report.objective = volume;
      if (gain == 0 || (options->control.rel_tol > 0 && gain <= log1p (options->control.rel_tol))) {
        report.reason = ITA_STOP_RELATIVE;
        run_status = ITA_OK;
        break;
      }
      if (options->control.abs_tol > 0 && gain <= options->control.abs_tol) {
        report.reason = ITA_STOP_ABSOLUTE;
        run_status = ITA_OK;
        break;
      }
    }
    if (volume > global || (volume == global && run_status == ITA_OK)) {
      global = volume;
      memcpy (result->indices, ids, k * sizeof (size_t));
      result->report = report;
      best_status = run_status;
    }
  }
  free (ids);
  free (permutation);
  free (scratch);
  return status == ITA_OK ? best_status : status;
}

/* Select distinct observed rows using N-FINDR, ATGP or PPI. */
ita_status
ita_extract (const double *x, size_t n, size_t p, size_t k, ita_extract_method method,
             const ita_extract_options *supplied, ita_extract_result **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  ita_extract_options defaults = ita_extract_options_default ();
  const ita_extract_options *options = supplied ? supplied : &defaults;
  if (!ita_valid (x, n, p) || !k || k > n || method < ITA_NFINDR || method > ITA_PPI ||
      (method == ITA_ATGP && k > p) || (method == ITA_NFINDR && k - 1 > p) || !options->starts ||
      !options->projections || options->projections > SIZE_MAX / 2 ||
      !ita_control_valid (&options->control) || !ita_control_valid (&options->svd_control))
    return ITA_INVALID;
  ita_extract_result *result = calloc (1, sizeof (*result));
  if (!result)
    return ITA_ALLOC;
  result->indices = malloc (k * sizeof (size_t));
  if (!result->indices) {
    ita_extract_free (result);
    return ITA_ALLOC;
  }
  ita_status status = ITA_OK;
  int selection_available = 0;
  ita_rng rng;
  ita_rng_seed (&rng, options->seed);
  if (k == 1) {
    double maximum = -1, scale = 0;
    for (size_t i = 0; i < n * p; i++)
      scale = fmax (scale, fabs (x[i]));
    result->indices[0] = 0;
    for (size_t i = 0; i < n; i++) {
      long double sum = 0;
      for (size_t j = 0; j < p; j++) {
        long double value = scale > 0 ? x[i * p + j] / scale : 0;
        sum += value * value;
      }
      if (sum > maximum) {
        maximum = (double)sum;
        result->indices[0] = i;
      }
    }
    result->report = (ita_report){ITA_STOP_DIRECT, 1, maximum};
    selection_available = 1;
  } else if (method == ITA_ATGP) {
    status = extract_atgp (x, n, p, k, result);
    selection_available = status == ITA_OK;
  } else {
    size_t r = n < p ? n : p, d = method == ITA_NFINDR ? k - 1 : r;
    ita_pca_result *fit = NULL;
    status = ita_pca (x, n, p, d, &options->svd_control, &fit, NULL);
    if (status == ITA_OK) {
      size_t rank = 0;
      for (size_t j = 0; j < d; j++)
        if (fit->singular_values[j] > fit->singular_values[0] * 1e-12)
          rank++;
      if (!rank || (method == ITA_NFINDR && rank < d))
        status = ITA_RANK;
      else if (method == ITA_PPI) {
        status = extract_ppi (fit->scores, n, d, k, options, &rng, result);
        selection_available = status == ITA_OK;
      } else {
        double logscale = 0;
        for (size_t j = 0; j < d; j++) {
          logscale += log (fit->singular_values[j]);
          for (size_t i = 0; i < n; i++)
            fit->scores[i * d + j] /= fit->singular_values[j];
        }
        status = extract_nfindr (fit->scores, n, d, options, &rng, result);
        selection_available = status == ITA_OK || status == ITA_CONVERGENCE;
        /* Volume is determinant divided by d!: report physical PCA-space simplex volume. */
        /* Use the portable foundation: some libm lgamma implementations write
           shared signgam even when only the log-factorial magnitude is needed. */
        result->report.objective += logscale - crpx_lgammafn ((double)d + 1, NULL);
      }
    }
    ita_pca_free (fit);
  }
  if (selection_available && (status == ITA_OK || status == ITA_CONVERGENCE)) {
    ita_status allocated = ita_matrix_new (k, p, &result->signals);
    if (allocated != ITA_OK)
      status = allocated;
    else {
      for (size_t c = 0; c < k; c++)
        memcpy (result->signals->data + c * p, x + result->indices[c] * p, p * sizeof (double));
      *out = result;
      return status;
    }
  }
  ita_extract_free (result);
  return status;
}
