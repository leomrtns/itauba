/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file analysis.c
    \brief PCA fitting/projection/reconstruction only; metrics and component selection are separate
   objects.
 */
#include "itauba/analysis.h"
#include "internal.h"

/* Destroy a fitted PCA decomposition and its arrays. */
void
ita_pca_free (ita_pca_result *result)
{
  if (!result)
    return;
  free (result->mean);
  free (result->singular_values);
  free (result->scores);
  free (result->loadings);
  free (result->variance_ratio);
  free (result);
}

/* Fit a centred thin PCA decomposition of an observation matrix.
   Centre columns, run a thin SVD once, and copy only the requested factors. Keep the full singular
   spectrum when calculating variance ratios. */
ita_status
ita_pca (const double *x, size_t n, size_t p, size_t k, const ita_control *control,
         ita_pca_result **out, ita_report *report)
{
  if (report)
    *report = (ita_report){ITA_STOP_NONE, 0, INFINITY};
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!ita_valid (x, n, p) || !k || k > n || k > p || (control && !ita_control_valid (control)))
    return ITA_INVALID;
  size_t r = n < p ? n : p;
  if (!ita_product (n, r, sizeof (double)) || !ita_product (r, p, sizeof (double)))
    return ITA_OVERFLOW;
  ita_pca_result *fit = calloc (1, sizeof (*fit));
  double *centred = malloc (n * p * sizeof (double)), *u = malloc (n * r * sizeof (double));
  double *s = malloc (r * sizeof (double)), *vt = malloc (r * p * sizeof (double));
  if (!fit || !centred || !u || !s || !vt) {
    free (centred);
    free (u);
    free (s);
    free (vt);
    free (fit);
    return ITA_ALLOC;
  }
  fit->observations = n;
  fit->variables = p;
  fit->components = k;
  fit->mean = calloc (p, sizeof (double));
  fit->singular_values = malloc (k * sizeof (double));
  fit->scores = malloc (n * k * sizeof (double));
  fit->loadings = malloc (k * p * sizeof (double));
  fit->variance_ratio = calloc (k, sizeof (double));
  if (!fit->mean || !fit->singular_values || !fit->scores || !fit->loadings ||
      !fit->variance_ratio) {
    ita_pca_free (fit);
    free (centred);
    free (u);
    free (s);
    free (vt);
    return ITA_ALLOC;
  }
  for (size_t j = 0; j < p; j++) {
    long double mean = 0;
    for (size_t i = 0; i < n; i++)
      mean += (long double)x[i * p + j] / n;
    fit->mean[j] = (double)mean;
    for (size_t i = 0; i < n; i++)
      centred[i * p + j] = x[i * p + j] - fit->mean[j];
  }
  if (!ita_valid (centred, n, p)) {
    if (report)
      report->reason = ITA_STOP_NUMERIC;
    ita_pca_free (fit);
    free (centred);
    free (u);
    free (s);
    free (vt);
    return ITA_NUMERIC;
  }
  ita_status status = ita_svd (centred, n, p, u, s, vt, control, report);
  if (status == ITA_OK) {
    long double total = 0;
    for (size_t j = 0; j < r; j++)
      total += (long double)s[j] * s[j];
    for (size_t j = 0; j < k; j++) {
      fit->singular_values[j] = s[j];
      fit->variance_ratio[j] = total > 0 ? (double)((long double)s[j] * s[j] / total) : 0;
      memcpy (fit->loadings + j * p, vt + j * p, p * sizeof (double));
      for (size_t i = 0; i < n; i++)
        fit->scores[i * k + j] = u[i * r + j] * s[j];
    }
    *out = fit;
  } else
    ita_pca_free (fit);
  free (centred);
  free (u);
  free (s);
  free (vt);
  return status;
}

/* Project new observations using an existing PCA fit. */
ita_status
ita_pca_transform (const ita_pca_result *fit, const double *x, size_t n, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!fit || !fit->components || !fit->variables || !fit->mean || !fit->loadings ||
      !ita_valid (x, n, fit->variables))
    return ITA_INVALID;
  size_t p = fit->variables, k = fit->components;
  ita_status status = ita_matrix_new (n, k, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n; i++)
    for (size_t c = 0; c < k; c++) {
      long double sum = 0;
      for (size_t j = 0; j < p; j++)
        sum += ((long double)x[i * p + j] - fit->mean[j]) * fit->loadings[c * p + j];
      (*out)->data[i * k + c] = (double)sum;
      if (!isfinite ((*out)->data[i * k + c])) {
        ita_matrix_free (*out);
        *out = NULL;
        return ITA_NUMERIC;
      }
    }
  return ITA_OK;
}

/* Reconstruct observations from PCA scores and the training mean. */
ita_status
ita_pca_reconstruct (const ita_pca_result *fit, const double *scores, size_t n, ita_matrix **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!fit || !fit->components || !fit->variables || !fit->mean || !fit->loadings)
    return ITA_INVALID;
  if (!scores) {
    if (n != fit->observations)
      return ITA_INVALID;
    scores = fit->scores;
  }
  size_t p = fit->variables, k = fit->components;
  if (!ita_valid (scores, n, k))
    return ITA_INVALID;
  ita_status status = ita_matrix_new (n, p, out);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < p; j++) {
      long double sum = fit->mean[j];
      for (size_t c = 0; c < k; c++)
        sum += (long double)scores[i * k + c] * fit->loadings[c * p + j];
      (*out)->data[i * p + j] = (double)sum;
      if (!isfinite ((*out)->data[i * p + j])) {
        ita_matrix_free (*out);
        *out = NULL;
        return ITA_NUMERIC;
      }
    }
  return ITA_OK;
}
