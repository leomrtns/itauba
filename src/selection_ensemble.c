/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file selection_ensemble.c
    \brief Extraction over complete input draws; deliberately separate from generic summary
   callbacks.
 */
#include "itauba/uncertainty.h"
#include "internal.h"

/* Destroy every extraction-ensemble array and copied signal. */
void
ita_selection_ensemble_free (ita_selection_ensemble *r)
{
  if (!r)
    return;
  ita_matrix_free (r->signals);
  free (r->indices);
  free (r->selection_frequency);
  free (r->reports);
  free (r);
}

/* Propagate same-row-identity matrix draws through observed-component selection. */
ita_status
ita_extract_ensemble (const double *x, size_t draws, size_t n, size_t p, size_t k,
                      ita_extract_method method, const ita_extract_options *options,
                      ita_selection_ensemble **out)
{
  if (!out)
    return ITA_INVALID;
  *out = NULL;
  if (!draws || !k || !ita_product (n, p, sizeof (double)))
    return ITA_INVALID;
  if (!ita_product (draws, n * p, sizeof (double)) || !ita_product (draws, k, sizeof (size_t)) ||
      !ita_product (draws, 1, sizeof (ita_report)))
    return ITA_OVERFLOW;
  if (!ita_valid (x, draws, n * p))
    return ITA_INVALID;
  ita_selection_ensemble *r = calloc (1, sizeof (*r));
  if (!r)
    return ITA_ALLOC;
  r->draws = draws;
  r->observations = n;
  r->components = k;
  r->indices = malloc (draws * k * sizeof (size_t));
  r->selection_frequency = calloc (n, sizeof (double));
  r->reports = malloc (draws * sizeof (ita_report));
  ita_status status = ita_matrix_new (draws * k, p, &r->signals);
  if (!r->indices || !r->selection_frequency || !r->reports || status != ITA_OK) {
    ita_selection_ensemble_free (r);
    return status == ITA_OK ? ITA_ALLOC : status;
  }
  for (size_t d = 0; d < draws; ++d) {
    ita_extract_result *selected = NULL;
    /* The same random initialisation for every draw separates input uncertainty
       from extra random algorithm initialisation noise. Multiple starts remain
       available; repeat the ensemble with other seeds to assess local optima. */
    status = ita_extract (x + d * n * p, n, p, k, method, options, &selected);
    if (status != ITA_OK) {
      ita_extract_free (selected);
      ita_selection_ensemble_free (r);
      return status;
    }
    memcpy (r->signals->data + d * k * p, selected->signals->data, k * p * sizeof (double));
    memcpy (r->indices + d * k, selected->indices, k * sizeof (size_t));
    r->reports[d] = selected->report;
    for (size_t j = 0; j < k; ++j)
      r->selection_frequency[selected->indices[j]] += 1.0 / draws;
    ita_extract_free (selected);
  }
  *out = r;
  return ITA_OK;
}
