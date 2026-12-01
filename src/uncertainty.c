/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/uncertainty.h"
#include "internal.h"

void ita_draw_summary_free(ita_draw_summary *s)
{
  if (!s) return;
  free(s->mean); free(s->standard_deviation); free(s->lower); free(s->median);
  free(s->upper); free(s->exceedance); free(s);
}

ita_status ita_draw_summarise(const double *x, size_t draws, size_t p, double lower,
                              double upper, const double *thresholds, ita_draw_summary **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (draws < 2 || !ita_valid(x, draws, p) || !isfinite(lower) || !isfinite(upper) ||
      lower < 0 || lower > .5 || upper < .5 || upper > 1 ||
      (thresholds && !ita_valid(thresholds, 1, p))) return ITA_INVALID;
  ita_draw_summary *s = calloc(1, sizeof(*s));
  double *scratch = malloc(draws * sizeof(double));
  if (!s || !scratch) { free(s); free(scratch); return ITA_ALLOC; }
  s->draws = draws; s->variables = p;
  s->mean = malloc(p * sizeof(double)); s->standard_deviation = malloc(p * sizeof(double));
  s->lower = malloc(p * sizeof(double)); s->median = malloc(p * sizeof(double));
  s->upper = malloc(p * sizeof(double));
  if (thresholds) s->exceedance = malloc(p * sizeof(double));
  if (!s->mean || !s->standard_deviation || !s->lower || !s->median || !s->upper ||
      (thresholds && !s->exceedance)) { ita_draw_summary_free(s); free(scratch); return ITA_ALLOC; }
  for (size_t j = 0; j < p; ++j) {
    long double mean = 0, sum = 0;
    size_t count = 0;
    for (size_t d = 0; d < draws; ++d) {
      scratch[d] = x[d*p+j]; mean += (long double)scratch[d] / draws;
      if (thresholds && scratch[d] > thresholds[j]) ++count;
    }
    for (size_t d = 0; d < draws; ++d) {
      long double delta = scratch[d] - mean; sum += delta * delta;
    }
    s->mean[j] = (double)mean;
    s->standard_deviation[j] = (double)sqrtl(sum / (draws-1));
    s->lower[j] = ita_quantile(scratch, draws, lower);
    s->median[j] = ita_quantile(scratch, draws, .5);
    s->upper[j] = ita_quantile(scratch, draws, upper);
    if (thresholds) s->exceedance[j] = (double)count / draws;
    if (!isfinite(s->standard_deviation[j])) {
      ita_draw_summary_free(s); free(scratch); return ITA_NUMERIC;
    }
  }
  free(scratch); *out = s; return ITA_OK;
}

ita_status ita_draw_propagate(const double *x, size_t draws, size_t rows, size_t cols,
                              size_t p, ita_draw_transform transform, void *context,
                              ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!transform || !draws || !ita_product(rows, cols, sizeof(double)) || !p) return ITA_INVALID;
  size_t block = rows*cols;
  if (!ita_product(draws, block, sizeof(double))) return ITA_OVERFLOW;
  if (!ita_valid(x, draws, block)) return ITA_INVALID;
  ita_matrix *result = NULL;
  ita_status status = ita_matrix_new(draws, p, &result);
  if (status != ITA_OK) return status;
  for (size_t d = 0; d < draws; ++d) {
    status = transform(x+d*block, rows, cols, context, result->data+d*p, p);
    if (status == ITA_OK && !ita_valid(result->data+d*p, 1, p)) status = ITA_NUMERIC;
    if (status != ITA_OK) { ita_matrix_free(result); return status; }
  }
  *out = result; return ITA_OK;
}

void ita_selection_ensemble_free(ita_selection_ensemble *r)
{
  if (!r) return;
  ita_matrix_free(r->signals); free(r->indices); free(r->selection_frequency);
  free(r->reports); free(r);
}

ita_status ita_extract_ensemble(const double *x, size_t draws, size_t n, size_t p,
                                size_t k, ita_extract_method method,
                                const ita_extract_options *options, ita_selection_ensemble **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!draws || !k || !ita_product(n,p,sizeof(double))) return ITA_INVALID;
  if (!ita_product(draws,n*p,sizeof(double)) || !ita_product(draws,k,sizeof(size_t)) ||
      !ita_product(draws,1,sizeof(ita_report))) return ITA_OVERFLOW;
  if (!ita_valid(x,draws,n*p)) return ITA_INVALID;
  ita_selection_ensemble *r = calloc(1,sizeof(*r));
  if (!r) return ITA_ALLOC;
  r->draws=draws; r->observations=n; r->components=k;
  r->indices=malloc(draws*k*sizeof(size_t)); r->selection_frequency=calloc(n,sizeof(double));
  r->reports=malloc(draws*sizeof(ita_report));
  ita_status status=ita_matrix_new(draws*k,p,&r->signals);
  if (!r->indices || !r->selection_frequency || !r->reports || status!=ITA_OK) {
    ita_selection_ensemble_free(r); return status==ITA_OK ? ITA_ALLOC : status;
  }
  for (size_t d=0; d<draws; ++d) {
    ita_extract_result *selected=NULL;
    /* The same random initialisation for every draw separates input uncertainty
       from extra random algorithm initialisation noise. Multiple starts remain
       available; repeat the ensemble with other seeds to assess local optima. */
    status=ita_extract(x+d*n*p,n,p,k,method,options,&selected);
    if (status!=ITA_OK) { ita_extract_free(selected); ita_selection_ensemble_free(r); return status; }
    memcpy(r->signals->data+d*k*p,selected->signals->data,k*p*sizeof(double));
    memcpy(r->indices+d*k,selected->indices,k*sizeof(size_t)); r->reports[d]=selected->report;
    for (size_t j=0; j<k; ++j) r->selection_frequency[selected->indices[j]]+=1.0/draws;
    ita_extract_free(selected);
  }
  *out=r; return ITA_OK;
}
