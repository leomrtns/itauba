/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file uncertainty.h
    \brief Propagate draws through numerical calculations without assuming how the draws were generated. */
#ifndef ITAUBA_UNCERTAINTY_H
#define ITAUBA_UNCERTAINTY_H
#include "analysis.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  size_t draws, variables;
  double *mean, *standard_deviation, *lower, *median, *upper, *exceedance;
} ita_draw_summary;
/* Values is draws*variables. Quantiles use linear order-statistic interpolation.
   thresholds, if supplied, has variables values; exceedance estimates Pr(value>
   threshold), not a point-mass inclusion probability. No mixing diagnosis is
   implied. Samples from different chains must be checked before pooling them. */
ita_status ita_draw_summarise(const double *values, size_t draws, size_t variables,
                              double lower_probability, double upper_probability,
                              const double *thresholds, ita_draw_summary **out);
void ita_draw_summary_free(ita_draw_summary *summary);
/* One borrowed rows*cols draw, one caller-owned output_size output vector.
   A callback must not change inputs, retain buffers, or free output storage.
   context is caller-owned; callbacks execute serially. An error aborts the
   entire calculation, without silently excluding inconvenient draws. */
typedef ita_status (*ita_draw_transform)(const double *draw, size_t rows, size_t cols,
                                        void *context, double *output, size_t output_size);
ita_status ita_draw_propagate(const double *values, size_t draws, size_t rows, size_t cols,
                              size_t output_size, ita_draw_transform transform, void *context,
                              ita_matrix **out);
typedef struct {
  size_t draws, observations, components;
  ita_matrix *signals; /* (draws*components)*variables, no component alignment */
  size_t *indices; /* draws*components original observation IDs */
  double *selection_frequency; /* observations; each row selected at most once per draw */
  ita_report *reports; /* draws */
} ita_selection_ensemble;
/* Run N-FINDR, ATGP or PPI on every draw of a SAME-shaped observation matrix.
   Frequencies concern observed row identity under the supplied draw law; they
   are not posterior purity probabilities. A failed/limited solve aborts with
   NULL output. No bootstrap or posterior model is imposed implicitly. */
ita_status ita_extract_ensemble(const double *values, size_t draws, size_t observations,
                                size_t variables, size_t components, ita_extract_method method,
                                const ita_extract_options *options, ita_selection_ensemble **out);
void ita_selection_ensemble_free(ita_selection_ensemble *result);
#ifdef __cplusplus
}
#endif
#endif
