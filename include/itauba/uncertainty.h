/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file uncertainty.h
    \brief Summarise and propagate supplied distributions of matrix draws.

    Include this header for model-independent summaries/callbacks or extraction
    ensembles. analysis.h is included only for ensemble selector types; generic
    summaries/propagation have no extraction or sampling link dependency. Draws
    may come from bayes.h, Kalman paths, bootstrap or an external simulation;
    this header neither runs inference nor assigns a probability interpretation.
    Add other task headers only when your callback calls their functions.
    See docs/uncertainty.md for dependence, alignment and interpretation.
 */
#ifndef ITAUBA_UNCERTAINTY_H
#define ITAUBA_UNCERTAINTY_H
#include "analysis.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  size_t draws, variables;
  double *mean;               /**< variables arithmetic means. */
  double *standard_deviation; /**< variables sample SD, denominator draws-1. */
  double *lower, *median,
      *upper;         /**< variables interpolated quantiles at the requested probabilities. */
  double *exceedance; /**< variables Pr(value>threshold), or NULL when no thresholds supplied. */
} ita_draw_summary;

/*! \brief Summarise finite draws without imposing a draw-generating model.
    values is draws*variables, draws>=2; 0<=lower_probability<=.5<=upper_probability<=1. thresholds
   has variables entries or NULL. out owns variable-wise means, sample SD, quantiles and optional
   strict exceedance fractions. Errors leave NULL; release with ita_draw_summary_free. SD is not
   Monte Carlo error, and no mixing/factor alignment is performed.
 */
ita_status ita_draw_summarise (const double *values, size_t draws, size_t variables,
                               double lower_probability, double upper_probability,
                               const double *thresholds, ita_draw_summary **out);

/*! \brief Destroy all draw-summary arrays.
    summary may be NULL; all returned arrays share this lifetime and must not be destroyed
   individually.
 */
void ita_draw_summary_free (ita_draw_summary *summary);
/* One borrowed rows*cols draw, one caller-owned output_size output vector.
   A callback must not change inputs, retain buffers, or free output storage.
   context is caller-owned; callbacks execute serially. An error aborts the
   entire calculation, without silently excluding inconvenient draws. */
typedef ita_status (*ita_draw_transform) (const double *draw, size_t rows, size_t cols,
                                          void *context, double *output, size_t output_size);

/*! \brief Apply a caller callback to every complete matrix draw.
    values is draws*rows*cols; transform is required and receives one borrowed rows*cols draw,
   context and output_size writable values. out owns draws*output_size. Callbacks run serially; any
   callback error (including a limit) or non-finite output aborts with NULL rather than dropping
   draws. Release with ita_matrix_free.
 */
ita_status ita_draw_propagate (const double *values, size_t draws, size_t rows, size_t cols,
                               size_t output_size, ita_draw_transform transform, void *context,
                               ita_matrix **out);
typedef struct {
  size_t draws, observations, components;
  ita_matrix *signals;         /* (draws*components)*variables, no component alignment */
  size_t *indices;             /* draws*components original observation IDs */
  double *selection_frequency; /* observations; each row selected at most once per draw */
  ita_report *reports;         /* draws */
} ita_selection_ensemble;

/*! \brief Propagate same-row-identity matrix draws through observed-component selection.
    values is draws*observations*variables. components, method and options follow ita_extract. out
   owns selected rows/indices, per-draw reports and selection frequencies; any failed or limited
   draw returns NULL. Release with ita_selection_ensemble_free. Frequencies concern row selection
   under the supplied law, not physical purity or an implicit Bayesian/bootstrapped model.
 */
ita_status ita_extract_ensemble (const double *values, size_t draws, size_t observations,
                                 size_t variables, size_t components, ita_extract_method method,
                                 const ita_extract_options *options, ita_selection_ensemble **out);

/*! \brief Destroy every extraction-ensemble array and copied signal.
    result may be NULL. It is independent of input draws and all selected signal/index/report views
   become invalid on destruction.
 */
void ita_selection_ensemble_free (ita_selection_ensemble *result);
#ifdef __cplusplus
}
#endif
#endif
