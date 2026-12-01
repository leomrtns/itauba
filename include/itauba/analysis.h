/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file analysis.h
    \brief Matrix analysis, observed-component extraction and ordered-data summaries. */
#ifndef ITAUBA_ANALYSIS_H
#define ITAUBA_ANALYSIS_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t observations, variables, components;
  double *mean, *singular_values, *scores, *loadings, *variance_ratio;
} ita_pca_result;
/* X is observations*variables row-major. Scores are observations*components;
   loadings are components*variables. The decomposition owns every array.
   Centring is across observations. No physical-background interpretation is implied. */
ita_status ita_pca(const double *x, size_t observations, size_t variables, size_t components,
                   const ita_control *control, ita_pca_result **out, ita_report *report);
void ita_pca_free(ita_pca_result *result);
ita_status ita_pca_transform(const ita_pca_result *fit, const double *x, size_t observations,
                             ita_matrix **out);
/* scores may be NULL to reconstruct the training observations; otherwise supply
   observations*fit->components entries. Mean is added to the result. */
ita_status ita_pca_reconstruct(const ita_pca_result *fit, const double *scores, size_t observations,
                               ita_matrix **out);

typedef enum { ITA_NFINDR=0, ITA_ATGP, ITA_PPI } ita_extract_method;
typedef struct {
  size_t starts, projections;
  uint64_t seed;
  ita_control control, svd_control;
} ita_extract_options;
typedef struct {
  ita_matrix *signals;
  size_t *indices, *counts;
  ita_report report;
} ita_extract_result;
ita_extract_options ita_extract_options_default(void);
/* Selected signals are independently owned original observed rows. counts has
   observations entries for PPI, NULL otherwise. N-FINDR is a local volume search;
   its exchange-iteration-limit result remains available with ITA_CONVERGENCE.
   An exhausted inner SVD returns ITA_CONVERGENCE with *out=NULL. See docs for
   the log-volume objective, stopping thresholds and affine-rank requirement. */
ita_status ita_extract(const double *x, size_t observations, size_t variables, size_t components,
                       ita_extract_method method, const ita_extract_options *options,
                       ita_extract_result **out);
void ita_extract_free(ita_extract_result *result);

/* Integrate piecewise-linear signals on a strictly increasing physical axis.
   Endpoints are interpolated. subtract_line removes the line through endpoints.
   Output is observations*1 and has signal*axis units. */
ita_status ita_band_integral(const double *axis, const double *x, size_t observations, size_t variables,
                             double lower, double upper, int subtract_line, ita_matrix **out);
typedef enum { ITA_DISTANCE_EUCLIDEAN=0, ITA_DISTANCE_SAM, ITA_DISTANCE_COSINE,
               ITA_DISTANCE_CORRELATION, ITA_DISTANCE_SID } ita_distance_method;
ita_status ita_distance(const double *first, const double *second, size_t size,
                        ita_distance_method method, double *out);
/* Shannon entropy in nats after row normalisation. Negative data are invalid;
   rows with zero total have NaN entropy, an explicitly undefined composition. */
ita_status ita_entropy(const double *x, size_t observations, size_t components, ita_matrix **out);
/* Time is row order. block_average drops an incomplete last block if drop!=0,
   otherwise rejects it. Neither operation infers or repairs missing time points. */
ita_status ita_block_average(const double *x, size_t observations, size_t variables,
                             size_t block_size, int drop, ita_matrix **out);
/* Biased ACF per variable, output (max_lag+1)*variables. Constant variables give NaN. */
ita_status ita_autocorrelation(const double *x, size_t observations, size_t variables,
                               size_t max_lag, ita_matrix **out);
/* Mean Euclidean, cosine or correlation distances for row lags 1..max_lag.
   Output is max_lag*1; lags are counts of observations, not physical times. */
ita_status ita_lag_distances(const double *x, size_t observations, size_t variables,
                             size_t max_lag, ita_distance_method method, ita_matrix **out);
#ifdef __cplusplus
}
#endif
#endif
