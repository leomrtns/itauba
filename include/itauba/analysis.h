/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file analysis.h
    \brief Summarise matrices, fit PCA and select observed components.

    Include this header alone for integration/distances/entropy, PCA, all five
    observed-component selectors, and ordered-row summaries. core.h is automatic.
    Rows are observations; integration traverses columns, temporal summaries
    traverse rows. This declares no fitting or Bayesian API. Add unmix.h when
    selected rows are to be used as reference signals. See docs/analysis.md
    and docs/extraction.md; extraction does not establish physical purity.
 */
#ifndef ITAUBA_ANALYSIS_H
#define ITAUBA_ANALYSIS_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t observations, variables, components;
  double *mean;            /**< variables training column means. */
  double *singular_values; /**< components singular values, non-increasing. */
  double *scores;          /**< observations*components, U*diag(s). */
  double *loadings;        /**< components*variables, retained rows of V'. */
  double *variance_ratio;  /**< components squared-singular-value ratios over the full spectrum. */
} ita_pca_result;

/*! \brief Fit a centred thin PCA decomposition of an observation matrix.
    x is observations*variables and 1<=components<=min(observations,variables). control may be NULL
   for SVD defaults {100,0,8*DBL_EPSILON}; optional report describes column-correlation convergence,
   not RSS. out owns the decomposition. Rank deficiency is valid, but exhausted SVD returns
   ITA_CONVERGENCE with NULL output. Release with ita_pca_free.
 */
ita_status ita_pca (const double *x, size_t observations, size_t variables, size_t components,
                    const ita_control *control, ita_pca_result **out, ita_report *report);

/*! \brief Destroy a fitted PCA decomposition and its arrays.
    result may be NULL. Scores, loadings, mean, singular values and variance ratios are freed
   together; borrowed views become invalid.
 */
void ita_pca_free (ita_pca_result *result);

/*! \brief Project new observations using an existing PCA fit.
    fit is a valid unmodified ita_pca result; x has observations*fit->variables finite entries. out
   owns observations*fit->components scores. The training mean is subtracted and no decomposition is
   repeated. Errors leave NULL; release with ita_matrix_free.
 */
ita_status ita_pca_transform (const ita_pca_result *fit, const double *x, size_t observations,
                              ita_matrix **out);

/*! \brief Reconstruct observations from PCA scores and the training mean.
    fit is a valid unmodified PCA result. scores has observations*fit->components entries; NULL
   selects training scores and requires observations=fit->observations. out owns
   observations*fit->variables values. Errors leave NULL; release with ita_matrix_free. Discarded
   components are not implicitly physical background.
 */
ita_status ita_pca_reconstruct (const ita_pca_result *fit, const double *scores,
                                size_t observations, ita_matrix **out);

typedef enum { ITA_NFINDR = 0, ITA_ATGP, ITA_PPI } ita_extract_method;
typedef struct {
  size_t starts;       /**< Positive N-FINDR local-search starts. */
  size_t projections;  /**< Positive number of PPI random directions. */
  uint64_t seed;       /**< Local initialisation/projection seed; ignored by ATGP. */
  ita_control control; /**< N-FINDR sweep bound; abs=log-volume gain, rel=fractional volume gain. */
  ita_control
      svd_control; /**< Inner decomposition sweep bound and dimensionless column correlation. */
} ita_extract_options;
typedef struct {
  ita_matrix
      *signals;    /**< Owned selected observed rows; FIPPI can return more than its seed count. */
  size_t *indices; /**< signals->rows original zero-based observation indices. */
  size_t *counts;  /**< observations extreme counts for PPI/FIPPI, NULL otherwise. */
  ita_report report; /**< Method-specific count/objective: see docs/analysis.md or extraction.md. */
} ita_extract_result;

/*! \brief Construct N-FINDR/PPI extraction options.
    Returns starts=4, projections=1000, seed=0, exchange control={100,0,1e-12}, and SVD
   control={100,0,8*DBL_EPSILON}. ATGP is deterministic; extraction and SVD limits have different
   meanings.
 */
ita_extract_options ita_extract_options_default (void);

/*! \brief Select distinct observed rows using N-FINDR, ATGP or PPI.
    x is observations*variables; method chooses ITA_NFINDR, ITA_ATGP or ITA_PPI.
    Require components<=observations; ATGP also components<=variables
   and N-FINDR components<=variables+1. options may be NULL. out owns selected signals/indices and
   optional PPI counts. Only N-FINDR exchange-limit ITA_CONVERGENCE retains a result; an SVD limit
   leaves NULL. Other failures leave NULL; release with ita_extract_free.
 */
ita_status ita_extract (const double *x, size_t observations, size_t variables, size_t components,
                        ita_extract_method method, const ita_extract_options *options,
                        ita_extract_result **out);

/*! \brief Destroy an observed-component extraction result.
    result may be NULL. Frees copied signals, original-row indices and optional counts. This also
   destroys VCA and FIPPI results; their candidate counts can differ.
 */
void ita_extract_free (ita_extract_result *result);

/*! \brief Integrate each piecewise-linear signal over physical coordinates.
    axis has variables>=2 increasing knots; x is observations*variables. Finite lower<upper must lie
   in the measured domain. subtract_line removes the line through interpolated endpoints when
   nonzero. out owns observations*1 integrals in amplitude*axis units; errors leave NULL. Release
   with ita_matrix_free.
 */
ita_status ita_band_integral (const double *axis, const double *x, size_t observations,
                              size_t variables, double lower, double upper, int subtract_line,
                              ita_matrix **out);
typedef enum {
  ITA_DISTANCE_EUCLIDEAN = 0,
  ITA_DISTANCE_SAM,
  ITA_DISTANCE_COSINE,
  ITA_DISTANCE_CORRELATION,
  ITA_DISTANCE_SID
} ita_distance_method;

/*! \brief Compare two finite vectors with an explicit distance definition.
    first and second each have size>0 entries; method selects Euclidean, SAM (radians), cosine,
   correlation or SID. out is a required writable scalar, valid only on success. Zero norms/constant
   correlations/invalid SID domains return ITA_INVALID; SID may validly return +infinity for
   disjoint support. No allocations are retained.
 */
ita_status ita_distance (const double *first, const double *second, size_t size,
                         ita_distance_method method, double *out);

/*! \brief Calculate Shannon entropy of each normalised nonnegative row.
    x is observations*components with no negative entries. out owns observations*1 entropy in nats;
   zero-total rows intentionally give NaN. Other invalid/numerical/allocation failures leave NULL.
   This measures composition, not posterior uncertainty. Release with ita_matrix_free.
 */
ita_status ita_entropy (const double *x, size_t observations, size_t components, ita_matrix **out);

/*! \brief Average consecutive ordered observation rows.
    x is observations*variables, 1<=block_size<=observations. drop!=0 discards an incomplete last
   block; otherwise reject it. out owns floor(observations/block_size)*variables entries. Errors
   leave NULL; release with ita_matrix_free. Time is row order and no missing time points are
   inferred.
 */
ita_status ita_block_average (const double *x, size_t observations, size_t variables,
                              size_t block_size, int drop, ita_matrix **out);

/*! \brief Calculate the biased ACF of each variable over observation rows.
    x is observations*variables and max_lag<observations (zero is allowed). out owns
   (max_lag+1)*variables entries; lag zero is one for nonconstant variables and constant variables
   yield NaN. Errors leave NULL; release with ita_matrix_free. Direct work is proportional to
   observations*variables*max_lag.
 */
ita_status ita_autocorrelation (const double *x, size_t observations, size_t variables,
                                size_t max_lag, ita_matrix **out);

/*! \brief Average distances between rows separated by each requested lag.
    x is observations*variables, 1<=max_lag<observations; method is Euclidean, cosine or
   correlation. out owns max_lag*1 entries for lags 1..max_lag. Undefined constituent distances fail
   the call with NULL output rather than discarding pairs. Release success with ita_matrix_free.
 */
ita_status ita_lag_distances (const double *x, size_t observations, size_t variables,
                              size_t max_lag, ita_distance_method method, ita_matrix **out);

/* Extraction operations. */
typedef enum { ITA_VCA_AUTO = 0, ITA_VCA_LOW_SNR, ITA_VCA_HIGH_SNR } ita_vca_branch;
typedef struct {
  uint64_t seed;         /**< Local orthogonal-search direction seed. */
  ita_vca_branch branch; /**< AUTO estimates SNR; explicit LOW/HIGH allows sensitivity analysis. */
  ita_control svd_control; /**< Inner SVD sweeps and dimensionless column-correlation tolerances. */
} ita_vca_options;
typedef struct {
  double snr_db, threshold_db; /**< Estimated and branch-threshold SNR in dB; can be infinite. */
  ita_vca_branch branch;       /**< Branch actually used; AUTO until a branch is determined. */
  ita_report svd_report; /**< Most recent decomposition; not the vertex-selection objective. */
} ita_vca_diagnostics;

/*! \brief Construct reproducible vertex-component-analysis options.
    Returns seed=0, branch=AUTO and SVD control={100,0,8*DBL_EPSILON}. AUTO estimates an SNR;
   explicit branches permit sensitivity checks.
 */
ita_vca_options ita_vca_options_default (void);

/*! \brief Select observed vertices with the documented VCA projection branches.
    x is n*p; 1<=k<=min(n,p). options may be NULL, diagnostics may be NULL. out owns k copied rows
   and indices, released with ita_extract_free. Rank, projective-pole or SVD errors leave NULL,
   including ITA_CONVERGENCE. diagnostics reports SNR, branch and the last SVD when available;
   purity is not guaranteed.
 */
ita_status ita_vca (const double *x, size_t n, size_t p, size_t k, const ita_vca_options *options,
                    ita_extract_result **out, ita_vca_diagnostics *diagnostics);

typedef struct {
  ita_control
      control; /**< Whole skewer sweeps; abs=added count, rel=added/previous candidate count. */
} ita_fippi_options;

/*! \brief Construct deterministic iterative-purity options.
    Returns control={1000,0,0}. The finite bound counts skewer-set sweeps; zero tolerances stop only
   at a fixed candidate set or the limit.
 */
ita_fippi_options ita_fippi_options_default (void);

/*! \brief Grow an observed candidate set with iterative deterministic skewers.
    x is n*p and 1<=initial_components<=min(n,p); options may be NULL. initial_components seeds ATGP
   and is not a final-count promise. out owns signals->rows candidates, n counts and indices;
   release with ita_extract_free. ITA_CONVERGENCE retains the current set; other failures leave
   NULL. Tolerances count added candidates/fractions, not RSS.
 */
ita_status ita_fippi (const double *x, size_t n, size_t p, size_t initial_components,
                      const ita_fippi_options *options, ita_extract_result **out);

#ifdef __cplusplus
}
#endif
#endif
