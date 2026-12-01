/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file unmix.h
    \brief Fit fixed reference signals or estimate factors by MCR-ALS.

    Include this header alone for UCLS, NNLS, FCLS and deterministic MCR; core.h
    provides its matrix/status types. X is n*p, A is n*k and S is k*p, all
    row-major: X=A*S+residual. Add analysis.h only to obtain references by
    extraction; add bayes.h only when posterior sampling is actually needed.
    Solver limits can return owned results. See docs/unmixing.md.
 */
#ifndef ITAUBA_UNMIX_H
#define ITAUBA_UNMIX_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ITA_UCLS = 0, ITA_NNLS, ITA_FCLS } ita_fit_method;
typedef struct {
  ita_matrix *a, *s, *residual; /**< Owned n*k contributions, k*p signals and n*p signed errors. */
  ita_report report;            /**< Total RSS and completed outer iterations for MCR. */
  double *history;              /**< Initial total RSS followed by complete outer updates. */
  size_t history_length;        /**< Number of valid entries, not reserved capacity. */
  /* Most recent nested solve; MCR's main report always counts completed outer
     iterations. NONE for a direct ita_fit result. */
  ita_report inner_report;
} ita_unmix_result;
typedef struct {
  int nonnegative;     /**< Nonzero requires nonnegative X/S; zero fits both factors signed. */
  int closure;         /**< Nonzero enforces simplex A during optimisation; needs nonnegative. */
  size_t fixed_count;  /**< Prefix count in [0,k] held exactly fixed. */
  const double *fixed; /**< Borrowed fixed_count*p entries; required only when count>0. */
  const double *initial_s; /**< Borrowed k*p initial signals or NULL for seeded initialisation. */
  uint64_t seed;           /**< Local initialisation seed, used only without initial_s. */
  ita_control control; /**< Outer total-RSS threshold and relative nonnegative RSS improvement. */
  ita_control inner;   /**< Per-response constrained solves: RSS and relative RSS improvement. */
} ita_mcr_options;

/*! \brief Fit contributions against an exact fixed reference matrix.
    x is n*p, s is k*p with full row rank and 1<=k<=p. method chooses UCLS, NNLS or true FCLS;
   control may be NULL. out owns A n*k, copied S, signed residuals and a report. ITA_CONVERGENCE
   retains the feasible final result; other errors leave NULL. Release with ita_unmix_result_free.
 */
ita_status ita_fit (const double *x, size_t n, size_t p, const double *s, size_t k,
                    ita_fit_method method, const ita_control *control, ita_unmix_result **out);

/*! \brief Fit fixed references into caller-owned coefficient storage.
    x, n, p, s, k, method and control follow ita_fit. a has n*k writable entries disjoint from
   inputs; report is required. Both may hold partial work on failure. No result object is allocated,
   but solver workspaces are allocated internally. ITA_CONVERGENCE preserves final feasible
   coefficients and LIMIT.
 */
ita_status ita_fit_into (const double *x, size_t n, size_t p, const double *s, size_t k,
                         ita_fit_method method, const ita_control *control, double *a,
                         ita_report *report);

/*! \brief Destroy fixed-fitting or MCR factors, residuals and history.
    result may be NULL. Nested matrices and history are freed together; do not destroy nested fields
   separately or pass a stack result.
 */
void ita_unmix_result_free (ita_unmix_result *result);

/*! \brief Construct bounded nonnegative MCR options.
    Returns nonnegative=1, closure=0, no fixed/initial references, seed=1, outer
   control={200,1e-16,1e-8}, inner control={1000,0,1e-12}. Input option arrays remain borrowed for
   the duration of ita_mcr.
 */
ita_mcr_options ita_mcr_options_default (void);

/*! \brief Alternate contribution and free-signal fits with optional fixed references.
    x is n*p, 1<=k<=min(n,p); options may be NULL. See ita_mcr_options for
   fixed_count/fixed/initial_s shapes and constraints. out owns A n*k, S k*p, signed residuals and
   RSS history. ITA_CONVERGENCE/ITA_INCREASE retain diagnostic factors;
   rank/numerical/invalid/allocation errors leave NULL. Release with ita_unmix_result_free; local
   convergence does not establish uniqueness.
 */
ita_status ita_mcr (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *options,
                    ita_unmix_result **out);

#ifdef __cplusplus
}
#endif
#endif
