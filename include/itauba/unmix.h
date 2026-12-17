/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file unmix.h
   \brief Fit fixed reference signals or estimate factors by classical or ridge-regularised MCR-ALS.

   The mixture is X=A*S+residual. X is n*p, A is n*k and S is k*p. See docs/unmixing.md for constraints and stopping rules. */
#ifndef ITAUBA_UNMIX_H
#define ITAUBA_UNMIX_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ITA_UCLS = 0, ITA_NNLS, ITA_FCLS } ita_fit_method;
typedef struct {
  ita_matrix *a, *s, *residual; /**< Owned n*k contributions, k*p signals and n*p signed errors. */
  ita_report report;            /**< Total objective and completed outer iterations for MCR. */
  double *history;              /**< Initial total objective followed by complete outer updates. */
  size_t history_length;        /**< Number of stored objectives. */
  ita_report inner_report;      /**< Most recent nested MCR solve, or NONE for ita_fit. */
} ita_unmix_result;
typedef struct {
  int nonnegative;         /**< Nonzero requires nonnegative X/S; zero fits both factors signed. */
  int closure;             /**< Nonzero enforces simplex A during optimisation; needs nonnegative. */
  size_t fixed_count;      /**< Prefix count in [0,k] held exactly fixed. */
  const double *fixed;     /**< Borrowed fixed_count*p entries; required only when count>0. */
  const double *initial_s; /**< Borrowed k*p initial signals or NULL for seeded initialisation. */
  uint64_t seed;           /**< Local initialisation seed, used only without initial_s. */
  ita_control control;     /**< Outer limits on objective and relative improvement. */
  ita_control inner;       /**< Limits for each response in a constrained update. */
} ita_mcr_options;
typedef struct {
  ita_mcr_options mcr; /**< MCR options with tolerances applied to the penalised objective. */
  double lambda_a;     /**< Finite nonnegative weight on the squared Frobenius norm of all contributions. */
  double lambda_s;     /**< Finite nonnegative weight on the squared Frobenius norm of the free spectra. */
} ita_ridge_mcr_options;
typedef struct {
  ita_mcr_options mcr;           /**< MCR constraints, initialisation and controls. */
  double delta;                  /**< Positive finite Huber threshold in signal units. */
  const double *weights;         /**< Optional p finite nonnegative channel weights. */
  const unsigned char *observed; /**< Optional n*p inclusion mask. Nonzero includes a cell. */
} ita_huber_mcr_options;
typedef struct {
  ita_mcr_options mcr; /**< MCR controls. The coupled spectral solve counts inner sweeps. */
  double smoothness;   /**< Nonnegative second-difference penalty on free spectra. */
  double lambda_a;     /**< Nonnegative ridge weight on contributions. */
  double lambda_s;     /**< Nonnegative ridge weight on free spectra. */
} ita_smooth_mcr_options;

/*! \brief Fit contributions against an exact fixed reference matrix.
   x is n*p, s is k*p with full row rank and 1<=k<=p. method chooses UCLS, NNLS or true FCLS; control may be NULL. out owns A n*k, copied S,
   signed residuals and a report. ITA_CONVERGENCE retains the feasible final result; other errors leave NULL. Release with
   ita_unmix_result_free. */
ita_status ita_fit (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
                    const ita_control *control, ita_unmix_result **out);

/*! \brief Fit fixed references into caller-owned coefficient storage.
   x, n, p, s, k, method and control follow ita_fit. a has n*k writable entries disjoint from inputs; report is required. Both may hold
   partial work on failure. No result object is allocated, but solver workspaces are allocated internally. ITA_CONVERGENCE preserves final
   feasible coefficients and LIMIT. */
ita_status ita_fit_into (const double *x, size_t n, size_t p, const double *s, size_t k, ita_fit_method method,
                         const ita_control *control, double *a, ita_report *report);

/*! \brief Destroy fixed-fitting or MCR factors, residuals and history.
   result may be NULL. Frees the result and its nested storage. */
void ita_unmix_result_free (ita_unmix_result *result);

/*! \brief Construct bounded nonnegative MCR options.
   Returns nonnegative=1, closure=0, no fixed/initial references, seed=1, outer control={200,1e-16,1e-8}, inner control={1000,0,1e-12}.
   Input option arrays remain borrowed for the duration of ita_mcr. */
ita_mcr_options ita_mcr_options_default (void);

/*! \brief Alternate contribution and free-signal fits with optional fixed references.
   x is n*p and 1<=k<=min(n,p). options may be NULL. out owns A, S, signed residuals and RSS history. ITA_CONVERGENCE and an outer
   ITA_INCREASE retain diagnostic factors. Other errors leave out NULL. Release with ita_unmix_result_free. */
ita_status ita_mcr (const double *x, size_t n, size_t p, size_t k, const ita_mcr_options *options,
                    ita_unmix_result **out);

/*! \brief Construct ridge-regularised MCR options.
   Returns standard MCR controls and lambda_a=lambda_s=1e-3 for unit-scale data. */
ita_ridge_mcr_options ita_ridge_mcr_options_default (void);

/*! \brief Alternate ridge-regularised least-squares fits of contributions and free spectra.
   x, n, p, k and out follow ita_mcr. options may be NULL. Residuals use only the data misfit. Reports and history include the applicable
   squared-norm penalties. Two zero weights recover ita_mcr. */
ita_status ita_ridge_mcr (const double *x, size_t n, size_t p, size_t k, const ita_ridge_mcr_options *options,
                          ita_unmix_result **out);

/*! \brief Construct Huber MCR options.
   Returns standard MCR controls, delta=1 and no channel weights or mask. */
ita_huber_mcr_options ita_huber_mcr_options_default (void);

/*! \brief Fit contributions and spectra with weighted Huber loss.
   x is n*p and 1<=k<=p with at most n free spectra. Included cells must be finite and may be signed. options may be NULL. A zero weight or
   mask byte excludes a cell and gives NaN in its out residual. An omitted row has zero or uniform simplex contributions. An omitted channel
   keeps its initial spectrum ordinates. Partially observed subproblems require numerical rank. The report and history give the weighted
   Huber loss. Release retained results with ita_unmix_result_free. */
ita_status ita_huber_mcr (const double *x, size_t n, size_t p, size_t k, const ita_huber_mcr_options *options,
                          ita_unmix_result **out);

/*! \brief Construct smooth spectral MCR options.
   Returns standard MCR controls, smoothness=1 and lambda_a=lambda_s=1e-3. */
ita_smooth_mcr_options ita_smooth_mcr_options_default (void);

/*! \brief Fit a spectral mixture with a second-difference penalty on free spectra.
   x is n*p and may be signed. Require 1<=k<=p with at most n free spectra. options may be NULL. Channel coordinates are equally spaced
   indices. With positive smoothness and free spectra, both ridge weights must be positive to bound the factors' scales. out, reports and
   history follow ita_ridge_mcr. On their shared input domain, zero smoothness recovers ridge MCR. Release with ita_unmix_result_free. */
ita_status ita_smooth_mcr (const double *x, size_t n, size_t p, size_t k, const ita_smooth_mcr_options *options,
                           ita_unmix_result **out);

#ifdef __cplusplus
}
#endif
#endif
