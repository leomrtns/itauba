/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file kalman.h
   \brief Infer signed Gaussian states over ordered observation rows.

   Include this header alone for filtering, RTS smoothing and posterior paths; core.h supplies storage/status/RNG types. Rows are time steps
   and columns simultaneous measured variables. The caller specifies transition/observation matrices and noise; no Gibbs or unmixing header
   is needed. Outputs are independent and use the named destructors. See docs/kalman.md. */
#ifndef ITAUBA_KALMAN_H
#define ITAUBA_KALMAN_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

/*! Borrowed linear Gaussian model: z[0]~N(m0,P0), z[t]=F[t-1]z[t-1]+noise(Q), y[t]=H[t]z[t]+noise(R). All blocks are finite and row-major.
   Initial P0 and process Q may be positive semidefinite; measurement R must be positive definite. A stride is in doubles: zero reuses one
   block, otherwise it must be at least the block's entry count. F/Q have steps-1 blocks; H/R have steps blocks. Missing measurements are
   selected by the filter's explicit mask, not by NaNs in model matrices. The model and arrays need live only during filtering. */
typedef struct {
  size_t states;                                /**< Positive latent dimension d. */
  const double *transition;                     /**< F: d*d; may be NULL if steps=1. */
  const double *observation;                    /**< H: variables*d, including any reference-signal basis. */
  const double *process_covariance;             /**< Q: d*d; may be NULL if steps=1. */
  const double *measurement_covariance;         /**< R: variables*variables. */
  const double *initial_mean;                   /**< m0: d entries before the first observation. */
  const double *initial_covariance;             /**< P0: d*d entries before the first observation. */
  size_t transition_stride, observation_stride; /**< F/H block strides in doubles. */
  size_t process_stride, measurement_stride;    /**< Q/R block strides in doubles. */
} ita_kalman_model;

typedef struct {
  size_t steps, variables, states;
  double *predicted_mean, *predicted_covariance; /**< steps*states and steps*states*states, before y[t]. */
  double *filtered_mean, *filtered_covariance;   /**< Same shapes, conditioned through y[t]. */
  double *innovation;                            /**< steps*variables, missing coordinates are NaN. */
  double *innovation_covariance;                 /**< steps*variables*variables, missing pairs are NaN. */
  size_t *observed_count;                        /**< steps retained measurement counts. */
  double log_likelihood;                         /**< Sum of observed-coordinate Gaussian log densities. */
  /* Owned (steps-1)*states*states copy, used by smoothing and sampling. */
  double *transition;
  double *process_covariance;
} ita_kalman_result;

typedef struct {
  size_t steps, states;
  double *mean, *covariance; /**< Owned steps*states and steps*states*states posterior marginals. */
} ita_kalman_smooth_result;

/*! \brief Filter ordered multivariate observations with a supplied Gaussian state model.
   y is steps*variables; observed is NULL or an equally sized byte mask (0/1), with missing y ignored. model supplies dimensions, matrices,
   strides and initial distribution as described above. out owns predicted/filtered moments, innovations, transitions and log likelihood.
   All failures leave NULL; release with ita_kalman_result_free. No model parameters are estimated. */
ita_status ita_kalman_filter (const double *y, size_t steps, size_t variables, const unsigned char *observed,
                              const ita_kalman_model *model, ita_kalman_result **out);

/*! \brief Destroy a retained Kalman filter result.
   result may be NULL. Frees every moment, innovation, count and copied-model array. Smoothers/draws must have completed before destruction;
   they retain no view into a destroyed filter. */
void ita_kalman_result_free (ita_kalman_result *result);

/*! \brief Calculate RTS posterior marginal moments given all observations.
   filter is a valid unmodified ita_kalman_filter result. out owns steps*states means and steps*states*states covariances. No
   observation/model arrays need to remain alive. Numerical/allocation/invalid errors leave NULL; release with
   ita_kalman_smooth_result_free. Marginals alone do not specify independent trajectory draws. */
ita_status ita_kalman_smooth (const ita_kalman_result *filter, ita_kalman_smooth_result **out);

/*! \brief Destroy all RTS posterior marginal arrays.
   result may be NULL. It is independent of its original filter and can be destroyed before or after that filter. */
void ita_kalman_smooth_result_free (ita_kalman_smooth_result *result);

/*! \brief Sample complete correlated state trajectories by FFBS.
   filter is a valid unmodified filter result; draws>=1 and rng is required seeded writable state. out owns draws*(steps*states), one
   flattened time-major path per row. The RNG advances, including on partial numerical failure. Errors leave NULL; release with
   ita_matrix_free. Draws condition on supplied model parameters. */
ita_status ita_kalman_sample (const ita_kalman_result *filter, size_t draws, ita_rng *rng, ita_matrix **out);

#ifdef __cplusplus
}
#endif
#endif
