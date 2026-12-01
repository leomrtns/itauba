/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#ifndef ITAUBA_KALMAN_H
#define ITAUBA_KALMAN_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t states;
  const double *transition, *observation;
  const double *process_covariance, *measurement_covariance;
  const double *initial_mean, *initial_covariance;
  size_t transition_stride, observation_stride;
  size_t process_stride, measurement_stride;
} ita_kalman_model;

typedef struct {
  size_t steps, variables, states;
  double *predicted_mean, *predicted_covariance;
  double *filtered_mean, *filtered_covariance;
  double *innovation, *innovation_covariance;
  size_t *observed_count;
  double log_likelihood;
  /* Owned (steps-1)*states*states copy, used by smoothing and sampling. */
  double *transition;
  double *process_covariance;
} ita_kalman_result;

typedef struct {
  size_t steps, states;
  double *mean, *covariance;
} ita_kalman_smooth_result;

/* Linear Gaussian state model: z0~N(initial_mean,initial_covariance),
   z_t=F_(t-1) z_(t-1)+noise(Q_(t-1)), y_t=H_t z_t+noise(R_t).
   All matrices are row-major. Observations y are steps*variables; mean arrays
   are steps*states, covariance arrays steps*states*states. F/Q are states²,
   H variables*states, R variables². Strides are measured in doubles: 0 means
   constant; otherwise stride>=one matrix's element count. F/Q need steps-1
   blocks and may be NULL when steps=1. H/R need steps blocks.
   observed is an optional uint8-compatible mask, steps*variables, entries 0/1.
   Unobserved y entries are ignored and may be NaN. NULL means fully observed.
   Q and initial covariance may be positive semidefinite; R must be positive
   definite. All model arrays are read-only and outputs own independent copies.
   Missing innovation entries and covariance pairs are NaN. NULL-safe destroy.
   Failures leave *out=NULL. This is Gaussian signed inference, without closure
   or non-negative constraints. Known matrices/hyperparameters are not inferred. */
ita_status ita_kalman_filter(const double *y, size_t steps, size_t variables,
                             const unsigned char *observed,
                             const ita_kalman_model *model, ita_kalman_result **out);
void ita_kalman_result_free(ita_kalman_result *result);

/* Rauch-Tung-Striebel posterior marginal means/covariances given all rows.
   Singular predicted covariance is handled by a symmetric PSD pseudoinverse.
   The filter result need not retain the model or original observation arrays. */
ita_status ita_kalman_smooth(const ita_kalman_result *filter,
                             ita_kalman_smooth_result **out);
void ita_kalman_smooth_result_free(ita_kalman_smooth_result *result);

/* Forward-filter backward-sampling of complete correlated posterior paths.
   Each returned matrix row contains one flattened time-major steps*states draw.
   Local rng is advanced; reset its seed to reproduce paths. draws>=1.
   Draws condition on supplied fixed model matrices, not their uncertainty. */
ita_status ita_kalman_sample(const ita_kalman_result *filter, size_t draws,
                             ita_rng *rng, ita_matrix **out);

#ifdef __cplusplus
}
#endif
#endif
