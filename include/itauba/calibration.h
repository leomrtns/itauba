/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file calibration.h
   \brief Supervised calibration for a single quantitative response.

   Spectra are observation-by-variable arrays. The caller supplies the measured calibration response for each training observation. */
#ifndef ITAUBA_CALIBRATION_H
#define ITAUBA_CALIBRATION_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t observations, variables, components;
  double *mean;            /**< Owned training predictor means, one per variable. */
  double *coefficients;    /**< Owned regression slopes in the original units, one per variable. */
  double response_mean;    /**< Training response mean, also the prediction at the training predictor means. */
  double intercept;        /**< Prediction at the all-zero predictor vector. */
  ita_report report;       /**< Direct extraction reason, component count and training residual sum of squares. */
} ita_pls1_result;

/*! \brief Fit a centred partial least squares regression for one response.
   x has observations*variables finite values and y has observations finite labels. Require 1<=components<=min(observations-1,variables).
   NIPALS extracts exactly that many components with no per-column scaling. A constant response or exhausted predictor-response
   covariance returns ITA_RANK. Numerical, allocation and other failures leave out NULL. Release success with ita_pls1_free. */
ita_status ita_pls1 (const double *x, const double *y, size_t observations, size_t variables, size_t components,
                     ita_pls1_result **out);

/*! \brief Predict a quantitative response from a fitted PLS1 calibration.
   fit is a valid unmodified calibration result and x has observations*fit->variables finite entries in training variable order. out
   owns observations*1 predicted values. Errors leave NULL. Release success with ita_matrix_free. */
ita_status ita_pls1_predict (const ita_pls1_result *fit, const double *x, size_t observations, ita_matrix **out);

/*! \brief Destroy a fitted PLS1 calibration and its arrays.
   fit may be NULL. The training means and slopes are freed together with the struct. */
void ita_pls1_free (ita_pls1_result *fit);

#ifdef __cplusplus
}
#endif
#endif
