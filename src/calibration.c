/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file calibration.c
   \brief Centred PLS1 regression by NIPALS, with original-unit predictions. */
#include "itauba/calibration.h"
#include "internal.h"

/* Destroy the calibration parameters and their container. */
void
ita_pls1_free (ita_pls1_result *fit)
{
  if (!fit) return;
  free (fit->mean);
  free (fit->coefficients);
  free (fit);
}

/* Divide before adding to avoid overflow and preserve an exactly constant column. The range also bounds mean round-off. */
static double
column_mean (const double *column, size_t n, size_t stride)
{
  double lo = column[0], hi = column[0];
  long double mean = 0;
  for (size_t i = 0; i < n; ++i) {
    double value = column[i * stride];
    lo = fmin (lo, value);
    hi = fmax (hi, value);
    mean += (long double)value / n;
  }
  return (double)fmaxl (lo, fminl (hi, mean));
}

/* Use one power of two for the entire centred block. This preserves relative predictor scales while bounding both blocks' products. */
static int
centre_block (const double *input, size_t n, size_t p, const double *means, int *exponent, double *centred)
{
  long double magnitude = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      magnitude = fmaxl (magnitude, fabsl ((long double)input[i * p + j] - means[j]));
  if (magnitude == 0) return 0;
  *exponent = ilogb ((double)fminl (magnitude, DBL_MAX));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      long double value = input[i * p + j], delta = value - means[j];
      centred[i * p + j] = (double)(isfinite (delta) ? scalbnl (delta, -*exponent) :
                                                      scalbnl (value, -*exponent) - scalbnl (means[j], -*exponent));
    }
  return 1;
}

/* Match the training prediction, even when explicit intercept evaluation would cancel a large common offset. */
static double
predict_row (const ita_pls1_result *fit, const double *x)
{
  long double response = fit->response_mean;
  for (size_t j = 0; j < fit->variables; ++j) if (fit->coefficients[j] != 0) {
    long double difference = (long double)x[j] - fit->mean[j], coefficient = fit->coefficients[j];
    response += isfinite (difference) ? difference * coefficient : x[j] * coefficient - fit->mean[j] * coefficient;
  }
  return fabsl (response) <= DBL_MAX ? (double)response : NAN;
}

/* Multiply X' by one vector, dividing before converting back to double. */
static void
cross_product (const double *x, const double *vector, size_t n, size_t p, double divisor, double *out)
{
  for (size_t j = 0; j < p; ++j) {
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += (long double)x[i * p + j] * vector[i];
    out[j] = (double)(sum / divisor);
  }
}

/* Apply scalar-response NIPALS, saving the weight and loadings for the original-variable regression.
   Geladi and Kowalski (1986), doi:10.1016/0003-2670(86)80028-9. */
static ita_status
component (double *x, double *y, size_t n, size_t p, double score_floor, double covariance_floor, double *score,
           double *weight, double *loading, double *response_loading)
{
  cross_product (x, y, n, p, 1, weight);
  double weight_norm = sqrt (ita_dot (weight, weight, p));
  if (!isfinite (weight_norm)) return ITA_NUMERIC;
  if (weight_norm <= covariance_floor) return ITA_RANK;
  for (size_t j = 0; j < p; ++j) weight[j] /= weight_norm;
  for (size_t i = 0; i < n; ++i) score[i] = ita_dot (x + i * p, weight, p);
  double score_norm2 = ita_dot (score, score, n);
  if (!isfinite (score_norm2)) return ITA_NUMERIC;
  if (sqrt (score_norm2) <= score_floor) return ITA_RANK;

  *response_loading = ita_dot (y, score, n) / score_norm2;
  cross_product (x, score, n, p, score_norm2, loading);
  for (size_t i = 0; i < n; ++i) {
    y[i] -= score[i] * *response_loading;
    for (size_t j = 0; j < p; ++j) x[i * p + j] -= score[i] * loading[j];
  }
  return ita_valid (x, n, p) && ita_valid (y, n, 1) ? ITA_OK : ITA_NUMERIC;
}

/* Fit exactly k latent components by sequential deflation. All input arrays remain borrowed and immutable. */
ita_status
ita_pls1 (const double *x, const double *y, size_t n, size_t p, size_t k, ita_pls1_result **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!x || !y || !k || k >= n || k > p) return ITA_INVALID;
  if (!ita_product (n, p, sizeof (double))) return ITA_OVERFLOW;
  if (!ita_valid (x, n, p) || !ita_valid (y, n, 1)) return ITA_INVALID;

  ita_status status = ITA_ALLOC;
  ita_pls1_result *fit = calloc (1, sizeof (*fit));
  if (!fit) return ITA_ALLOC;
  fit->mean = malloc (p * sizeof (double));
  fit->coefficients = calloc (p, sizeof (double));
  double *predictors = malloc (n * p * sizeof (double)), *response = malloc (n * sizeof (double));
  double *weights = malloc (k * p * sizeof (double)), *loadings = malloc (k * p * sizeof (double));
  double *score = malloc (n * sizeof (double)), *response_loadings = malloc (k * sizeof (double));
  if (!fit->mean || !fit->coefficients || !predictors || !response || !weights || !loadings || !score ||
      !response_loadings)
    goto done;

  fit->observations = n;
  fit->variables = p;
  fit->components = k;
  for (size_t j = 0; j < p; ++j) fit->mean[j] = column_mean (x + j, n, p);
  fit->response_mean = column_mean (y, n, 1);
  int x_exponent, y_exponent;
  status = ITA_RANK;
  if (!centre_block (x, n, p, fit->mean, &x_exponent, predictors) ||
      !centre_block (y, n, 1, &fit->response_mean, &y_exponent, response))
    goto done;

  /* Below these floors, deflation round-off is indistinguishable from another predictive direction. */
  double score_floor = 64 * DBL_EPSILON * sqrt (ita_dot (predictors, predictors, n * p));
  double covariance_floor = score_floor * sqrt (ita_dot (response, response, n));
  for (size_t a = 0; a < k; ++a) {
    status = component (predictors, response, n, p, score_floor, covariance_floor, score, weights + a * p,
                        loadings + a * p, response_loadings + a);
    if (status != ITA_OK) goto done;
  }

  /* Walk the deflations backwards. If beta predicts the residual block after this component, the preceding block predicts with
     beta + w*(q - p'*beta). This recovers the slopes without inverting the matrix of loading-weight products. */
  double *beta = fit->coefficients;
  for (size_t a = k; a-- > 0;) {
    double contribution = response_loadings[a] - ita_dot (loadings + a * p, beta, p);
    for (size_t j = 0; j < p; ++j) beta[j] += weights[a * p + j] * contribution;
  }
  long double intercept = fit->response_mean;
  status = ITA_NUMERIC;
  for (size_t j = 0; j < p; ++j) {
    double slope = scalbn (beta[j], y_exponent - x_exponent);
    if (!isfinite (slope) || (slope == 0 && beta[j] != 0)) goto done;
    beta[j] = slope;
    intercept -= (long double)fit->mean[j] * slope;
  }
  if (!isfinite (intercept) || fabsl (intercept) > DBL_MAX) goto done;
  fit->intercept = (double)intercept;
  long double rss = 0;
  for (size_t i = 0; i < n; ++i) {
    long double residual = (long double)y[i] - predict_row (fit, x + i * p);
    rss += residual * residual;
  }
  if (!isfinite (rss) || rss > DBL_MAX) goto done;
  fit->report = (ita_report){ITA_STOP_DIRECT, k, (double)rss};
  status = ITA_OK;

done:
  free (predictors);
  free (response);
  free (weights);
  free (loadings);
  free (score);
  free (response_loadings);
  if (status == ITA_OK) *out = fit;
  else ita_pls1_free (fit);
  return status;
}

/* Apply the training centring and slopes to each new observation. */
ita_status
ita_pls1_predict (const ita_pls1_result *fit, const double *x, size_t n, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!fit || !fit->components || !fit->variables || !fit->mean || !fit->coefficients || !x || !n) return ITA_INVALID;
  size_t p = fit->variables;
  if (!ita_product (n, p, sizeof (double))) return ITA_OVERFLOW;
  if (!ita_valid (x, n, p)) return ITA_INVALID;
  ita_matrix *predicted = NULL;
  ita_status status = ita_matrix_new (n, 1, &predicted);
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < n; ++i) {
    predicted->data[i] = predict_row (fit, x + i * p);
    if (!isfinite (predicted->data[i])) { ita_matrix_free (predicted); return ITA_NUMERIC; }
  }
  *out = predicted;
  return ITA_OK;
}
