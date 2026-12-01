/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#ifndef ITAUBA_SMOOTHING_H
#define ITAUBA_SMOOTHING_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  size_t neighbours; /* 0: max(3, ceil(2*cols/3)), capped at cols */
  int robust;        /* non-zero: residual bisquare reweighting */
  ita_control control;
} ita_lowess_options;
ita_lowess_options ita_lowess_default(void);
/* Row-major observations*variables, strictly increasing physical axis. Local
   linear tricube fits evaluated at the input coordinates. Output owns a copy.
   Robust max_iter counts total smoothing passes, including the first fit.
   Reports has rows entries when non-NULL. LIMIT retains the last output. */
ita_status ita_lowess(const double *x, size_t rows, size_t cols, const double *axis,
                      const ita_lowess_options *options, ita_matrix **out, ita_report *reports);
/* Natural cubic spline model. All arrays are independently owned. fitted and
   second_derivatives are rows*cols. second_derivatives vanish at endpoints. */
typedef struct {
  size_t rows, cols;
  double *axis, *fitted, *second_derivatives;
  double *objective; /* rows weighted RSS + lambda * integral(f''^2) */
} ita_spline;
/* Minimise sum_j weights_j*(x_ij-f_i(axis_j))^2 + lambda*integral(f_i''^2).
   weights is cols positive finite entries, NULL means all 1. lambda>=0,
   lambda=0 gives natural cubic interpolation. Banded direct Reinsch solve.
   Inputs finite, cols>=2. No iteration controls are required by this solver. */
ita_status ita_spline_fit(const double *x, size_t rows, size_t cols, const double *axis,
                          const double *weights, double lambda, ita_spline **out);
void ita_spline_free(ita_spline *spline);
/* Evaluate within the fitted domain. derivative is 0,1,2 or 3; units are
   amplitude/(axis units)^derivative. new_axis strictly increases, no extrapolation. */
ita_status ita_spline_evaluate(const ita_spline *spline, const double *new_axis,
                               size_t new_cols, size_t derivative, ita_matrix **out);
/* Convenient allocated transformation at the original coordinates. */
ita_status ita_spline_smooth(const double *x, size_t rows, size_t cols, const double *axis,
                             const double *weights, double lambda, ita_matrix **out);
/* Exact curvature matrix K: f'Kf = integral(natural_cubic(f)''^2).
   Rank cols-2; its constant/linear null space needs proper treatment in priors.
   Allocates cols*cols dense output, intended for modest Bayesian models. */
ita_status ita_spline_penalty(const double *axis, size_t cols, ita_matrix **out);
#ifdef __cplusplus
}
#endif
#endif
