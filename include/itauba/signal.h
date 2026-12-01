/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#ifndef ITAUBA_SIGNAL_H
#define ITAUBA_SIGNAL_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All matrices are observations*variables, row-major, finite and non-empty.
   Inputs are borrowed and read-only. Successful allocated outputs are independent
   and destroyed with ita_matrix_free. Output-storage calls require no overlap. */
typedef enum { ITA_NORM_AREA, ITA_NORM_SUM, ITA_NORM_MEAN, ITA_NORM_VECTOR,
               ITA_NORM_RANGE, ITA_NORM_ZERO, ITA_NORM_ZSCORE } ita_normalisation;
ita_status ita_normalise_into(const double *x, size_t rows, size_t cols,
                             ita_normalisation method, const double *axis, double *out);
ita_status ita_normalise(const double *x, size_t rows, size_t cols,
                        ita_normalisation method, const double *axis, ita_matrix **out);
/* Axes strictly increase. Resampling never extrapolates. */
ita_status ita_resample(const double *x, size_t rows, size_t cols, const double *axis,
                       const double *new_axis, size_t new_cols, ita_matrix **out);
/* Adjacent differences, no division by spacing; output rows*(cols-1). */
ita_status ita_difference(const double *x, size_t rows, size_t cols, ita_matrix **out);
/* Odd window >=3; 0<=derivative<=order<window. Uniform physical axis required.
   Boundary windows use polynomial interpolation rather than padding. */
ita_status ita_savgol(const double *x, size_t rows, size_t cols, const double *axis,
                     size_t window, size_t order, size_t derivative, ita_matrix **out);
typedef enum { ITA_BASELINE_ASLS, ITA_BASELINE_POLYNOMIAL,
               ITA_BASELINE_RUBBERBAND, ITA_BASELINE_OPENING } ita_baseline_method;
typedef struct {
  ita_baseline_method method;
  double lambda, asymmetry;
  size_t order, window;
  ita_control control;
} ita_baseline_options;
ita_baseline_options ita_baseline_default(void);
/* reports, when non-NULL, has rows entries. AsLS penalises second differences
   on sample indices, even when a physical axis is supplied. Other methods use
   physical axis (NULL means indices). LIMIT retains the final allocated iterate
   and returns ITA_CONVERGENCE. Direct methods report DIRECT. */
ita_status ita_baseline(const double *x, size_t rows, size_t cols, const double *axis,
                        const ita_baseline_options *options, ita_matrix **out, ita_report *reports);
ita_status ita_baseline_correct(const double *x, size_t rows, size_t cols, const double *axis,
                                const ita_baseline_options *options, ita_matrix **out, ita_report *reports);
/* Narrow positive spikes only. Mask has rows*cols bytes, 1 for repaired samples;
   release with ita_free. Endpoint candidates and broad runs remain unchanged. */
ita_status ita_despike(const double *x, size_t rows, size_t cols, const double *axis,
                       size_t window, size_t max_width, double threshold,
                       ita_matrix **out, unsigned char **mask);
/* q in [0,1], linear order-statistic interpolation across observations at each
   variable. q=0 subtracts the minimum. Signed residuals are retained. */
ita_status ita_subtract_percentile(const double *x, size_t rows, size_t cols,
                                  double q, ita_matrix **out);
/* reference has cols entries; NULL uses the across-observation mean. Polynomial
   background is fitted on an axis scaled to [-1,1], using pivoted QR. */
ita_status ita_emsc(const double *x, size_t rows, size_t cols, const double *axis,
                    const double *reference, size_t order, ita_matrix **out);
typedef struct { ita_matrix *residual; double *row_effects, *column_effects; ita_report report; } ita_polish;
/* X_ij = row_effects_i + column_effects_j + residual_ij. Overall level is
   included in the effects. LIMIT returns the reconstructible last result. */
ita_status ita_median_polish(const double *x, size_t rows, size_t cols,
                            const ita_control *control, ita_polish **out);
void ita_polish_free(ita_polish *result);
/* neighbours has rows*k indices into x; weights has rows*k non-negative values,
   normalised per row internally. NULL means equal weights. */
ita_status ita_local_background(const double *x, size_t rows, size_t cols,
                                const size_t *neighbours, const double *weights,
                                size_t k, double strength, ita_matrix **out);
/* coordinates has rows*dimensions entries. Background mask has rows bytes.
   Select k nearest marked observations; inverse-distance or equal weighting.
   Coincident neighbours share all weight. Dimensions may represent time or any
   Euclidean coordinate space. Brute-force search O(rows^2*dimensions). */
ita_status ita_local_background_coords(const double *x, size_t rows, size_t cols,
                                       const double *coordinates, size_t dimensions,
                                       const unsigned char *background, size_t k,
                                       int weighted, double strength, ita_matrix **out);
#ifdef __cplusplus
}
#endif
#endif
