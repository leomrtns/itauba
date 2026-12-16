/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file signal.h
   \brief Transform, smooth and correct independent row signals.

   Rows contain separate signals with ordered samples in the columns. This header includes core.h.
   See docs/models.md to switch methods and docs/signals.md and docs/smoothing.md for method settings. */
#ifndef ITAUBA_SIGNAL_H
#define ITAUBA_SIGNAL_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pass finite, nonempty, row-major matrices. Inputs are borrowed and read-only.
   Release returned matrices with ita_matrix_free and other results with their named destructor. */
typedef enum {
  ITA_NORM_AREA,
  ITA_NORM_SUM,
  ITA_NORM_MEAN,
  ITA_NORM_VECTOR,
  ITA_NORM_RANGE,
  ITA_NORM_ZERO,
  ITA_NORM_ZSCORE
} ita_normalisation;

/*! \brief Normalise each signal into caller-owned output storage.
   x and out each have rows*cols entries in separate buffers. method AREA requires axis.
   Constant centred rows stay zero. A nonzero row whose signed values cancel returns ITA_NUMERIC.
   out may be partially written on error. */
ita_status ita_normalise_into (const double *x, size_t rows, size_t cols, ita_normalisation method, const double *axis,
                               double *out);

/*! \brief Allocate a normalised copy of each signal.
   x, rows, cols, method and axis follow ita_normalise_into. out receives a rows*cols matrix. Errors leave *out=NULL. */
ita_status ita_normalise (const double *x, size_t rows, size_t cols, ita_normalisation method, const double *axis,
                          ita_matrix **out);

/*! \brief Interpolate every row onto a new physical axis.
   x is rows*cols; axis has cols entries, new_axis has new_cols entries. Both axes must increase strictly, cols>=2 and new_cols>=1. New
   points must lie inside the original domain. out is rows*new_cols, released with ita_matrix_free; failures leave it NULL. */
ita_status ita_resample (const double *x, size_t rows, size_t cols, const double *axis, const double *new_axis,
                         size_t new_cols, ita_matrix **out);

/*! \brief Calculate adjacent unscaled sample differences.
   x is rows*cols with cols>=2. out owns rows*(cols-1) values x[j+1]-x[j] in amplitude units.
   Their coordinates are interval midpoints. Errors leave *out=NULL. */
ita_status ita_difference (const double *x, size_t rows, size_t cols, ita_matrix **out);

/*! \brief Smooth or differentiate signals with local polynomial fits.
   x is rows*cols; axis has cols strictly increasing uniformly spaced coordinates. window is odd, 3<=window<=cols; derivative<=order<window.
   out owns rows*cols values with amplitude/axis^derivative units. Boundary windows interpolate at the requested sample.
   Rank/invalid/numerical/allocation errors leave *out=NULL; release with ita_matrix_free. */
ita_status ita_savgol (const double *x, size_t rows, size_t cols, const double *axis, size_t window, size_t order,
                       size_t derivative, ita_matrix **out);
typedef enum {
  ITA_BASELINE_ASLS,
  ITA_BASELINE_POLYNOMIAL,
  ITA_BASELINE_RUBBERBAND,
  ITA_BASELINE_OPENING,
  ITA_BASELINE_ARPLS,
  ITA_BASELINE_AIRPLS
} ita_baseline_method;
typedef struct {
  ita_baseline_method method;
  double lambda;       /**< Positive index-curvature penalty for AsLS, arPLS and airPLS. */
  double asymmetry;    /**< AsLS positive-residual weight in (0,1); negative residuals use 1-p. */
  size_t order;        /**< Polynomial degree, less than cols; ignored by other methods. */
  size_t window;       /**< Odd opening width in samples, 3..cols; ignored by other methods. */
  ita_control control; /**< Method-specific stopping tolerances. See docs/signals.md. */
} ita_baseline_options;

/*! \brief Construct AsLS baseline options.
   Returns ASLS, lambda=1e5, asymmetry=.01, polynomial order=3, opening window=51 and control={100,0,1e-8}.
   See docs/signals.md for method-specific tolerances. */
ita_baseline_options ita_baseline_default (void);

/*! \brief Construct baseline options for the selected method.
   method is copied into the result. arPLS and airPLS use lambda=1e5 and control={50,0,1e-3}. Other methods
   use the values from ita_baseline_default. Set the opening window or polynomial order to suit short rows. */
ita_baseline_options ita_baseline_options_for (ita_baseline_method method);

/*! \brief Estimate an independently owned baseline for every row.
   x is rows*cols, cols>=3; axis has cols increasing coordinates or NULL for indices. options may be NULL for defaults. out owns rows*cols;
   optional reports has rows writable entries. ITA_CONVERGENCE/ITA_INCREASE retain final iterates. arPLS and airPLS also return
   ITA_CONVERGENCE with ITA_STOP_NUMERIC if a later reweighting makes a solve numerically unusable. Other errors leave *out=NULL.
   Destroy every non-NULL result with ita_matrix_free. */
ita_status ita_baseline (const double *x, size_t rows, size_t cols, const double *axis,
                         const ita_baseline_options *options, ita_matrix **out, ita_report *reports);

/*! \brief Subtract estimated baselines while preserving signed residuals.
   x, rows, cols, axis, options and reports follow ita_baseline. out contains the signed difference x-baseline.
   The same iterate retention rules apply. An unrepresentable difference discards the result. */
ita_status ita_baseline_correct (const double *x, size_t rows, size_t cols, const double *axis,
                                 const ita_baseline_options *options, ita_matrix **out, ita_report *reports);

/*! \brief Detect and interpolate narrow positive interior spikes.
   x is rows*cols; axis may be NULL for indices. Odd window is in [3,cols], 1<=max_width<window and finite threshold>0. out owns corrected
   rows*cols values; required mask receives rows*cols bytes marking repairs. Destroy out with ita_matrix_free and mask with ita_free. Both
   become NULL on failure. */
ita_status ita_despike (const double *x, size_t rows, size_t cols, const double *axis, size_t window, size_t max_width,
                        double threshold, ita_matrix **out, unsigned char **mask);

/*! \brief Subtract each variable's across-observation quantile.
   x is rows*cols and q is a probability in [0,1]. Quantiles interpolate sorted values, with q=0 selecting the minimum.
   out owns rows*cols signed residuals. Errors leave *out=NULL. */
ita_status ita_subtract_percentile (const double *x, size_t rows, size_t cols, double q, ita_matrix **out);

/*! \brief Remove a fitted additive polynomial and divide by reference amplitude.
   x is rows*cols. axis is increasing or NULL for indices. reference has cols entries or is NULL for the across-row mean.
   Require 0<=order<cols-1. out owns rows*cols corrected values. Errors leave *out=NULL.
   ITA_RANK detects confounding. ITA_NUMERIC indicates an unusable reference amplitude or unrepresentable result. */
ita_status ita_emsc (const double *x, size_t rows, size_t cols, const double *axis, const double *reference,
                     size_t order, ita_matrix **out);
typedef struct {
  ita_matrix *residual;   /**< Owned rows*cols residual, reconstructible with both effect vectors. */
  double *row_effects;    /**< rows additive effects. */
  double *column_effects; /**< cols additive effects, including overall level. */
  ita_report report;      /**< L1 residual objective; abs median movement / rel L1 improvement. */
} ita_polish;

/*! \brief Decompose a matrix into row effects, column effects and residuals.
   x is rows*cols; control may be NULL for general defaults. out owns the reconstructible ita_polish decomposition. abs_tol bounds removed
   medians; rel_tol bounds relative L1 residual improvement. ITA_CONVERGENCE/ITA_INCREASE retain a result; other errors leave NULL. Release
   with ita_polish_free. */
ita_status ita_median_polish (const double *x, size_t rows, size_t cols, const ita_control *control, ita_polish **out);

/*! \brief Destroy a median-polish decomposition.
   result may be NULL. Frees the residual matrix and both effect arrays; all borrowed views become invalid. */
void ita_polish_free (ita_polish *result);

/*! \brief Subtract explicitly supplied weighted neighbouring signals.
   x is rows*cols; neighbours is rows*k indices into x; weights is rows*k nonnegative finite values or NULL for equal weighting. Each row
   needs positive total weight. finite strength>=0 scales subtraction. out owns signed rows*cols residuals, or NULL on error; release with
   ita_matrix_free. */
ita_status ita_local_background (const double *x, size_t rows, size_t cols, const size_t *neighbours,
                                 const double *weights, size_t k, double strength, ita_matrix **out);

/*! \brief Find background neighbours in a general Euclidean coordinate space.
   x is rows*cols, coordinates is rows*dimensions and background has rows bytes (nonzero selects candidates). Require 1<=k<=marked rows,
   dimensions>0; weighted selects inverse-distance versus equal weights. strength follows ita_local_background. out owns rows*cols residuals
   or NULL on error; release with ita_matrix_free. Search includes self if marked and uses no image geometry. */
ita_status ita_local_background_coords (const double *x, size_t rows, size_t cols, const double *coordinates,
                                        size_t dimensions, const unsigned char *background, size_t k, int weighted,
                                        double strength, ita_matrix **out);

/* Smoothing operations. */
typedef struct {
  size_t neighbours;   /* 0: max(3, ceil(2*cols/3)), capped at cols */
  int robust;          /* non-zero: residual bisquare reweighting */
  ita_control control; /**< Pass bound; abs maximum fitted change, rel maximum change/previous scale. */
} ita_lowess_options;

/*! \brief Construct robust local-linear smoothing options.
   Returns automatic neighbour count, robust=1 and control={20,0,1e-6}. The bound includes the initial smoothing pass. */
ita_lowess_options ita_lowess_default (void);

/*! \brief Fit robust or ordinary LOWESS independently to each signal.
   x is rows*cols, cols>=2; axis supplies strictly increasing physical coordinates. options may be NULL. out owns rows*cols fitted values;
   reports, if supplied, has rows entries. ITA_CONVERGENCE retains the last output; rank/numerical/allocation/invalid errors leave NULL.
   Destroy with ita_matrix_free; the detailed tricube/bisquare rules are in docs/smoothing.md. */
ita_status ita_lowess (const double *x, size_t rows, size_t cols, const double *axis, const ita_lowess_options *options,
                       ita_matrix **out, ita_report *reports);
/* Owns the natural cubic spline fitted at the measured coordinates. */
typedef struct {
  size_t rows, cols;
  double *axis;               /**< cols owned physical coordinates. */
  double *fitted;             /**< rows*cols retained fitted values. */
  double *second_derivatives; /**< rows*cols physical second derivatives, zero at endpoints. */
  double *objective;          /* rows weighted RSS + lambda * integral(f''^2) */
} ita_spline;

/*! \brief Fit reusable natural cubic smoothing splines on physical knots.
   x is rows*cols, cols>=2; axis has increasing knots. weights has cols positive entries or NULL; finite lambda>=0 multiplies integrated
   squared curvature. out owns fitted knots, copied axis, derivatives and per-row objectives. Direct band solves have no iteration limit.
   Errors leave NULL; release with ita_spline_free. */
ita_status ita_spline_fit (const double *x, size_t rows, size_t cols, const double *axis, const double *weights,
                           double lambda, ita_spline **out);

/*! \brief Destroy a fitted spline and all retained arrays.
   spline may be NULL; otherwise it must be a library-created result. Evaluation views and pointers become invalid after this call. */
void ita_spline_free (ita_spline *spline);

/*! \brief Evaluate a retained spline or its physical derivatives.
   spline is a valid unmodified ita_spline_fit result. new_axis has new_cols>=1 strictly increasing points inside the fitted domain;
   derivative is 0..3. out owns spline->rows*new_cols values, with amplitude/axis^derivative units. Errors leave NULL; release with
   ita_matrix_free. */
ita_status ita_spline_evaluate (const ita_spline *spline, const double *new_axis, size_t new_cols, size_t derivative,
                                ita_matrix **out);

/*! \brief Allocate smoothed values at the original knot coordinates.
   x, rows, cols, axis, weights and lambda follow ita_spline_fit. out owns rows*cols fitted values only; the intermediate model is
   destroyed. For repeated evaluations, retain a model with ita_spline_fit instead. Errors leave NULL; release with ita_matrix_free. */
ita_status ita_spline_smooth (const double *x, size_t rows, size_t cols, const double *axis, const double *weights,
                              double lambda, ita_matrix **out);

/*! \brief Construct the dense exact natural-spline roughness matrix.
   axis has cols>=2 increasing knots. out owns cols*cols K such that f'Kf equals integrated squared spline curvature. K has a
   constant/linear null space and is not a proper prior by itself. Errors leave NULL; release with ita_matrix_free. Storage is quadratic,
   unlike the direct spline fitter. */
ita_status ita_spline_penalty (const double *axis, size_t cols, ita_matrix **out);

#ifdef __cplusplus
}
#endif
#endif
