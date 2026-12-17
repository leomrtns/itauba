/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file model.h
   \brief Discover and run Itauba's signal and model methods through one C interface.

   Inputs and method parameters are borrowed during one call. The result owns everything returned by the selected algorithm. Use the typed
   headers for operations on a fitted model, such as prediction, and for small static links. See docs/models.md. */
#ifndef ITAUBA_MODEL_H
#define ITAUBA_MODEL_H
#include "analysis.h"
#include "bayes.h"
#include "calibration.h"
#include "kalman.h"
#include "poisson.h"
#include "signal.h"
#include "unmix.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  ITA_MODEL_NORMALISE = 0,
  ITA_MODEL_RESAMPLE,
  ITA_MODEL_DIFFERENCE,
  ITA_MODEL_SAVGOL,
  ITA_MODEL_ASLS,
  ITA_MODEL_ARPLS,
  ITA_MODEL_AIRPLS,
  ITA_MODEL_POLYNOMIAL,
  ITA_MODEL_RUBBERBAND,
  ITA_MODEL_OPENING,
  ITA_MODEL_DESPIKE,
  ITA_MODEL_SUBTRACT_PERCENTILE,
  ITA_MODEL_EMSC,
  ITA_MODEL_MEDIAN_POLISH,
  ITA_MODEL_LOCAL_BACKGROUND,
  ITA_MODEL_LOCAL_BACKGROUND_COORDS,
  ITA_MODEL_LOWESS,
  ITA_MODEL_SPLINE,
  ITA_MODEL_PCA,
  ITA_MODEL_NFINDR,
  ITA_MODEL_ATGP,
  ITA_MODEL_PPI,
  ITA_MODEL_VCA,
  ITA_MODEL_FIPPI,
  ITA_MODEL_UCLS,
  ITA_MODEL_NNLS,
  ITA_MODEL_FCLS,
  ITA_MODEL_MCR,
  ITA_MODEL_RIDGE_MCR,
  ITA_MODEL_PLS1,
  ITA_MODEL_KALMAN,
  ITA_MODEL_BAYES,
  ITA_MODEL_BAYES_SMOOTH,
  ITA_MODEL_BAYES_EXTENDED,
  ITA_MODEL_HUBER_MCR,
  ITA_MODEL_SMOOTH_MCR,
  ITA_MODEL_POISSON_NMF,
  ITA_MODEL_STUDENT_T_FILTER
} ita_model_method;

typedef enum {
  ITA_MODEL_RESULT_MATRIX = 0,
  ITA_MODEL_RESULT_POLISH,
  ITA_MODEL_RESULT_SPLINE,
  ITA_MODEL_RESULT_PCA,
  ITA_MODEL_RESULT_EXTRACTION,
  ITA_MODEL_RESULT_UNMIX,
  ITA_MODEL_RESULT_PLS1,
  ITA_MODEL_RESULT_KALMAN,
  ITA_MODEL_RESULT_BAYES,
  ITA_MODEL_RESULT_BAYES_SMOOTH,
  ITA_MODEL_RESULT_BAYES_EXTENDED,
  ITA_MODEL_RESULT_STUDENT_T_FILTER
} ita_model_result_kind;

typedef struct {
  ita_model_method method;
  const char *name;           /**< Stable, lower-case selector name. */
  ita_model_result_kind kind; /**< Active result member on a retained result. */
  int available;              /**< Nonzero when built into the current library. */
} ita_model_info;

typedef struct {
  ita_model_method method;
  const double *x; /**< Borrowed row-major observations by variables. */
  size_t rows, cols;
  const double *axis; /**< Optional borrowed column coordinates, as required by the selected method. */
  size_t components;  /**< Factor count, extraction count (seed count for FIPPI), or PLS1 latent dimension. */
  struct {
    ita_normalisation normalise;
    struct {
      const double *axis;
      size_t cols;
    } resample;
    struct {
      size_t window, order, derivative;
    } savgol;
    struct {
      const ita_baseline_options *parameters;
      int estimate;
    } baseline; /**< Request method selects the baseline. */
    struct {
      size_t window, max_width;
      double threshold;
    } despike;
    double percentile; /**< Probability in [0,1]. */
    struct {
      const double *reference;
      size_t order;
    } emsc;
    const ita_control *median_polish;
    struct {
      const size_t *neighbours;
      const double *weights;
      const double *coordinates;
      const unsigned char *mask;
      size_t dimensions, k;
      int weighted;
      double strength;
    } background;
    const ita_lowess_options *lowess;
    struct {
      const double *weights;
      double lambda;
    } spline;
    const ita_control *pca;
    const ita_extract_options *extract;
    const ita_vca_options *vca;
    const ita_fippi_options *fippi;
    struct {
      const double *references;
      const ita_control *control;
    } fit;
    const ita_mcr_options *mcr;
    const ita_ridge_mcr_options *ridge_mcr;
    const double *pls1_response; /**< One labelled response per input row. */
    struct {
      const unsigned char *observed;
      const ita_kalman_model *model;
    } kalman;
    struct {
      const double *references, *initial_s;
      size_t fixed_count;
      const ita_bayes_options *parameters;
    } bayes;
    struct {
      const double *prior_mean;
      const ita_bayes_smooth_options *parameters;
    } bayes_smooth;
    struct {
      const size_t *group_ids;
      size_t groups;
      const double *reference_mean, *fixed_a;
      size_t fixed_count;
      const ita_bayes_extended_options *parameters;
    } bayes_extended;
  } options; /**< Only the fields used by the selected method are read. See docs/models.md for shapes. */
} ita_model_request;

/* Set the one member named by the request's method. The selected pointer may be NULL for defaults. */
typedef union {
  const ita_huber_mcr_options *huber_mcr;
  const ita_smooth_mcr_options *smooth_mcr;
  const ita_poisson_options *poisson_nmf;
  const ita_student_t_filter_options *student_t_filter;
} ita_model_parameters;

typedef struct {
  ita_model_method method;
  ita_model_result_kind kind;
  union {
    ita_matrix *matrix;
    ita_polish *polish;
    ita_spline *spline;
    ita_pca_result *pca;
    ita_extract_result *extraction;
    ita_unmix_result *unmix;
    ita_pls1_result *pls1;
    ita_kalman_result *kalman;
    ita_bayes_result *bayes;
    ita_bayes_smooth_result *bayes_smooth;
    ita_bayes_extended_result *bayes_extended;
    ita_student_t_filter_result *student_t_filter;
  } value;                             /**< Owned payload. Read the member corresponding to kind. */
  ita_report report;                   /**< PCA, extraction, polish, unmixing or PLS1 aggregate report. */
  ita_report *row_reports;             /**< Owned row reports for baseline and LOWESS, NULL otherwise. */
  size_t row_report_count;             /**< Number of available row reports. */
  unsigned char *mask;                 /**< Owned rows*cols despike mask, NULL otherwise. */
  ita_vca_diagnostics vca_diagnostics; /**< Additional diagnostics for VCA. */
} ita_model_result;

/*! \brief Return the number of model catalogue entries, including optional methods.
   Enumerate indices from zero to this count minus one. */
size_t ita_model_count (void);

/*! \brief Get a catalogue entry by index.
   index starts at zero. Returns a borrowed immutable entry or NULL when index is out of range. */
const ita_model_info *ita_model_get (size_t index);

/*! \brief Initialise a model request for the selected method.
   Supply x, rows, cols and any required axis, components and options before running method. Optional parameter pointers use the typed
   function defaults. Baselines return signed corrected rows unless options.baseline.estimate is nonzero. */
ita_model_request ita_model_request_default (ita_model_method method);

/*! \brief Run a signal or model method on borrowed input.
   request selects the method, matrix dimensions and borrowed options. out receives an independently owned result. ITA_INVALID includes
   unavailable methods. ITA_CONVERGENCE and ITA_INCREASE retain a result only when the typed method does. All other errors leave *out=NULL.
   Release each non-NULL result with ita_model_result_free. A Curupixa status handler installed on this thread receives the final
   status, including success. Check the returned status for the result of the call. */
ita_status ita_model_run (const ita_model_request *request, ita_model_result **out);

/*! \brief Run a model with optional method-specific parameters.
   The request supplies the observations and shape. Pass NULL for the defaults from ita_model_run, or set one member of parameters
   for Huber MCR, smooth MCR, Poisson NMF or Student-t filtering. Other methods take their options directly in the request.
   For Student-t filtering use request.options.kalman for the state model and observation mask. The parameters are borrowed.
   Status and ownership of out follow ita_model_run. */
ita_status ita_model_run_with_parameters (const ita_model_request *request, const ita_model_parameters *parameters,
                                          ita_model_result **out);

/*! \brief Release a common model result and all its owned arrays and diagnostics.
   result may be NULL. All nested pointers are borrowed from this result and become invalid on destruction. */
void ita_model_result_free (ita_model_result *result);

#ifdef __cplusplus
}
#endif
#endif
