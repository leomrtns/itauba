/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file bayes.h
    \brief Posterior sampling for non-negative fitting and factorisation with optional smooth signed baselines.
 */
#ifndef ITAUBA_BAYES_H
#define ITAUBA_BAYES_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t warmup, samples, thin, chains;
  uint64_t seed;
  double rate_a, rate_s;
  double noise_shape, noise_scale;
  /* Positive fixes noise variance; zero samples it from its inverse-gamma posterior. */
  double fixed_variance;
  /* Positive lambda enables B~N(0,Q^-1), Q=lambda*D2'D2+ridge*I.
     D2 uses channel indices. ridge must then be strictly positive. */
  double baseline_lambda, baseline_ridge;
} ita_bayes_options;

typedef struct {
  size_t observations, variables, components, samples, chains, sweeps;
  /* Contiguous row-major arrays, outer dimensions [chain][retained sample].
     A has n*k, S k*p, B n*p entries per draw. B is NULL when disabled.
     Every draw, including fixed reference signals, is independently retained. */
  double *a, *s, *baseline, *noise_variance;
} ita_bayes_result;

typedef struct {
  double mean, standard_deviation, split_rhat, effective_sample_size, monte_carlo_se;
  size_t used_samples;
} ita_chain_diagnostic;

ita_bayes_options ita_bayes_options_default(void);
/* X n*p, fixed references fixed_count*p occupy the first rows of S exactly.
   fixed_count=k fits fixed references; fixed_count=0 estimates all signals.
   initial_s, if non-NULL, has k*p entries and initialises only free rows.
   Inputs are copied. A,S are non-negative; X and B may be signed. There is no
   closure constraint. Return all raw draws for model-dependent uncertainty;
   free factors require identifiability analysis before component summaries.
   Success means the requested sweeps completed, not that MCMC converged. */
ita_status ita_bayes_fit(const double *x, size_t n, size_t p, size_t k,
                         const double *references, size_t fixed_count,
                         const double *initial_s, const ita_bayes_options *options,
                         ita_bayes_result **out);
void ita_bayes_result_free(ita_bayes_result *result);

/* Diagnose ONE scalar parameter: values[chain*samples+sample]. At least two
   original chains and four draws per chain are required. Splits discard the
   middle draw of odd-length chains. Ordinary (not rank-normalised) split Rhat
   and initial-positive/monotone-pair ESS (up to 1023 lags) are heuristic mixing
   diagnostics. The lag cap can overestimate ESS for very slowly mixing chains.
   A constant sequence returns ITA_NUMERIC: Rhat/ESS cannot be estimated.
   Fixed parameters should not be diagnosed. */
ita_status ita_bayes_diagnose(const double *values, size_t chains, size_t samples,
                             ita_chain_diagnostic *out);

#ifdef __cplusplus
}
#endif
#endif
