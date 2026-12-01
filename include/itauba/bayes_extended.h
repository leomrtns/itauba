/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file bayes_extended.h
    \brief Gaussian reference uncertainty, acquisition hierarchy and Student-t observation errors.
 */
#ifndef ITAUBA_BAYES_EXTENDED_H
#define ITAUBA_BAYES_EXTENDED_H
#include "bayes.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  ita_bayes_options sampler;
  /* M~N(reference_mean, reference_variance); zero fixes M.
     S_g~N(M, group_variance); zero pools all group signals S_g=M.
     These signals are SIGNED Gaussians, not non-negative truncated Gaussians. */
  double reference_variance, group_variance;
  /* Positive fixed degrees of freedom enables Student-t errors, zero Gaussian.
     Noise variance from sampler is the Student-t scale squared, not its variance. */
  double student_df;
} ita_bayes_extended_options;

typedef struct {
  size_t observations, variables, components, groups, samples, chains, sweeps;
  /* Draws outermost [chain][sample], then A[n*k], S[groups*k*p], M[k*p],
     B[n*p] (NULL when disabled), scale squared[1], omega[n*p] (NULL Gaussian). */
  double *a, *group_signals, *global_signals, *baseline, *noise_variance, *precision;
  size_t *group_ids;
  double student_df;
} ita_bayes_extended_result;

ita_bayes_extended_options ita_bayes_extended_options_default(void);
/* X n*p row-major; group_ids n entries in [0,groups), all groups represented.
   group_ids may be NULL only for groups=1. reference_mean k*p is required.
   First fixed_count signal rows stay exactly at reference_mean in every group.
   fixed_a, if supplied, is a non-negative n*k matrix held exactly fixed;
   otherwise A has exponential priors with sampler.rate_a. sampler.rate_s is
   unused because signals have Gaussian priors in this distinct model.
   Other sampler controls and the proper index-baseline prior follow bayes.h.
   All uncertainties, including M and S_g, are retained as raw draws.
   ITA_OK reports completed sampling, not MCMC convergence. */
ita_status ita_bayes_extended_fit(const double *x, size_t n, size_t p, size_t k,
                                  const size_t *group_ids, size_t groups,
                                  const double *reference_mean, size_t fixed_count,
                                  const double *fixed_a, const ita_bayes_extended_options *options,
                                  ita_bayes_extended_result **out);
void ita_bayes_extended_result_free(ita_bayes_extended_result *result);

/* Same-design posterior reconstruction or replicated observations. Allocates
   [chains*samples*n][p], with every parameter draw propagated separately.
   add_noise=0 returns AS_g+B. add_noise=1 adds independent observation errors;
   Student-t errors draw NEW Gamma mixing precisions, not training precisions.
   A and baseline refer to existing observation rows; this is not prediction
   for new rows with unknown contributions or new acquisitions. */
ita_status ita_bayes_extended_predict(const ita_bayes_extended_result *posterior,
                                      int add_noise, uint64_t seed, ita_matrix **out);

#ifdef __cplusplus
}
#endif
#endif
