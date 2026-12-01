/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file bayes_smoothing.h
    \brief Proper Gaussian or asymmetric two-piece-normal baseline posterior sampling. */
#ifndef ITAUBA_BAYES_SMOOTHING_H
#define ITAUBA_BAYES_SMOOTHING_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { ITA_PRIOR_INDEX_SECOND=0, ITA_PRIOR_CUBIC_SPLINE } ita_smooth_prior;
typedef struct {
  ita_smooth_prior penalty;
  double lambda, ridge, variance, asymmetry;
  size_t warmup, samples, thin, chains;
  uint64_t seed;
} ita_bayes_smooth_options;
typedef struct {
  size_t rows, cols, samples, chains, sweeps;
  double *draws; /* [chain][sample][row][variable] */
} ita_bayes_smooth_result;
ita_bayes_smooth_options ita_bayes_smooth_default(void);
/* At least three variables per row. Prior b~N(prior_mean,Q^-1),
   Q=lambda*K+ridge*I, ridge>0.
   prior_mean is rows*cols or NULL for zero. K=D2'D2 on indices, or the exact
   physical-axis natural cubic-spline roughness matrix. The independent error
   density is proportional to exp(-w(r)*r^2/(2*variance)), w(r)=2*asymmetry for
   positive r, 2*(1-asymmetry) otherwise. asymmetry=.5 is Gaussian variance v
   and gives independent joint Gaussian draws; otherwise exact scalar Gibbs
   updates sample the proper two-piece-normal location likelihood. variance
   is then a scale parameter, not the error variance; errors are not centred.
   This is posterior sampling, not residual-weighted MAP/AsLS iterations.
   Success means the requested schedule finished, not MCMC convergence. */
ita_status ita_bayes_smooth(const double *x, size_t rows, size_t cols, const double *axis,
                           const double *prior_mean, const ita_bayes_smooth_options *options,
                           ita_bayes_smooth_result **out);
void ita_bayes_smooth_free(ita_bayes_smooth_result *result);
#ifdef __cplusplus
}
#endif
#endif
