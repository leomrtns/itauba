/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file bayes.h
    \brief Sample factor, baseline and uncertain-reference posterior models.

    Include this header alone to choose among the three explicit models below:
    ita_bayes_fit (nonnegative factors), ita_bayes_smooth (standalone baseline),
    ita_bayes_extended_fit (signed Gaussian reference hierarchy). core.h supplies
    shared types automatically. Their priors/parameters are not interchangeable.
    No deterministic method depends on this header. Add uncertainty.h only for
    draw summaries/propagation. ITA_OK means schedule completion, not mixing.
    See docs/bayesian.md, bayesian-smoothing.md and bayesian-extensions.md.
 */
#ifndef ITAUBA_BAYES_H
#define ITAUBA_BAYES_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t warmup;  /**< Discarded complete sweeps per chain; zero allowed. */
  size_t samples; /**< Positive retained draws per chain. */
  size_t thin;    /**< Positive number of post-warm-up sweeps between retained draws. */
  size_t chains;  /**< Positive independent local initialisations, run serially. */
  uint64_t seed;  /**< Reproducible master seed; chain streams are derived from its outputs. */
  double rate_a,
      rate_s; /**< Positive exponential rates (inverse prior means) for nonnegative factors. */
  double noise_shape,
      noise_scale; /**< Positive IG(a,b), density proportional to v^(-a-1) exp(-b/v). */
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
  double mean,
      standard_deviation;       /**< Location and pooled variance scale of the used half-chains. */
  double split_rhat;            /**< Ordinary split Rhat, not rank-normalised or folded. */
  double effective_sample_size; /**< Lag-capped positive-sequence ESS; can be optimistic for slow
                                   mixing. */
  double monte_carlo_se; /**< sqrt(pooled variance / ESS), not posterior standard deviation. */
  size_t used_samples;   /**< Total retained entries after splitting/dropping odd middle entries. */
} ita_chain_diagnostic;

/*! \brief Construct the nonnegative Gaussian-factor sampler controls.
    Returns warmup=samples=1000, thin=1, chains=4, seed=1, factor rates=1, inverse-gamma
   shape=2/scale=1, sampled variance, no baseline and baseline_ridge=1e-3. Rates/scale are model
   parameters, not universal scientifically suitable defaults.
 */
ita_bayes_options ita_bayes_options_default (void);

/*! \brief Sample nonnegative factors and optional signed baselines from their posterior.
    x is n*p, k>0. references is fixed_count*p (NULL when count=0), 0<=fixed_count<=k; initial_s is
   k*p or NULL and initialises free rows only. options may be NULL. out owns all [chain][sample]
   A[n*k], S[k*p], optional B[n*p] and variance draws. Any error leaves NULL; release with
   ita_bayes_result_free. ITA_OK means schedule completion, never inferred mixing.
 */
ita_status ita_bayes_fit (const double *x, size_t n, size_t p, size_t k, const double *references,
                          size_t fixed_count, const double *initial_s,
                          const ita_bayes_options *options, ita_bayes_result **out);

/*! \brief Destroy every retained draw of a nonnegative factor sampler.
    result may be NULL. All factor, baseline and variance arrays are owned by the result; their
   views become invalid after destruction.
 */
void ita_bayes_result_free (ita_bayes_result *result);

/*! \brief Estimate ordinary split Rhat, ESS and Monte Carlo error for one scalar.
    values is chains*samples finite entries; chains>=2 and samples>=4. out is a required writable
   diagnostic. Odd chain lengths drop the middle draw. ITA_NUMERIC returns partially filled
   summaries with NaN diagnostics for constant/unrepresentable series; invalid/allocation failures
   do not provide a usable result. This is not a rank-normalised or convergence guarantee.
 */
ita_status ita_bayes_diagnose (const double *values, size_t chains, size_t samples,
                               ita_chain_diagnostic *out);

/* Bayes Smoothing operations. */
typedef enum { ITA_PRIOR_INDEX_SECOND = 0, ITA_PRIOR_CUBIC_SPLINE } ita_smooth_prior;
/*! Prior b~N(prior_mean,(lambda*K+ridge*I)^-1), with a known likelihood scale.
    K is index second differences or exact natural-spline curvature. Positive
    ridge anchors the constant/linear null space. For asymmetry=.5 the error is
    N(0,variance); otherwise the proper two-piece likelihood is derived in
    docs/bayesian-smoothing.md and its variance differs from the scale parameter. */
typedef struct {
  ita_smooth_prior
      penalty;      /**< Index second differences or exact physical natural-spline curvature. */
  double lambda;    /**< Nonnegative prior curvature precision, independent of variance. */
  double ridge;     /**< Strictly positive prior precision anchoring null-space directions. */
  double variance;  /**< Positive known Gaussian variance; scale v in the asymmetric model. */
  double asymmetry; /**< p in (0,1), weights 2p for y>b and 2(1-p) otherwise; .5 is Gaussian. */
  size_t warmup, samples, thin, chains; /**< Same schedule semantics as ita_bayes_options. */
  uint64_t seed;                        /**< Local reproducible master seed; no global state. */
} ita_bayes_smooth_options;
typedef struct {
  size_t rows, cols, samples, chains, sweeps;
  double *draws; /* [chain][sample][row][variable] */
} ita_bayes_smooth_result;

/*! \brief Construct proper standalone baseline posterior options.
    Returns INDEX_SECOND, lambda=100, ridge=1e-3, variance=1, asymmetry=.5, warmup=samples=1000,
   thin=1, chains=4 and seed=1. The prior precision is independent of likelihood variance;
   deterministic lambda values need conversion.
 */
ita_bayes_smooth_options ita_bayes_smooth_default (void);

/*! \brief Sample Gaussian or asymmetric smooth-baseline posteriors.
    x is rows*cols, cols>=3; prior_mean has that shape or NULL. axis is required for CUBIC_SPLINE
   and ignored for index differences. options may be NULL. out owns [chain][sample][row][variable]
   draws. Any failure leaves NULL; release with ita_bayes_smooth_free. Gaussian draws are joint
   independent normals; asymmetric draws are Gibbs samples needing mixing assessment.
 */
ita_status ita_bayes_smooth (const double *x, size_t rows, size_t cols, const double *axis,
                             const double *prior_mean, const ita_bayes_smooth_options *options,
                             ita_bayes_smooth_result **out);

/*! \brief Destroy all standalone baseline posterior draws.
    result may be NULL. It owns its flattened draws array; borrowed views become invalid after
   destruction.
 */
void ita_bayes_smooth_free (ita_bayes_smooth_result *result);

/* Bayes Extended operations. */
typedef struct {
  ita_bayes_options sampler; /**< Schedule, A rate, noise and baseline; rate_s is unused here. */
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
  double *a;              /**< Per draw: observations*components nonnegative contributions. */
  double *group_signals;  /**< Per draw: groups*components*variables signed signals. */
  double *global_signals; /**< Per draw: components*variables signed shared means. */
  double *baseline;       /**< Per draw: observations*variables or NULL when disabled. */
  double *noise_variance; /**< One scale-squared per draw; Student-t variance differs. */
  double *precision;      /**< Per draw: observations*variables Gamma latents, or NULL Gaussian. */
  size_t *group_ids;      /**< Owned observations group labels, copied from the fit input. */
  double student_df; /**< Fixed df; marginal noise variance is scale*df/(df-2) only for df>2. */
} ita_bayes_extended_result;

/*! \brief Construct the separate uncertain-reference model controls.
    Returns sampler=ita_bayes_options_default(), reference_variance=.01, group_variance=0 (pooling)
   and student_df=0 (Gaussian errors). Signals are signed Gaussian in this model, unlike nonnegative
   exponential factors in ita_bayes_fit.
 */
ita_bayes_extended_options ita_bayes_extended_options_default (void);

/*! \brief Sample uncertain shared/group references, contributions and robust errors.
    x is n*p, reference_mean is required k*p, group_ids has n entries in [0,groups) and every group
   occurs (NULL allowed for groups=1). fixed_count anchors that prefix; fixed_a is nonnegative n*k
   or NULL. options may be NULL. out owns all group/global signals, A, optional B/precision and
   noise draws; any error leaves NULL. Release with ita_bayes_extended_result_free; success is
   schedule completion.
 */
ita_status ita_bayes_extended_fit (const double *x, size_t n, size_t p, size_t k,
                                   const size_t *group_ids, size_t groups,
                                   const double *reference_mean, size_t fixed_count,
                                   const double *fixed_a, const ita_bayes_extended_options *options,
                                   ita_bayes_extended_result **out);

/*! \brief Destroy all uncertain-reference posterior arrays and group labels.
    result may be NULL. Views of global/group signals, contributions, baseline, precision or
   variance become invalid; nested arrays must not be freed separately.
 */
void ita_bayes_extended_result_free (ita_bayes_extended_result *result);

/*! \brief Propagate existing-row posterior draws into reconstructions or replications.
    posterior is an unmodified extended-fit result. add_noise=0 gives AS_g+B; any nonzero value adds
   fresh Gaussian/Student-t errors using local seed. out owns
   (chains*samples*observations)*variables values. Errors leave NULL; release with ita_matrix_free.
   This does not infer new-row contributions or new-acquisition parameters.
 */
ita_status ita_bayes_extended_predict (const ita_bayes_extended_result *posterior, int add_noise,
                                       uint64_t seed, ita_matrix **out);

#ifdef __cplusplus
}
#endif
#endif
