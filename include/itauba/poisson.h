/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file poisson.h
   \brief Nonnegative factorisation of count spectra with an optional known background. */
#ifndef ITAUBA_POISSON_H
#define ITAUBA_POISSON_H
#include "unmix.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  const double *background; /**< Nonnegative known intensity B. NULL selects zero background. */
  size_t background_stride; /**< Doubles between rows. Zero broadcasts one p-vector. Other strides must be at least p. */
  size_t fixed_count;       /**< Number of leading reference spectra held exactly fixed, in [0,k]. */
  const double *fixed;      /**< Nonnegative fixed_count*p entries, required when fixed_count>0. */
  const double *initial_s; /**< Nonnegative k*p initial spectra, or NULL for positive seeded values. Free zeros stay zero. */
  uint64_t seed;           /**< Local seed for free spectra when initial_s is NULL. */
  ita_control control;     /**< Sweep bound, absolute divergence target and relative divergence improvement. */
} ita_poisson_options;

/*! \brief Construct Poisson factorisation options.
   Returns unit seed, no prescribed spectra or background, and control={500,1e-12,1e-8}. */
ita_poisson_options ita_poisson_options_default (void);

/*! \brief Fit nonnegative spectra and contributions by Poisson multiplicative updates.
   x is finite nonnegative n*p data. Fractional intensities are valid for the generalised KL objective. Require 1<=k<=p and at most n
   free spectra. options may be NULL. Input arrays are borrowed. Positive observations need positive model support from an initial or
   fixed spectrum or the background. out owns the factors, signed residuals X-AS-B, and a history of KL divergences (half the Poisson
   deviance). ITA_CONVERGENCE and ITA_INCREASE retain the last accepted iterate. Other errors leave *out=NULL. Release with
   ita_unmix_result_free. */
ita_status ita_poisson_nmf (const double *x, size_t n, size_t p, size_t k, const ita_poisson_options *options,
                             ita_unmix_result **out);

#ifdef __cplusplus
}
#endif
#endif
