/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#ifndef ITAUBA_BAYES_INTERNAL_H
#define ITAUBA_BAYES_INTERNAL_H
#include "itauba/core.h"

/* Work holds the diagonal, two lower bands and one solve vector, p entries each.
   Weights are p observation precisions relative to 1/variance, or NULL for unit weights. */
ita_status ita_bayes_baseline_factor (size_t p, double lambda, double ridge, double variance,
                                      const double *weights, double *work);
ita_status ita_bayes_baseline_draw (ita_rng *rng, const double *response, size_t p, double variance,
                                    const double *weights, double *work, double *draw);
#endif
