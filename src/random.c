/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file random.c
    \brief Itauba compatibility adapters for Curupixa's explicit-state random primitives.
    SplitMix64 state layout and seeded sequences are preserved. No logging context,
    process-global stream, hidden cache or implicit entropy source is introduced. */
#include "internal.h"
#include <random_stream.h>

/* Every seed, including zero, denotes an explicit reproducible stream. */
void
ita_rng_seed (ita_rng *rng, uint64_t seed)
{
  if (rng)
    rng->state = seed;
}

/* The foundation's midpoint construction excludes both endpoints of the unit interval. */
double
ita_rng_uniform (ita_rng *rng)
{
  return crpx_splitmix_uniform (rng ? &rng->state : NULL);
}

/* Box-Muller consumes fresh uniforms, preserving existing stream advancement. */
double
ita_rng_normal (ita_rng *rng)
{
  return crpx_splitmix_normal (rng ? &rng->state : NULL);
}

/* Shared bounded-rejection unit-scale gamma; NaN remains the failure signal. */
double
ita_rng_gamma (ita_rng *rng, double shape)
{
  return crpx_splitmix_gamma (rng ? &rng->state : NULL, shape);
}

/* Shared nonnegative truncated normal with an exponential-tail proposal. */
double
ita_rng_trunc_normal (ita_rng *rng, double mean, double sd)
{
  return crpx_splitmix_trunc_normal (rng ? &rng->state : NULL, mean, sd);
}
