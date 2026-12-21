/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file core_random.c
   \brief Itauba compatibility adapters for Curupixa's explicit-state random primitives.
   SplitMix64 state layout and seeded sequences are preserved. No logging context, process-global stream, hidden cache or implicit entropy
   source is introduced. */
#include "internal.h"
#include <curupixa/random_stream.h>

/* Every seed, including zero, denotes an explicit reproducible stream. */
void
ita_rng_seed (ita_rng *rng, uint64_t seed)
{
  if (rng) rng->state = seed;
}

/* Use two generated words to avoid starting chains at adjacent generator states. */
void
ita_rng_seed_from (ita_rng *rng, ita_rng *parent)
{
  uint64_t high = (uint64_t)(ita_rng_uniform (parent) * 4294967296.);
  uint64_t low = (uint64_t)(ita_rng_uniform (parent) * 4294967296.);
  ita_rng_seed (rng, (high << 32) | low);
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
