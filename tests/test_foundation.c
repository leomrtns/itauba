/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file test_foundation.c
   \brief Exercise the public Itauba and Curupixa numerical APIs together.
   Both headers must coexist and their adapters must preserve dimensions, recoverable failures and the previous explicit-state random
   sequence. */
#include <itauba/core.h>
#include <curupixa/numerics.h>
#include <curupixa/random_stream.h>
#include <assert.h>
#include <math.h>

/* Compare adapters with the foundation and independently known linear/random answers. */
int
main (void)
{
  const double design[] = {1, 0, 1, 1, 1, 2};
  const double response[] = {2, 5, 8};
  const double deficient[] = {1, 2, 2, 4, 3, 6};
  double a[2], b[2];
  assert (ita_lstsq (design, 3, 2, response, a) == ITA_OK);
  assert (crpx_lstsq (design, 3, 2, response, b) == CRPX_OK);
  assert (fabs (a[0] - 2) < 1e-12 && fabs (a[1] - 3) < 1e-12);
  assert (a[0] == b[0] && a[1] == b[1]);
  assert (ita_lstsq (deficient, 3, 2, response, a) == ITA_RANK);
  assert (crpx_lstsq (deficient, 3, 2, response, b) == CRPX_ERROR_RANK);
  ita_rng rng;
  uint64_t shared = 0;
  ita_rng_seed (&rng, 0);
  /* SplitMix64's first seed-zero output has the known word e220a8397b1dcdaf. Itauba uses its upper 52 bits at the midpoint of an
     open-interval cell. */
  double expected = ((double)(UINT64_C (0xe220a8397b1dcdaf) >> 12) + 0.5) * 0x1p-52;
  assert (ita_rng_uniform (&rng) == expected);
  assert (crpx_splitmix_uniform (&shared) == expected);
  for (size_t i = 0; i < 100; ++i) assert (ita_rng_normal (&rng) == crpx_splitmix_normal (&shared));
  assert (rng.state == shared);
  assert (isnan (ita_rng_uniform (NULL)));
  return 0;
}
