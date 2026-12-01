/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file random.c
    \brief Explicit local random state and bounded distribution samplers; no process-global cache.
 */
#include "internal.h"

/* Initialise caller-owned reproducible random state. */
void
ita_rng_seed (ita_rng *rng, uint64_t seed)
{
  if (rng)
    rng->state = seed;
}
/* Draw an open-interval uniform variate and advance local state. */
double
ita_rng_uniform (ita_rng *rng)
{
  if (!rng)
    return NAN;
  /* SplitMix64 state transition; algorithm of Steele, Lea and Flood (2014).
     Constants specify the mathematical generator, no external source copied. */
  uint64_t value = (rng->state += UINT64_C (0x9e3779b97f4a7c15));
  value = (value ^ (value >> 30)) * UINT64_C (0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C (0x94d049bb133111eb);
  value ^= value >> 31;
  return ((double)(value >> 12) + 0.5) * 0x1p-52;
}
/* Draw a standard normal variate and advance local state. */
double
ita_rng_normal (ita_rng *rng)
{
  return sqrt (-2 * log (ita_rng_uniform (rng))) *
         cos (6.2831853071795864769 * ita_rng_uniform (rng));
}

/* Use shape augmentation and bounded Marsaglia-Tsang rejection; NaN signals unusable arithmetic. */
double
ita_rng_gamma (ita_rng *rng, double shape)
{
  if (!rng || !isfinite (shape) || shape <= 0)
    return NAN;
  if (shape < 1)
    return ita_rng_gamma (rng, shape + 1) * pow (ita_rng_uniform (rng), 1 / shape);
  double d = shape - 1.0 / 3, c = 1 / sqrt (9 * d);
  for (size_t i = 0; i < 1000000; ++i) {
    double z = ita_rng_normal (rng), v = 1 + c * z;
    if (v <= 0)
      continue;
    v = v * v * v;
    double u = ita_rng_uniform (rng);
    if (u < 1 - 0.0331 * z * z * z * z || log (u) < 0.5 * z * z + d * (1 - v + log (v)))
      return d * v;
  }
  return NAN;
}

/* Sample a normal restricted to nonnegative values; switch to exponential proposals in the far
 * tail. */
double
ita_rng_trunc_normal (ita_rng *rng, double mean, double sd)
{
  if (!rng || !isfinite (mean) || !isfinite (sd) || sd <= 0)
    return NAN;
  double a = -mean / sd;
  if (!isfinite (a))
    return NAN;
  if (a <= 0) {
    for (size_t i = 0; i < 1000000; ++i) {
      double z = ita_rng_normal (rng);
      if (z >= a)
        return mean + sd * z;
    }
  } else {
    double alpha = a / 2 + hypot (a, 2) / 2;
    for (size_t i = 0; i < 1000000; ++i) {
      double excess = -log (ita_rng_uniform (rng)) / alpha, delta = excess + a - alpha;
      if (-log (ita_rng_uniform (rng)) >= delta * delta / 2)
        return sd * excess;
    }
  }
  return NAN;
}
