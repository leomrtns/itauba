/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file internal.h
   \brief Private cross-object numerical contracts; never installed or included by clients.
   Task headers contain the public API. Helpers below avoid dependence on a dataset object or process-global state; callers retain all
   scratch buffers. */
#ifndef ITAUBA_INTERNAL_H
#define ITAUBA_INTERNAL_H
#include "itauba/core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
/* Positive product validity, checked before multiplying a*b*bytes. */
int ita_product (size_t a, size_t b, size_t bytes);
/* Finite, nonempty row-major array and strict physical-axis validation. */
int ita_valid (const double *x, size_t rows, size_t cols);
int ita_axis (const double *t, size_t n);
/* Positive max_iter, finite nonnegative tolerances; no method-specific defaults. */
int ita_control_valid (const ita_control *c);
/* Start a local stream using two outputs from a seeded parent stream. */
void ita_rng_seed_from (ita_rng *rng, ita_rng *parent);
/* Optional-axis access and stable fraction within known distinct coordinate endpoints. */
double ita_coordinate (const double *axis, size_t index);
long double ita_axis_fraction (double value, double left, double right);
/* n readable pairs; arithmetic overflow is represented by a nonfinite return. */
double ita_dot (const double *x, const double *y, size_t n);
/* Thin SVD: r=min(m,n), U m*r, s r, Vt r*n; caller owns buffers. One-sided Jacobi with finite sweep bound. */
ita_status ita_svd (const double *a, size_t m, size_t n, double *u, double *s, double *vt, const ita_control *control,
                    ita_report *report);
/* Sorts n finite scratch values in place; q in [0,1], invalid arguments give NaN. */
double ita_quantile (double *scratch, size_t n, double q);
/* Interpolate an already sorted nonempty finite vector at a validated q in [0,1]. */
double ita_sorted_quantile (const double *values, size_t n, double q);
/* Unit-scale gamma and nonnegative truncated normal; bounded rejection gives NaN on failure. */
double ita_rng_gamma (ita_rng *rng, double shape);
double ita_rng_trunc_normal (ita_rng *rng, double mean, double sd);
#endif
