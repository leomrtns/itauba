/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#ifndef ITAUBA_INTERNAL_H
#define ITAUBA_INTERNAL_H
#include "itauba/core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
int ita_product(size_t a, size_t b, size_t bytes);
int ita_valid(const double *x, size_t rows, size_t cols);
int ita_axis(const double *t, size_t n);
int ita_control_valid(const ita_control *c);
double ita_dot(const double *x, const double *y, size_t n);
/* Thin SVD: r=min(m,n), U m*r, s r, Vt r*n; caller owns buffers.
   One-sided Jacobi with finite sweep bound. */
ita_status ita_svd(const double *a, size_t m, size_t n, double *u, double *s,
                   double *vt, const ita_control *control, ita_report *report);
double ita_quantile(double *scratch, size_t n, double q);
double ita_rng_gamma(ita_rng *rng, double shape);
double ita_rng_trunc_normal(ita_rng *rng, double mean, double sd);
#endif
