/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file core_linalg.c
   \brief Preserve Itauba's array-based least-squares API over Curupixa's shared QR kernel.
   Only this small adapter is linked by a QR client; no tree or Bayesian code is required. */
#include "foundation_internal.h"
#include <curupixa/numerics.h>

/* Delegate pivoted QR to the single maintained implementation in Curupixa. */
ita_status
ita_lstsq (const double *a, size_t m, size_t n, const double *y, double *x)
{
  return ita_from_crpx (crpx_lstsq (a, m, n, y, x));
}
