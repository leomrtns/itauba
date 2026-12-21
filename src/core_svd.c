/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file core_svd.c
   \brief Adapt Curupixa's shared thin SVD and its stopping report to Itauba's API.
   Factors retain the existing row-major dimensions and numerical stopping controls. */
#include "foundation_internal.h"
#include <curupixa/numerics.h>

/* Map stopping reasons explicitly: neither library promises matching enum values. */
static ita_stop_reason
stop_reason (crpx_stop_reason reason)
{
  switch (reason) {
  case CRPX_STOP_ABSOLUTE:
    return ITA_STOP_ABSOLUTE;
  case CRPX_STOP_RELATIVE:
    return ITA_STOP_RELATIVE;
  case CRPX_STOP_LIMIT:
    return ITA_STOP_LIMIT;
  case CRPX_STOP_NUMERIC:
    return ITA_STOP_NUMERIC;
  case CRPX_STOP_INCREASE:
    return ITA_STOP_INCREASE;
  case CRPX_STOP_DIRECT:
    return ITA_STOP_DIRECT;
  default:
    return ITA_STOP_NONE;
  }
}

/* Copy controls/reports by value; casting unrelated structure pointers would violate C aliasing. */
ita_status
ita_svd (const double *a, size_t m, size_t n, double *u, double *s, double *vt, const ita_control *control,
         ita_report *report)
{
  crpx_control translated;
  crpx_report result = {CRPX_STOP_NONE, 0, INFINITY};
  if (control) translated = (crpx_control){control->max_iter, control->abs_tol, control->rel_tol};
  crpx_status status = crpx_svd_array (a, m, n, u, s, vt, control ? &translated : NULL, &result);
  if (report) *report = (ita_report){stop_reason (result.reason), result.iterations, result.objective};
  return ita_from_crpx (status);
}
