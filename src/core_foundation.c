/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file core_foundation.c
   \brief Translate foundation errors without importing a numerical implementation. */
#include "foundation_internal.h"

/* Keep failure handling recoverable and independent of Curupixa's enum integer values. */
ita_status
ita_from_crpx (crpx_status status)
{
  switch (status) {
  case CRPX_OK:
    return ITA_OK;
  case CRPX_ERROR_ALLOCATION:
    return ITA_ALLOC;
  case CRPX_ERROR_OVERFLOW:
    return ITA_OVERFLOW;
  case CRPX_ERROR_RANK:
    return ITA_RANK;
  case CRPX_ERROR_NUMERIC:
    return ITA_NUMERIC;
  case CRPX_ERROR_CONVERGENCE:
    return ITA_CONVERGENCE;
  case CRPX_ERROR_INCREASE:
    return ITA_INCREASE;
  default:
    return ITA_INVALID;
  }
}

/* Report Itauba's result through Curupixa's shared diagnostics API. */
crpx_status
ita_to_crpx (ita_status status)
{
  switch (status) {
  case ITA_OK:
    return CRPX_OK;
  case ITA_ALLOC:
    return CRPX_ERROR_ALLOCATION;
  case ITA_OVERFLOW:
    return CRPX_ERROR_OVERFLOW;
  case ITA_RANK:
    return CRPX_ERROR_RANK;
  case ITA_NUMERIC:
    return CRPX_ERROR_NUMERIC;
  case ITA_CONVERGENCE:
    return CRPX_ERROR_CONVERGENCE;
  case ITA_INCREASE:
    return CRPX_ERROR_INCREASE;
  default:
    return CRPX_ERROR_INVALID_ARGUMENT;
  }
}
