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
