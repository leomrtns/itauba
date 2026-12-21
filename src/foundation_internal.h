/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file foundation_internal.h
   \brief Private status adapter shared only by foundation-backed numerical objects.
   Public Itauba headers retain their existing independent C99 interfaces. */
#ifndef ITAUBA_FOUNDATION_INTERNAL_H
#define ITAUBA_FOUNDATION_INTERNAL_H
#include "internal.h"
#include <curupixa/status.h>
/* Explicit translation preserves both public enums when either library adds a value. */
ita_status ita_from_crpx (crpx_status status);
crpx_status ita_to_crpx (ita_status status);
#endif
