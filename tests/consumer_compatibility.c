/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/* Old and new include combinations must not duplicate types or require linking a sampler. */
#ifdef ITAUBA_COMPAT_REVERSE
#include <itauba/signal.h>
#include <itauba/analysis.h>
#include <itauba/bayes.h>
#endif
#include <itauba/smoothing.h>
#include <itauba/extraction.h>
#include <itauba/bayes_smoothing.h>
#include <itauba/bayes_extended.h>
#include <itauba/signal.h>
#include <itauba/analysis.h>
#include <itauba/bayes.h>

int
main (void)
{
  /* Compile declarations only; Bayesian-disabled builds must also accept this. */
  return sizeof (ita_lowess_options) == 0 || sizeof (ita_vca_options) == 0 || sizeof (ita_bayes_smooth_options) == 0 ||
         sizeof (ita_bayes_extended_options) == 0;
}
