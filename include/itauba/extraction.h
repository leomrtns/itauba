/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file extraction.h
    \brief Matrix-general vertex component analysis and iterative purity extraction. */
#ifndef ITAUBA_EXTRACTION_H
#define ITAUBA_EXTRACTION_H
#include "analysis.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ITA_VCA_AUTO=0, ITA_VCA_LOW_SNR, ITA_VCA_HIGH_SNR } ita_vca_branch;
typedef struct {
  uint64_t seed;
  ita_vca_branch branch;
  ita_control svd_control;
} ita_vca_options;
typedef struct {
  double snr_db, threshold_db;
  ita_vca_branch branch;
  ita_report svd_report;
} ita_vca_diagnostics;
ita_vca_options ita_vca_options_default(void);
/* X is n*p observations-by-variables row-major; 1<=k<=min(n,p).
   VCA chooses distinct original observed rows. AUTO estimates SNR and chooses
   the affine low-SNR or projective high-SNR branch of Nascimento/Bioucas-Dias.
   Explicit branches are available for scientific sensitivity checks. The
   optional diagnostics report the estimate, branch and inner SVD stopping.
   Result ownership/destruction is the same as ita_extract_result.
   Any failed decomposition, including its iteration limit, leaves *out=NULL. */
ita_status ita_vca(const double *x, size_t n, size_t p, size_t k,
                   const ita_vca_options *options, ita_extract_result **out,
                   ita_vca_diagnostics *diagnostics);

typedef struct { ita_control control; } ita_fippi_options;
ita_fippi_options ita_fippi_options_default(void);
/* Deterministic ATGP-seeded iterative-purity variant. initial_components is
   the number of seed skewers, not a promise about the final candidate count.
   Current candidate rows become projection skewers; min/max extremes are
   added to their union until the candidate set stabilises. No hidden HFC
   dimension selection or noise whitening is performed. signals->rows is the
   final number of candidates; counts has n entries from the final sweep.
   On an outer iteration limit, ITA_CONVERGENCE returns the usable current set.
   control tolerances bound newly added candidate counts or their fraction;
   see docs/extraction.md for the precise variant and stopping criteria. */
ita_status ita_fippi(const double *x, size_t n, size_t p, size_t initial_components,
                     const ita_fippi_options *options, ita_extract_result **out);
#ifdef __cplusplus
}
#endif
#endif
