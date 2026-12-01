/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#ifndef ITAUBA_UNMIX_H
#define ITAUBA_UNMIX_H
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ITA_UCLS=0, ITA_NNLS, ITA_FCLS } ita_fit_method;
typedef struct {
  ita_matrix *a, *s, *residual;
  ita_report report;
  double *history;
  size_t history_length;
  /* Most recent nested solve; MCR's main report always counts completed outer
     iterations. NONE for a direct ita_fit result. */
  ita_report inner_report;
} ita_unmix_result;
typedef struct {
  int nonnegative, closure;
  size_t fixed_count;
  const double *fixed, *initial_s;
  uint64_t seed;
  ita_control control, inner;
} ita_mcr_options;

/* X=n*p, S=k*p and A=n*k, row-major. S must have full row rank;
   inputs may be signed even with NNLS/FCLS (the coefficients are constrained).
   control thresholds concern each observation's residual sum of squares and
   non-negative relative RSS improvement. Iteration limits are per observation.
   On CONVERGENCE, result contains the final feasible iterate and LIMIT report.
   Other errors leave *out=NULL. Inputs and caller-owned output cannot overlap. */
ita_status ita_fit(const double *x, size_t n, size_t p, const double *s, size_t k,
                   ita_fit_method method, const ita_control *control, ita_unmix_result **out);
ita_status ita_fit_into(const double *x, size_t n, size_t p, const double *s, size_t k,
                        ita_fit_method method, const ita_control *control, double *a,
                        ita_report *report);
void ita_unmix_result_free(ita_unmix_result *result);
ita_mcr_options ita_mcr_options_default(void);
/* Fixed signals occupy the first fixed_count rows. initial_s is k*p or NULL.
   Non-negative fitting requires non-negative X, initial and fixed S. Signed
   fitting is explicit. Closure requires nonnegative=1. CONVERGENCE/INCREASE
   retain the last factors and history; every result owns all its arrays.
   A nested iteration limit returns the previous complete outer iterate (or the
   initial feasible fit if its first solve is limited), with inner_report giving
   that solve's stopping diagnostics.
   Outer controls use total RSS. Inner controls apply to each constrained solve.
   No baseline shift, clipping, or automatic factor normalisation is applied. */
ita_status ita_mcr(const double *x, size_t n, size_t p, size_t k,
                   const ita_mcr_options *options, ita_unmix_result **out);

#ifdef __cplusplus
}
#endif
#endif
