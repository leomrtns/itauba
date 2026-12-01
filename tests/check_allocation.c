/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/* Link with GNU-compatible --wrap=malloc,--wrap=calloc,--wrap=free. Fail each allocation in turn through the public API; check release of
   all preceding allocations as well as null outputs on allocation failure. */
#include "itauba.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

void *__real_malloc (size_t size);
void *__real_calloc (size_t count, size_t size);
void __real_free (void *pointer);
static size_t calls, live, fail_at;
static int failed;

void *
__wrap_malloc (size_t size)
{
  if (++calls == fail_at) { failed = 1; return NULL; }
  void *pointer = __real_malloc (size);
  if (pointer) ++live;
  return pointer;
}

void *
__wrap_calloc (size_t count, size_t size)
{
  if (++calls == fail_at) { failed = 1; return NULL; }
  void *pointer = __real_calloc (count, size);
  if (pointer) ++live;
  return pointer;
}

void
__wrap_free (void *pointer)
{
  if (pointer) { assert (live); --live; }
  __real_free (pointer);
}

static ita_status
operation (size_t which)
{
  const double x[] = {1, 2, 3, 5, 2, 3, 1, 2, 4, 6, 2, 5, 1, 3, 4, 4, 3, 6, 1, 5};
  const double t[] = {0, 1, 2, 3, 4}, new_t[] = {.5, 2, 3.5};
  const double s[] = {1, 0, 2, 0, 3, 0, 2, 0, 3, 0};
  const size_t neighbours[] = {1, 2, 0, 2, 0, 3, 1, 2};
  const unsigned char mask[] = {1, 0, 0, 1};
  const double coordinates[] = {0, 0, 1, 0, 0, 1, 1, 1};
  ita_matrix *matrix = NULL;
  ita_pca_result *pca = NULL;
  ita_extract_result *extracted = NULL;
  ita_unmix_result *unmixed = NULL;
  ita_bayes_result *posterior = NULL;
  ita_polish *polish = NULL;
  unsigned char *spikes = NULL;
  ita_baseline_options baseline = ita_baseline_default ();
  baseline.control = (ita_control){2, 0, 0};
  baseline.window = 3;
  baseline.order = 2;
  ita_control control = {3, 0, 0};
  ita_report report, reports[4];
  ita_mcr_options mcr = ita_mcr_options_default ();
  mcr.control.max_iter = 2;
  mcr.fixed_count = 1;
  mcr.fixed = s;
  ita_extract_options extraction = ita_extract_options_default ();
  extraction.starts = 2;
  extraction.projections = 5;
  ita_bayes_options bayes = ita_bayes_options_default ();
  bayes.warmup = 1;
  bayes.samples = 2;
  bayes.thin = 1;
  bayes.chains = 2;
  bayes.baseline_lambda = 1;
  bayes.baseline_ridge = .5;
  ita_status status = ITA_OK;
  double coefficients[2];
  switch (which) {
  case 0:
    status = ita_matrix_new (4, 5, &matrix);
    break;
  case 1:
    status = ita_matrix_copy (x, 4, 5, &matrix);
    break;
  case 2:
    status = ita_normalise (x, 4, 5, ITA_NORM_AREA, t, &matrix);
    break;
  case 3:
    status = ita_resample (x, 4, 5, t, new_t, 3, &matrix);
    break;
  case 4:
    status = ita_difference (x, 4, 5, &matrix);
    break;
  case 5:
    status = ita_savgol (x, 4, 5, t, 5, 2, 1, &matrix);
    break;
  case 6:
    status = ita_baseline (x, 4, 5, t, &baseline, &matrix, reports);
    break;
  case 7:
    baseline.method = ITA_BASELINE_POLYNOMIAL;
    status = ita_baseline (x, 4, 5, t, &baseline, &matrix, NULL);
    break;
  case 8:
    baseline.method = ITA_BASELINE_RUBBERBAND;
    status = ita_baseline_correct (x, 4, 5, t, &baseline, &matrix, NULL);
    break;
  case 9:
    baseline.method = ITA_BASELINE_OPENING;
    status = ita_baseline (x, 4, 5, t, &baseline, &matrix, NULL);
    break;
  case 10:
    status = ita_despike (x, 4, 5, t, 3, 1, 8, &matrix, &spikes);
    break;
  case 11:
    status = ita_subtract_percentile (x, 4, 5, .4, &matrix);
    break;
  case 12:
    status = ita_emsc (x, 4, 5, t, s, 1, &matrix);
    break;
  case 13:
    status = ita_median_polish (x, 4, 5, &control, &polish);
    break;
  case 14:
    status = ita_local_background (x, 4, 5, neighbours, NULL, 2, 1, &matrix);
    break;
  case 15:
    status = ita_local_background_coords (x, 4, 5, coordinates, 2, mask, 2, 1, 1, &matrix);
    break;
  case 16:
    status = ita_pca (x, 4, 5, 2, NULL, &pca, &report);
    break;
  case 17:
    status = ita_pca (x, 4, 5, 2, NULL, &pca, &report);
    if (status == ITA_OK) status = ita_pca_transform (pca, x, 4, &matrix);
    break;
  case 18:
    status = ita_pca (x, 4, 5, 2, NULL, &pca, &report);
    if (status == ITA_OK) status = ita_pca_reconstruct (pca, NULL, 4, &matrix);
    break;
  case 19:
    status = ita_extract (x, 4, 5, 3, ITA_NFINDR, &extraction, &extracted);
    break;
  case 20:
    status = ita_extract (x, 4, 5, 2, ITA_ATGP, &extraction, &extracted);
    break;
  case 21:
    status = ita_extract (x, 4, 5, 2, ITA_PPI, &extraction, &extracted);
    break;
  case 22:
    status = ita_band_integral (t, x, 4, 5, .5, 3.5, 1, &matrix);
    break;
  case 23:
    status = ita_entropy (x, 4, 5, &matrix);
    break;
  case 24:
    status = ita_autocorrelation (x, 4, 5, 2, &matrix);
    break;
  case 25:
    status = ita_block_average (x, 4, 5, 2, 0, &matrix);
    break;
  case 26:
    status = ita_lag_distances (x, 4, 5, 2, ITA_DISTANCE_EUCLIDEAN, &matrix);
    break;
  case 27:
    status = ita_fit (x, 4, 5, s, 2, ITA_UCLS, NULL, &unmixed);
    break;
  case 28:
    status = ita_fit (x, 4, 5, s, 2, ITA_NNLS, NULL, &unmixed);
    break;
  case 29:
    status = ita_fit (x, 4, 5, s, 2, ITA_FCLS, NULL, &unmixed);
    break;
  case 30:
    status = ita_mcr (x, 4, 5, 2, &mcr, &unmixed);
    break;
  case 31:
    status = ita_bayes_fit (x, 4, 5, 2, s, 1, NULL, &bayes, &posterior);
    break;
  case 32: {
    const double series[] = {1, 2, 4, 3, 5, 7, 6, 9, 2, 3, 2, 6, 4, 6, 9, 8};
    ita_chain_diagnostic diagnostic;
    status = ita_bayes_diagnose (series, 2, 8, &diagnostic);
    break;
  }
  case 33: {
    const double design[] = {1, 0, 0, 1, 1, 1}, y[] = {2, 3, 5};
    status = ita_lstsq (design, 3, 2, y, coefficients);
    break;
  }
  default:
    assert (0);
  }
  /* An operation may have completed an earlier owned intermediate, as in pca followed by transform; that intermediate must remain
     destructible. */
  if (status == ITA_ALLOC) {
    assert (!matrix && !extracted && !unmixed && !posterior && !polish && !spikes);
    if (which != 17 && which != 18) assert (!pca);
  }
  ita_matrix_free (matrix);
  ita_pca_free (pca);
  ita_extract_free (extracted);
  ita_unmix_result_free (unmixed);
  ita_bayes_result_free (posterior);
  ita_polish_free (polish);
  ita_free (spikes);
  return status;
}

int
main (void)
{
  size_t checked = 0;
  for (size_t which = 0; which < 34; ++which) {
    for (size_t position = 1; position < 10000; ++position) {
      assert (live == 0);
      calls = 0;
      failed = 0;
      fail_at = position;
      ita_status status = operation (which);
      if (live)
        fprintf (stderr, "allocation leak in operation %zu, allocation %zu: %zu blocks\n", which, position, live);
      assert (live == 0);
      if (failed && status != ITA_ALLOC)
        fprintf (stderr, "operation %zu failed allocation %zu returned %s\n", which, position,
                 ita_status_string (status));
      assert (!failed || status == ITA_ALLOC);
      if (!failed) { assert (status == ITA_OK || status == ITA_CONVERGENCE || status == ITA_INCREASE); break; }
      ++checked;
      assert (position < 9999);
    }
  }
  fail_at = 0;
  printf ("Allocation failure checks passed: %zu injected failures across 34 API paths\n", checked);
  return 0;
}
