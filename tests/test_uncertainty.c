/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/uncertainty.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static ita_status
linear (const double *x, size_t rows, size_t cols, void *context, double *out, size_t size)
{
  (void)context;
  if (rows != 1 || cols != 2 || size != 1) return ITA_INVALID;
  out[0] = x[0] + 2 * x[1];
  return ITA_OK;
}
static ita_status
failure (const double *x, size_t rows, size_t cols, void *context, double *out, size_t size)
{
  (void)x;
  (void)rows;
  (void)cols;
  (void)context;
  (void)out;
  (void)size;
  return ITA_RANK;
}
int
main (void)
{
  const double x[] = {1, 2, 2, 4, 3, 6, 4, 8}, threshold[] = {10};
  ita_matrix *transformed = NULL;
  assert (ita_draw_propagate (x, 4, 1, 2, 1, linear, NULL, &transformed) == ITA_OK);
  for (size_t i = 0; i < 4; ++i) assert (fabs (transformed->data[i] - 5 * (i + 1)) < 1e-12);
  ita_draw_summary *s = NULL;
  assert (ita_draw_summarise (transformed->data, 4, 1, .25, .75, threshold, &s) == ITA_OK);
  assert (fabs (s->mean[0] - 12.5) < 1e-12 && fabs (s->standard_deviation[0] - sqrt (125. / 3)) < 1e-12);
  assert (fabs (s->lower[0] - 8.75) < 1e-12 && fabs (s->upper[0] - 16.25) < 1e-12);
  assert (s->median[0] == 12.5 && s->exceedance[0] == .5);
  ita_draw_summary_free (s);
  ita_matrix_free (transformed);
  transformed = NULL;
  assert (ita_draw_propagate (x, 4, 1, 2, 1, failure, NULL, &transformed) == ITA_RANK && !transformed);
  assert (ita_draw_summarise (x, 1, 2, .1, .9, NULL, &s) == ITA_INVALID && !s);
  assert (ita_draw_summarise (x, 4, 2, .6, .9, NULL, &s) == ITA_INVALID && !s);
  const double selection[] = {2, 0, 0, 1, .1, .1, .1, .1, 0, 2, 1, 0};
  ita_selection_ensemble *ensemble = NULL;
  assert (ita_extract_ensemble (selection, 2, 3, 2, 2, ITA_ATGP, NULL, &ensemble) == ITA_OK);
  assert (fabs (ensemble->selection_frequency[0] - .5) < 1e-12);
  assert (fabs (ensemble->selection_frequency[1] - 1) < 1e-12);
  assert (fabs (ensemble->selection_frequency[2] - .5) < 1e-12);
  ensemble->signals->data[0] = 9;
  assert (selection[0] == 2);
  ita_selection_ensemble_free (ensemble);
  puts ("uncertainty: propagated functionals, interval/threshold summaries and extraction frequencies passed");
  return 0;
}
