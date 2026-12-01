/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/* Header selector types must not force a generic summary to link extraction. */
#include <itauba/uncertainty.h>
#include <math.h>
int
main (void)
{
  const double draws[] = {1, 2, 3};
  ita_draw_summary *summary = NULL;
  if (ita_draw_summarise (draws, 3, 1, 0, 1, NULL, &summary) != ITA_OK) return 1;
  int failed = fabs (summary->mean[0] - 2) > 1e-12;
  ita_draw_summary_free (summary);
  return failed;
}
