/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/* Include one task header; a band integral must not link PCA/extraction/RNG. */
#include <itauba/analysis.h>
#include <math.h>
int
main (void)
{
  const double axis[] = {0, 1, 2}, x[] = {1, 3, 5};
  ita_matrix *area = NULL;
  if (ita_band_integral (axis, x, 1, 3, 0, 2, 0, &area) != ITA_OK) return 1;
  int failed = fabs (area->data[0] - 6) > 1e-12;
  ita_matrix_free (area);
  return failed;
}
