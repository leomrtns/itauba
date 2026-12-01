/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/* Deliberately include only the signal module, and statically link the library. */
#include <itauba/signal.h>
#include <math.h>
int main(void)
{
  const double x[] = {1, 2, 3};
  ita_matrix *result = NULL;
  if (ita_normalise(x, 1, 3, ITA_NORM_SUM, NULL, &result) != ITA_OK) return 1;
  int failed = fabs(result->data[0] - 1.0/6) > 1e-12 ||
               fabs(result->data[2] - 0.5) > 1e-12;
  ita_matrix_free(result);
  return failed;
}
