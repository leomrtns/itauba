/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include <itauba.h>
#include <math.h>
int
main (void)
{
  const double design[] = {1, 0, 1, 1, 1, 2}, y[] = {2, 5, 8};
  double beta[2];
  ita_matrix *copy = NULL;
  if (ita_matrix_copy (y, 1, 3, &copy) != ITA_OK) return 1;
  copy->data[0] = 100;
  if (y[0] != 2) return 2;
  ita_matrix_free (copy);
  if (ita_lstsq (design, 3, 2, y, beta) != ITA_OK) return 3;
  return fabs (beta[0] - 2) > 1e-12 || fabs (beta[1] - 3) > 1e-12;
}
