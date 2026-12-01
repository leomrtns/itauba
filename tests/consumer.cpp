/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include <itauba.h>
int main()
{
  ita_matrix *matrix = nullptr;
  if (ita_matrix_new(2, 3, &matrix) != ITA_OK) return 1;
  ita_matrix_free(matrix);
  return 0;
}
