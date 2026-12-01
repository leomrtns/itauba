/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#ifndef ITAUBA_EXAMPLE_TEXT_MATRIX_H
#define ITAUBA_EXAMPLE_TEXT_MATRIX_H
#include "itauba/core.h"
/* Example-only I/O: rectangular finite whitespace-delimited numeric rows. */
int text_matrix_read(const char *path, ita_matrix **out);
int text_matrix_write(const char *path, const double *x, size_t rows, size_t cols);
#endif
