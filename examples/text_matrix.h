/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file text_matrix.h
    \brief Private POSIX example I/O; downstream numerical callers do not need it.
    Finite rectangular whitespace-separated rows, no header/comments/coordinate
    column; blank lines ignored, output uses 17 digits. File formats do not enter
    any numerical API. Both functions return 1 on success, 0 on I/O/format error. */
#ifndef ITAUBA_EXAMPLE_TEXT_MATRIX_H
#define ITAUBA_EXAMPLE_TEXT_MATRIX_H
#include "itauba/core.h"
/* path is readable text; success transfers an owned matrix to out; failure sets NULL. */
int text_matrix_read (const char *path, ita_matrix **out);
/* Borrow x rows*cols for the call; output file is replaced. No numerical transform occurs. */
int text_matrix_write (const char *path, const double *x, size_t rows, size_t cols);
#endif
