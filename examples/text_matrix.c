/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
/*! \file text_matrix.c
    \brief Parse/write the examples' documented text format outside numerical code.
    POSIX getline is confined to these optional standalone programs. */
#include "text_matrix.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read a rectangular file into independent matrix storage; unwind on malformed rows. */
int
text_matrix_read (const char *path, ita_matrix **out)
{
  FILE *stream;
  char *line = NULL;
  size_t capacity = 0, count = 0, used = 0, rows = 0, cols = 0;
  double *values = NULL;
  int ok = 0;
  *out = NULL;
  stream = fopen (path, "r");
  if (!stream) {
    perror (path);
    return 0;
  }
  while (getline (&line, &capacity, stream) >= 0) {
    char *cursor = line, *end;
    size_t width = 0;
    while (*cursor) {
      double value;
      while (isspace ((unsigned char)*cursor))
        ++cursor;
      if (!*cursor)
        break;
      errno = 0;
      value = strtod (cursor, &end);
      if (cursor == end || errno == ERANGE || !isfinite (value) ||
          (*end && !isspace ((unsigned char)*end)))
        goto done;
      if (used == count) {
        size_t next = count ? count * 2 : 128;
        double *expanded;
        if (next < count || next > SIZE_MAX / sizeof (double))
          goto done;
        expanded = realloc (values, next * sizeof (double));
        if (!expanded)
          goto done;
        values = expanded;
        count = next;
      }
      values[used++] = value;
      ++width;
      cursor = end;
    }
    if (!width)
      continue;
    if (!cols)
      cols = width;
    if (width != cols || rows == SIZE_MAX)
      goto done;
    ++rows;
  }
  if (ferror (stream) || !rows || !cols)
    goto done;
  if (ita_matrix_copy (values, rows, cols, out) != ITA_OK)
    goto done;
  ok = 1;
done:
  if (!ok)
    fprintf (stderr, "%s: expected a non-empty rectangular finite numeric matrix\n", path);
  free (values);
  free (line);
  if (fclose (stream) != 0) {
    ita_matrix_free (*out);
    *out = NULL;
    ok = 0;
  }
  return ok;
}

/* Write a full-precision rectangular matrix and report stream errors. */
int
text_matrix_write (const char *path, const double *x, size_t rows, size_t cols)
{
  FILE *stream = fopen (path, "w");
  int ok = 1;
  if (!stream) {
    perror (path);
    return 0;
  }
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j)
      if (fprintf (stream, "%s%.17g", j ? " " : "", x[i * cols + j]) < 0)
        ok = 0;
    if (fputc ('\n', stream) == EOF)
      ok = 0;
  }
  if (fclose (stream) != 0)
    ok = 0;
  if (!ok)
    fprintf (stderr, "%s: write failed\n", path);
  return ok;
}
