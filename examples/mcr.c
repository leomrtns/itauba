/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file mcr.c
    \brief Factor an input matrix using only <itauba/unmix.h>.
    Usage: itauba-mcr input.txt k A.txt S.txt residual.txt [nonnegative|signed|closure] [seed]
    Input X is n*p; output A is n*k, S k*p and signed residual n*p, all text.
    Nonnegative is the default and requires nonnegative X; signed is explicit.
    Closure constrains each A row during fitting. A local seed controls the
    initial signals; compare several starts. Limits/increases retain written
    factors and exit 2; failures exit 1, success 0. No analysis/Bayesian header
    or image object is needed. See docs/examples.md. */
#include "itauba/unmix.h"
#include "text_matrix.h"
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keep file handling outside factorisation and preserve diagnostic results on limits. */
int
main (int argc, char **argv)
{
  ita_matrix *input = NULL;
  ita_unmix_result *result = NULL;
  ita_mcr_options options = ita_mcr_options_default ();
  ita_status status;
  unsigned long long parsed;
  size_t components;
  char *end;
  int code = 1;
  if (argc < 6 || argc > 8) {
    fprintf (stderr,
             "Usage: %s input.txt components A.txt S.txt residual.txt [nonnegative|signed|closure] "
             "[seed]\n",
             argv[0]);
    return 1;
  }
  errno = 0;
  parsed = strtoull (argv[2], &end, 10);
  if (errno || !*argv[2] || *argv[2] == '-' || *end || !parsed || parsed > SIZE_MAX) {
    fprintf (stderr, "components must be a positive integer\n");
    return 1;
  }
  components = (size_t)parsed;
  if (argc >= 7) {
    if (!strcmp (argv[6], "signed"))
      options.nonnegative = 0;
    else if (!strcmp (argv[6], "closure"))
      options.closure = 1;
    else if (strcmp (argv[6], "nonnegative")) {
      fprintf (stderr, "Unknown fitting constraint: %s\n", argv[6]);
      return 1;
    }
  }
  if (argc == 8) {
    errno = 0;
    parsed = strtoull (argv[7], &end, 10);
    if (errno || !*argv[7] || *argv[7] == '-' || *end || parsed > UINT64_MAX) {
      fprintf (stderr, "seed must be an unsigned 64-bit integer\n");
      return 1;
    }
    options.seed = (uint64_t)parsed;
  }
  options.control.max_iter = 1000;
  if (!text_matrix_read (argv[1], &input))
    return 1;
  status = ita_mcr (input->data, input->rows, input->cols, components, &options, &result);
  if (!result) {
    fprintf (stderr, "MCR: %s\n", ita_status_string (status));
    goto done;
  }
  fprintf (stderr, "MCR: %s; stop=%d iterations=%zu RSS=%.17g\n", ita_status_string (status),
           (int)result->report.reason, result->report.iterations, result->report.objective);
  if (!text_matrix_write (argv[3], result->a->data, result->a->rows, result->a->cols) ||
      !text_matrix_write (argv[4], result->s->data, result->s->rows, result->s->cols) ||
      !text_matrix_write (argv[5], result->residual->data, result->residual->rows,
                          result->residual->cols))
    goto done;
  code = status == ITA_OK ? 0 : 2;
done:
  ita_unmix_result_free (result);
  ita_matrix_free (input);
  return code;
}
