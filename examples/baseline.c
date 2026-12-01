/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file baseline.c
    \brief Correct each input row by AsLS using only <itauba/signal.h>.
    Usage: itauba-baseline input.txt corrected.txt baseline.txt [lambda] [asymmetry]
    Input/output: rectangular observation-by-channel text matrices without headers.
    The NULL axis selects channel indices; AsLS also penalises index differences.
    Numeric outputs are independent of input; this example subtracts into its own
    input buffer only after the baseline call. A limit/increase writes diagnostic
    iterates and exits 2; errors exit 1, success 0. See docs/examples.md. */
#include "itauba/signal.h"
#include "text_matrix.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Parse only example I/O/options here; the numerical call owns its baseline copy. */
int
main (int argc, char **argv)
{
  ita_matrix *input = NULL, *baseline = NULL;
  ita_report *reports = NULL;
  ita_baseline_options options = ita_baseline_default ();
  ita_status status;
  int code = 1;
  if (argc < 4 || argc > 6) {
    fprintf (stderr, "Usage: %s input.txt corrected.txt baseline.txt [lambda] [asymmetry]\n",
             argv[0]);
    return 1;
  }
  for (int i = 4; i < argc; ++i) {
    char *end;
    double value;
    errno = 0;
    value = strtod (argv[i], &end);
    if (errno || !*argv[i] || *end || !isfinite (value) || value <= 0 || (i == 5 && value >= 1)) {
      fprintf (stderr, "Require finite lambda>0 and 0<asymmetry<1\n");
      return 1;
    }
    if (i == 4)
      options.lambda = value;
    else
      options.asymmetry = value;
  }
  if (!text_matrix_read (argv[1], &input))
    return 1;
  reports = calloc (input->rows, sizeof (*reports));
  if (!reports)
    goto done;
  status = ita_baseline (input->data, input->rows, input->cols, NULL, &options, &baseline, reports);
  if (!baseline) {
    fprintf (stderr, "AsLS: %s\n", ita_status_string (status));
    goto done;
  }
  for (size_t i = 0; i < input->rows; ++i) {
    fprintf (stderr, "row %zu: stop=%d iterations=%zu objective=%.17g\n", i, (int)reports[i].reason,
             reports[i].iterations, reports[i].objective);
    for (size_t j = 0; j < input->cols; ++j)
      input->data[i * input->cols + j] -= baseline->data[i * input->cols + j];
  }
  if (!text_matrix_write (argv[2], input->data, input->rows, input->cols) ||
      !text_matrix_write (argv[3], baseline->data, baseline->rows, baseline->cols))
    goto done;
  code = status == ITA_OK ? 0 : 2;
  if (status != ITA_OK)
    fprintf (stderr, "AsLS: %s; final iterates written\n", ita_status_string (status));
done:
  free (reports);
  ita_matrix_free (baseline);
  ita_matrix_free (input);
  return code;
}
