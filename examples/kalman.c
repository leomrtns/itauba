/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file kalman.c
    \brief Independent Gaussian random walks using only <itauba/kalman.h>.
    Usage: itauba-kalman input.txt mean.txt variance.txt measurement_variance process_variance
   [smooth] Here rows are ordered time steps, unlike row-wise baseline correction; columns are
   simultaneous variables. F=H=I, Q=qI, R=rI, initial mean=0 and initial covariance=R are deliberate
   demonstration assumptions, not fitted parameters. Optional smooth uses all rows; otherwise output
   is causal filtered moments. Output variance.txt contains marginal diagonal variances, not full
   temporal covariance. Both outputs are n*p; see docs/kalman.md before interpreting them. */
#include "itauba/kalman.h"
#include "text_matrix.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Construct the explicit random-walk model, then write filtered or smoothed marginals. */
int
main (int argc, char **argv)
{
  ita_matrix *input = NULL, *identity = NULL, *q = NULL, *r = NULL;
  ita_kalman_result *filter = NULL;
  ita_kalman_smooth_result *smooth = NULL;
  double *initial_mean = NULL, variance[2];
  int code = 1;
  if ((argc != 6 && argc != 7) || (argc == 7 && strcmp (argv[6], "smooth"))) {
    fprintf (stderr,
             "Usage: %s input.txt mean.txt variance.txt measurement_variance process_variance "
             "[smooth]\n",
             argv[0]);
    return 1;
  }
  for (size_t i = 0; i < 2; ++i) {
    char *end;
    errno = 0;
    variance[i] = strtod (argv[4 + i], &end);
    if (errno || !*argv[4 + i] || *end || !isfinite (variance[i]) || variance[i] < 0 ||
        (!i && variance[i] == 0)) {
      fprintf (stderr, "Require finite measurement variance>0 and process variance>=0\n");
      return 1;
    }
  }
  if (!text_matrix_read (argv[1], &input))
    goto done;
  size_t n = input->rows, p = input->cols;
  if (ita_matrix_new (p, p, &identity) != ITA_OK || ita_matrix_new (p, p, &q) != ITA_OK ||
      ita_matrix_new (p, p, &r) != ITA_OK)
    goto done;
  initial_mean = calloc (p, sizeof (double));
  if (!initial_mean)
    goto done;
  for (size_t j = 0; j < p; ++j) {
    identity->data[j * p + j] = 1;
    q->data[j * p + j] = variance[1];
    r->data[j * p + j] = variance[0];
  }
  /* Zero strides reuse these model matrices at every time step. */
  ita_kalman_model model = {.states = p,
                            .transition = identity->data,
                            .observation = identity->data,
                            .process_covariance = q->data,
                            .measurement_covariance = r->data,
                            .initial_mean = initial_mean,
                            .initial_covariance = r->data};
  ita_status status = ita_kalman_filter (input->data, n, p, NULL, &model, &filter);
  if (status != ITA_OK) {
    fprintf (stderr, "Kalman: %s\n", ita_status_string (status));
    goto done;
  }
  const double *mean = filter->filtered_mean, *covariance = filter->filtered_covariance;
  if (argc == 7) {
    status = ita_kalman_smooth (filter, &smooth);
    if (status != ITA_OK) {
      fprintf (stderr, "Kalman smoother: %s\n", ita_status_string (status));
      goto done;
    }
    mean = smooth->mean;
    covariance = smooth->covariance;
  }
  fprintf (stderr, "Gaussian independent random walks: log marginal likelihood=%.17g\n",
           filter->log_likelihood);
  if (!text_matrix_write (argv[2], mean, n, p))
    goto done;
  for (size_t t = 0; t < n; ++t)
    for (size_t j = 0; j < p; ++j)
      input->data[t * p + j] = covariance[(t * p + j) * p + j];
  if (!text_matrix_write (argv[3], input->data, n, p))
    goto done;
  code = 0;
done:
  free (initial_mean);
  ita_matrix_free (input);
  ita_matrix_free (identity);
  ita_matrix_free (q);
  ita_matrix_free (r);
  ita_kalman_result_free (filter);
  ita_kalman_smooth_result_free (smooth);
  return code;
}
