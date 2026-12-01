/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file bayes_uncertainty.c
    \brief Distinguish a joint posterior from conditional optimisation sensitivity.
    Run itauba-bayes_uncertainty without arguments; the small synthetic arrays are
    embedded to expose their n=2, p=7, k=1 dimensions. bayes.h fits the joint model,
    uncertainty.h summarises/propagates its complete draws, and unmix.h is needed
    only because the callback below refits NNLS. Each source could instead live
    in its own translation unit with only the header it uses. Printed intervals
    serve different estimands; they are not interchangeable posterior intervals.
    The short example omits a mixing assessment; see docs/uncertainty.md. */
#include "itauba/bayes.h"
#include "itauba/unmix.h"
#include "itauba/uncertainty.h"
#include <stdio.h>
typedef struct {
  const double *x, *s;
  size_t components;
} fit_context;
/* A callback borrows one baseline draw, owns temporary corrected values, and
   writes the caller-provided coefficient vector without retaining it. */
static ita_status
refit (const double *baseline, size_t n, size_t p, void *context, double *a, size_t size)
{
  fit_context *c = context;
  if (size != n * c->components)
    return ITA_INVALID;
  ita_matrix *corrected = NULL;
  ita_status status = ita_matrix_copy (c->x, n, p, &corrected);
  if (status != ITA_OK)
    return status;
  for (size_t i = 0; i < n * p; ++i)
    corrected->data[i] -= baseline[i];
  ita_report report;
  status = ita_fit_into (corrected->data, n, p, c->s, c->components, ITA_NNLS, NULL, a, &report);
  ita_matrix_free (corrected);
  return status;
}
/* Compare joint posterior draws with a separate conditional refitting functional. */
int
main (void)
{
  const double s[] = {0, 0, 1, 3, 1, 0, 0}, x[] = {1, 1, 3, 7, 3, 1, 1, 2, 2, 3, 5, 3, 2, 2};
  const double threshold[] = {1, 1};
  ita_bayes_options options = ita_bayes_options_default ();
  options.samples = 2000;
  options.warmup = 1000;
  options.chains = 2;
  options.fixed_variance = .04;
  options.baseline_lambda = 500;
  options.baseline_ridge = .1;
  options.rate_a = .1;
  options.seed = 41;
  ita_bayes_result *posterior = NULL;
  ita_matrix *conditional = NULL;
  ita_draw_summary *joint = NULL, *sensitivity = NULL;
  ita_status status = ita_bayes_fit (x, 2, 7, 1, s, 1, NULL, &options, &posterior);
  if (status != ITA_OK)
    goto done;
  size_t draws = posterior->chains * posterior->samples;
  fit_context context = {x, s, 1};
  status = ita_draw_propagate (posterior->baseline, draws, 2, 7, 2, refit, &context, &conditional);
  if (status != ITA_OK)
    goto done;
  status = ita_draw_summarise (posterior->a, draws, 2, .025, .975, threshold, &joint);
  if (status != ITA_OK)
    goto done;
  status = ita_draw_summarise (conditional->data, draws, 2, .025, .975, threshold, &sensitivity);
  if (status != ITA_OK)
    goto done;
  for (size_t i = 0; i < 2; ++i) {
    printf ("row %zu joint posterior A: median %.6g, 95%% interval [%.6g, %.6g], Pr(A>1)=%.6g\n", i,
            joint->median[i], joint->lower[i], joint->upper[i], joint->exceedance[i]);
    printf ("row %zu NNLS sensitivity to baseline draws: median %.6g, interval [%.6g, %.6g]\n", i,
            sensitivity->median[i], sensitivity->lower[i], sensitivity->upper[i]);
  }
done:
  if (status != ITA_OK)
    fprintf (stderr, "uncertainty example: %s\n", ita_status_string (status));
  ita_draw_summary_free (joint);
  ita_draw_summary_free (sensitivity);
  ita_matrix_free (conditional);
  ita_bayes_result_free (posterior);
  return status == ITA_OK ? 0 : 1;
}
