/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file workflow.c
    \brief A minimal correction -> reference selection -> fixed-fitting pipeline.
    Three task headers correspond to three requested operations. None needs an
    explicit core include or a Bayesian header. Inputs are ordinary borrowed
    arrays: X has n=4 observations and p=7 channels; k=2 references are selected.
    Rubberband is appropriate for this constructed linear-baseline example, not
    a general baseline recommendation. Every intermediate independently owns its
    storage. Component order follows selected row IDs; no physical purity is
    inferred from selection. Run itauba-workflow without arguments. */
#include "itauba/signal.h"
#include "itauba/analysis.h"
#include "itauba/unmix.h"
#include <stdio.h>

/* Build a reproducible toy matrix, then retain and destroy each stage explicitly. */
int
main (void)
{
  const size_t n = 4, p = 7, k = 2;
  const double signals[] = {0, 1, 3, 1, 0, 0, 0, 0, 0, 0, 1, 3, 1, 0};
  const double contributions[] = {1, 0, 0, 1, .25, .75, .7, .3};
  double x[28];
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      x[i * p + j] = 2 + .1 * j + contributions[i * k] * signals[j] +
                     contributions[i * k + 1] * signals[p + j];

  ita_matrix *corrected = NULL;
  ita_extract_result *references = NULL;
  ita_unmix_result *fit = NULL;
  ita_baseline_options baseline = ita_baseline_default ();
  baseline.method = ITA_BASELINE_RUBBERBAND;

  /* signal.h: correct each row. Do not shift or clip signed residuals. */
  ita_status status = ita_baseline_correct (x, n, p, NULL, &baseline, &corrected, NULL);
  if (status != ITA_OK)
    goto done;

  /* analysis.h: select observed rows, retaining their identity and values. */
  status = ita_extract (corrected->data, n, p, k, ITA_ATGP, NULL, &references);
  if (status != ITA_OK)
    goto done;

  /* unmix.h: fit against those k*p references, not a dataset or image object. */
  status = ita_fit (corrected->data, n, p, references->signals->data, k, ITA_NNLS, NULL, &fit);
  if (status != ITA_OK)
    goto done;
  printf ("Selected corrected rows %zu and %zu; RSS=%.8g\n", references->indices[0],
          references->indices[1], fit->report.objective);
  for (size_t i = 0; i < n; ++i)
    printf ("A[%zu] = %.6g %.6g\n", i, fit->a->data[i * k], fit->a->data[i * k + 1]);
done:
  if (status != ITA_OK)
    fprintf (stderr, "workflow: %s\n", ita_status_string (status));
  /* Also destroy non-NULL diagnostic iterates after a limited optimisation. */
  ita_unmix_result_free (fit);
  ita_extract_free (references);
  ita_matrix_free (corrected);
  return status == ITA_OK ? 0 : 1;
}
