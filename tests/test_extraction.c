/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/extraction.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void
check_vertices (const double *x, size_t p, const ita_extract_result *fit)
{
  assert (fit && fit->signals->rows == 3 && fit->signals->cols == p);
  for (size_t i = 0; i < 3; i++) {
    assert (fit->indices[i] < 3);
    for (size_t j = 0; j < i; j++) assert (fit->indices[i] != fit->indices[j]);
    for (size_t j = 0; j < p; j++) assert (fit->signals->data[i * p + j] == x[fit->indices[i] * p + j]);
  }
}

static void
vca_checks (void)
{
  /* All non-vertices are strict barycentric mixtures of the observed triangle. The three pure rows are known without another numerical
     extraction. */
  const double x[] = {1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, .2, .6, 1.5, 0, .4, .8, .6, 0, .2, 1.2, .6, 0};
  ita_extract_result *fit = NULL, *repeated = NULL;
  ita_vca_diagnostics diagnostics;
  ita_vca_options options = ita_vca_options_default ();
  options.seed = 137;
  for (ita_vca_branch branch = ITA_VCA_AUTO; branch <= ITA_VCA_HIGH_SNR; branch++) {
    options.branch = branch;
    assert (ita_vca (x, 6, 4, 3, &options, &fit, &diagnostics) == ITA_OK);
    check_vertices (x, 4, fit);
    assert (diagnostics.branch == (branch == ITA_VCA_AUTO ? ITA_VCA_HIGH_SNR : branch));
    assert (fit->report.reason == ITA_STOP_DIRECT && fit->report.iterations == 3);
    assert (ita_vca (x, 6, 4, 3, &options, &repeated, NULL) == ITA_OK);
    assert (!memcmp (fit->indices, repeated->indices, 3 * sizeof (size_t)));
    ita_extract_free (fit);
    ita_extract_free (repeated);
  }
  /* A high-SNR projective extraction is invariant to positive row illumination. New row amplitudes still describe the same three conic
     extreme rays. */
  double illuminated[24];
  const double amplitude[] = {2, .2, 4, 3, 1, .8};
  for (size_t i = 0; i < 6; i++)
    for (size_t j = 0; j < 4; j++) illuminated[i * 4 + j] = x[i * 4 + j] * amplitude[i];
  options.branch = ITA_VCA_HIGH_SNR;
  assert (ita_vca (illuminated, 6, 4, 3, &options, &fit, &diagnostics) == ITA_OK);
  check_vertices (illuminated, 4, fit);
  ita_extract_free (fit);
  /* Isotropic variation around a mean has known powers. With n=12,p=6,k=3: P_y=25, P_x=24.5, signal=12, noise=.5, so SNR=10log10(24). */
  double isotropic[72];
  for (size_t i = 0; i < 12; i++)
    for (size_t j = 0; j < 6; j++) isotropic[i * 6 + j] = 2 + (j == i / 2 ? (i % 2 ? -1 : 1) : 0);
  options.branch = ITA_VCA_AUTO;
  assert (ita_vca (isotropic, 12, 6, 3, &options, &fit, &diagnostics) == ITA_OK);
  assert (diagnostics.branch == ITA_VCA_LOW_SNR);
  assert (fabs (diagnostics.snr_db - 10 * log10 (24)) < 1e-10);
  for (size_t i = 0; i < 3; i++)
    for (size_t j = 0; j < i; j++) assert (fit->indices[i] != fit->indices[j]);
  ita_extract_free (fit);
  const double line[] = {1, 2, 3, 2, 4, 6, 3, 6, 9, 4, 8, 12};
  for (ita_vca_branch branch = ITA_VCA_LOW_SNR; branch <= ITA_VCA_HIGH_SNR; branch++) {
    options.branch = branch;
    fit = NULL;
    assert (ita_vca (line, 4, 3, 3, &options, &fit, &diagnostics) == ITA_RANK && !fit);
  }
  const double zero[] = {0, 0, 0, 0};
  assert (ita_vca (zero, 2, 2, 1, NULL, &fit, NULL) == ITA_RANK && !fit);
  assert (ita_vca (x, 0, 4, 2, NULL, &fit, NULL) == ITA_INVALID && !fit);
  assert (ita_vca (x, 6, 4, 5, NULL, &fit, NULL) == ITA_INVALID && !fit);
  const double pole[] = {1, 0, 0, 1, 0, 0};
  options.branch = ITA_VCA_HIGH_SNR;
  assert (ita_vca (pole, 3, 2, 2, &options, &fit, NULL) == ITA_NUMERIC && !fit);
  const double hard[] = {1, 2, 4, 3, 1, 6, 7, 5, 2, 4, 2, 8};
  options.svd_control = (ita_control){1, 0, 1e-15};
  assert (ita_vca (hard, 4, 3, 2, &options, &fit, &diagnostics) == ITA_CONVERGENCE && !fit);
  assert (diagnostics.svd_report.reason == ITA_STOP_LIMIT);
}

static void
fippi_checks (void)
{
  /* Greatest energy seeds row 0. Its skewer first discovers row 2; row 2's skewer then discovers row 1. A third sweep adds no rows. Thus
     this is an independently calculated iterative example, rather than random PPI. */
  const double x[] = {3, 0, 0, 2.5, -1, 1, 1, 1};
  ita_fippi_options options = ita_fippi_options_default ();
  ita_extract_result *fit = NULL, *repeated = NULL;
  assert (ita_fippi (x, 4, 2, 1, &options, &fit) == ITA_OK);
  assert (fit->signals->rows == 3 && fit->report.iterations == 3);
  assert (fit->report.reason == ITA_STOP_RELATIVE && fit->report.objective == 3);
  assert (fit->indices[0] == 0 && fit->indices[1] == 2 && fit->indices[2] == 1);
  size_t count = 0;
  for (size_t i = 0; i < 4; i++) count += fit->counts[i];
  assert (count == 6);
  for (size_t i = 0; i < 3; i++)
    for (size_t j = 0; j < 2; j++) assert (fit->signals->data[i * 2 + j] == x[fit->indices[i] * 2 + j]);
  assert (ita_fippi (x, 4, 2, 1, &options, &repeated) == ITA_OK);
  assert (!memcmp (fit->indices, repeated->indices, 3 * sizeof (size_t)));
  ita_extract_free (repeated);
  ita_extract_free (fit);
  options.control = (ita_control){1, 0, 0};
  assert (ita_fippi (x, 4, 2, 1, &options, &fit) == ITA_CONVERGENCE && fit);
  assert (fit->signals->rows == 2 && fit->report.iterations == 1 && fit->report.reason == ITA_STOP_LIMIT);
  ita_extract_free (fit);
  options.control = (ita_control){10, 1, 0};
  assert (ita_fippi (x, 4, 2, 1, &options, &fit) == ITA_OK);
  assert (fit->report.reason == ITA_STOP_ABSOLUTE && fit->signals->rows == 2);
  ita_extract_free (fit);
  options.control = (ita_control){10, 0, 1};
  assert (ita_fippi (x, 4, 2, 1, &options, &fit) == ITA_OK);
  assert (fit->report.reason == ITA_STOP_RELATIVE && fit->signals->rows == 2);
  ita_extract_free (fit);
  const double line[] = {1, 2, 2, 4, 3, 6};
  assert (ita_fippi (line, 3, 2, 2, NULL, &fit) == ITA_RANK && !fit);
  assert (ita_fippi (x, 4, 2, 0, NULL, &fit) == ITA_INVALID && !fit);
  assert (ita_fippi (x, 4, 2, 3, NULL, &fit) == ITA_INVALID && !fit);
}

int
main (void)
{
  vca_checks ();
  fippi_checks ();
  puts ("extraction: VCA SNR branches, geometry, illumination and iterative FIPPI checks passed");
  return 0;
}
