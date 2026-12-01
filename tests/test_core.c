/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include "itauba/core.h"
#include "internal.h"
#include <assert.h>
#include <stdio.h>

int
main (void)
{
  /* A resolved direction plus unresolvable, mutually correlated subnormal columns used to exhaust Jacobi sweeps. This isolates the CI
     failure mode without depending on compiler-specific round-off from an exact rank-one fit. */
  const double tiny_columns[] = {1, 0, 0, 0, 1e-310, 1e-310, 0, 1e-310, 2e-310};
  double tu[9], ts[3], tv[9];
  ita_report tiny_report;
  assert (ita_svd (tiny_columns, 3, 3, tu, ts, tv, NULL, &tiny_report) == ITA_OK);
  assert (ts[0] == 1 && ts[1] == 0 && ts[2] == 0);
  assert (tiny_report.reason == ITA_STOP_RELATIVE);
  /* The threshold is relative, not an absolute signal-amplitude cutoff. */
  const double small_diagonal[] = {1e-200, 0, 0, 2e-200};
  assert (ita_svd (small_diagonal, 2, 2, tu, ts, tv, NULL, NULL) == ITA_OK);
  assert (fabs (ts[0] / 2e-200 - 1) < 1e-14 && fabs (ts[1] / 1e-200 - 1) < 1e-14);
  const double resolved_diagonal[] = {1, 0, 0, 1e-12};
  assert (ita_svd (resolved_diagonal, 2, 2, tu, ts, tv, NULL, NULL) == ITA_OK);
  assert (fabs (ts[1] / 1e-12 - 1) < 1e-14);
  double a[] = {1, 0, 1, 1, 1, 2, 1, 3}, y[] = {1, 3, 5, 7}, x[2];
  assert (ita_lstsq (a, 4, 2, y, x) == ITA_OK);
  assert (fabs (x[0] - 1) < 1e-13 && fabs (x[1] - 2) < 1e-13);
  double singular[] = {1, 2, 2, 4, 3, 6};
  assert (ita_lstsq (singular, 3, 2, y, x) == ITA_RANK);
  ita_matrix *matrix = NULL;
  assert (ita_matrix_new (SIZE_MAX, 2, &matrix) == ITA_OVERFLOW && !matrix);
  assert (ita_matrix_copy (a, 4, 2, &matrix) == ITA_OK);
  matrix->data[0] = 20;
  assert (a[0] == 1);
  ita_matrix_free (matrix);
  double u[8], s[2], vt[4];
  assert (ita_svd (a, 4, 2, u, s, vt, NULL, NULL) == ITA_OK);
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 2; ++j) {
      double v = 0;
      for (size_t k = 0; k < 2; ++k) v += u[i * 2 + k] * s[k] * vt[k * 2 + j];
      assert (fabs (v - a[i * 2 + j]) < 1e-12);
    }
  double wide[] = {1, 2, 3, 4, 5, 6}, uw[4], sw[2], vw[6];
  assert (ita_svd (wide, 2, 3, uw, sw, vw, NULL, NULL) == ITA_OK);
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 3; ++j) {
      double v = 0;
      for (size_t k = 0; k < 2; ++k) v += uw[i * 2 + k] * sw[k] * vw[k * 3 + j];
      assert (fabs (v - wide[i * 3 + j]) < 1e-12);
    }
  ita_rng rng, other;
  ita_rng_seed (&rng, 0);
  ita_rng_seed (&other, 0);
  for (size_t i = 0; i < 1000; ++i) {
    double v = ita_rng_uniform (&rng);
    assert (v > 0 && v < 1 && v == ita_rng_uniform (&other));
  }
  double sum = 0, sum2 = 0;
  for (size_t i = 0; i < 100000; ++i) {
    double v = ita_rng_trunc_normal (&rng, 0, 1);
    assert (v >= 0);
    sum += v;
    sum2 += v * v;
  }
  assert (fabs (sum / 100000 - sqrt (2 / 3.141592653589793)) < 0.01 && fabs (sum2 / 100000 - 1) < 0.02);
  for (size_t i = 0; i < 1000; ++i) assert (ita_rng_trunc_normal (&rng, -40, 1) >= 0);
  puts ("core: QR, rank, ownership, SVD tall/wide, local RNG and half-normal moments passed");
  return 0;
}
