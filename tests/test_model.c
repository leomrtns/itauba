/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include <itauba/model.h>
#include <assert.h>
#include <math.h>
#include <string.h>

static const double spectra[] = {2, 1, 3, 2, 1, 1, 3, 1, 2, 2, 3, 4, 4, 4, 3, 5, 5, 7, 6, 4};

static ita_model_request
request_for (ita_model_method method)
{
  ita_model_request request = ita_model_request_default (method);
  request.x = spectra;
  request.rows = 4;
  request.cols = 5;
  return request;
}

static void
baseline_dispatch (void)
{
  for (ita_model_method method = ITA_MODEL_ASLS; method <= ITA_MODEL_AIRPLS; ++method) {
    const ita_baseline_method methods[] = {ITA_BASELINE_ASLS, ITA_BASELINE_ARPLS, ITA_BASELINE_AIRPLS};
    ita_model_request request = request_for (method);
    ita_model_result *result = NULL;
    ita_matrix *expected = NULL;
    ita_report reports[4];
    ita_baseline_options opt = ita_baseline_options_for (methods[method - ITA_MODEL_ASLS]);
    assert (ita_model_run (&request, &result) == ita_baseline_correct (spectra, 4, 5, NULL, &opt, &expected, reports));
    assert (result && result->kind == ITA_MODEL_RESULT_MATRIX && result->row_report_count == 4);
    for (size_t i = 0; i < 20; ++i) assert (result->value.matrix->data[i] == expected->data[i]);
    assert (result->row_reports[0].iterations == reports[0].iterations);
    ita_matrix_free (expected);
    ita_model_result_free (result);

    opt.control = (ita_control){1, 0, 0};
    request.options.baseline.parameters = &opt;
    request.options.baseline.estimate = 1;
    assert (ita_model_run (&request, &result) == ITA_CONVERGENCE);
    assert (result && result->row_reports[0].reason == ITA_STOP_LIMIT);
    assert (result->row_reports[0].iterations == 1);
    ita_model_result_free (result);
  }
}

static void
fit_dispatch (void)
{
  ita_model_result *result = NULL;
  const double response[] = {4, 2, 6, 10};
  ita_model_request request = request_for (ITA_MODEL_PLS1);
  request.components = 2;
  request.options.pls1_response = response;
  assert (ita_model_run (&request, &result) == ITA_OK);
  assert (result->kind == ITA_MODEL_RESULT_PLS1 && result->report.objective < 1e-25);
  ita_matrix *predicted = NULL;
  assert (ita_pls1_predict (result->value.pls1, spectra, 4, &predicted) == ITA_OK);
  assert (fabs (predicted->data[3] - 10) < 1e-12);
  ita_matrix_free (predicted);
  ita_model_result_free (result);

  request.method = ITA_MODEL_NNLS;
  request.options.fit.references = spectra;
  assert (ita_model_run (&request, &result) == ITA_OK);
  assert (result->kind == ITA_MODEL_RESULT_UNMIX && result->report.objective < 1e-25);
  ita_model_result_free (result);

  ita_ridge_mcr_options ridge = ita_ridge_mcr_options_default ();
  ridge.mcr.fixed = spectra;
  ridge.mcr.fixed_count = 2;
  request.method = ITA_MODEL_RIDGE_MCR;
  request.options.ridge_mcr = &ridge;
  assert (ita_model_run (&request, &result) == ITA_OK);
  assert (result->value.unmix->s->data[4] == spectra[4]);
  assert (result->report.objective > 0);
  ita_model_result_free (result);
}

static void
optional_dispatch (void)
{
  ita_model_request request = request_for (ITA_MODEL_BAYES);
  request.components = 1;
  ita_bayes_options options = {0};
  options.samples = options.thin = options.chains = 1;
  options.seed = 4;
  options.rate_a = options.rate_s = options.noise_shape = options.noise_scale = 1;
  request.options.bayes.parameters = &options;
  ita_model_result *result = NULL;
  if (ita_model_get (ITA_MODEL_BAYES)->available) {
    assert (ita_model_run (&request, &result) == ITA_OK);
    assert (result->kind == ITA_MODEL_RESULT_BAYES && result->value.bayes->samples == 1);
    ita_model_result_free (result);
  } else {
    assert (ita_model_run (&request, &result) == ITA_INVALID && !result);
  }
}

int
main (void)
{
  for (size_t i = 0; i < ita_model_count (); ++i) {
    const ita_model_info *info = ita_model_get (i);
    assert (info && (size_t)info->method == i && info->name && *info->name);
    for (size_t j = 0; j < i; ++j) assert (strcmp (info->name, ita_model_get (j)->name) != 0);
  }
  assert (ita_model_get (ita_model_count ()) == NULL);
  baseline_dispatch ();
  fit_dispatch ();
  optional_dispatch ();

  ita_model_request request = request_for ((ita_model_method)ita_model_count ());
  ita_model_result *result = NULL;
  assert (ita_model_run (&request, &result) == ITA_INVALID && result == NULL);
  ita_model_result_free (NULL);
  return 0;
}
