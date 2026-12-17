/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
#include <itauba/model.h>
#include <curupixa/status.h>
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

static void
new_unmixing_methods (void)
{
  const double x[] = {2, 4, 2, 4, 8, 4};
  const double reference[] = {1, 2, 1};
  const ita_model_method methods[] = {ITA_MODEL_HUBER_MCR, ITA_MODEL_SMOOTH_MCR, ITA_MODEL_POISSON_NMF};
  const char *names[] = {"huber_mcr", "smooth_mcr", "poisson_nmf"};
  ita_huber_mcr_options huber = ita_huber_mcr_options_default ();
  ita_smooth_mcr_options smooth = ita_smooth_mcr_options_default ();
  ita_poisson_options poisson = ita_poisson_options_default ();
  huber.mcr.fixed_count = smooth.mcr.fixed_count = poisson.fixed_count = 1;
  huber.mcr.fixed = smooth.mcr.fixed = poisson.fixed = reference;
  const ita_model_parameters parameters[] = {{.huber_mcr = &huber}, {.smooth_mcr = &smooth}, {.poisson_nmf = &poisson}};
  for (size_t j = 0; j < sizeof (methods) / sizeof (methods[0]); ++j) {
    const ita_model_info *info = ita_model_get (methods[j]);
    assert (info && info->available && strcmp (names[j], info->name) == 0);
    ita_model_request request = ita_model_request_default (methods[j]);
    request.x = x;
    request.rows = 2;
    request.cols = 3;
    request.components = 1;
    ita_model_result *result = NULL;
    ita_status status = ita_model_run (&request, &result);
    assert ((status == ITA_OK || status == ITA_CONVERGENCE) && result);
    assert (result->kind == ITA_MODEL_RESULT_UNMIX && result->method == methods[j]);
    ita_model_result_free (result);
    status = ita_model_run_with_parameters (&request, &parameters[j], &result);
    assert ((status == ITA_OK || status == ITA_CONVERGENCE) && result);
    assert (result->report.objective == result->value.unmix->report.objective);
    assert (memcmp (result->value.unmix->s->data, reference, sizeof (reference)) == 0);
    ita_model_result_free (result);
  }

  ita_model_request difference = request_for (ITA_MODEL_DIFFERENCE);
  ita_model_result *result = NULL;
  assert (ita_model_run_with_parameters (&difference, parameters, &result) == ITA_INVALID && !result);
}

static void
student_t_dispatch (void)
{
  const double y[] = {6}, observation[] = {1}, scale[] = {1}, mean[] = {2}, variance[] = {0};
  const ita_kalman_model model = {.states = 1, .observation = observation, .measurement_covariance = scale,
                                  .initial_mean = mean, .initial_covariance = variance};
  ita_model_request request = ita_model_request_default (ITA_MODEL_STUDENT_T_FILTER);
  request.x = y;
  request.rows = request.cols = 1;
  request.options.kalman.model = &model;
  ita_model_result *result = NULL;
  assert (ita_model_run (&request, &result) == ITA_OK && result);
  assert (result->kind == ITA_MODEL_RESULT_STUDENT_T_FILTER);
  assert (fabs (result->value.student_t_filter->filtered_mean[0] - 2) < 1e-12);
  ita_model_result_free (result);

  ita_student_t_filter_options options = ita_student_t_filter_default ();
  options.particles = 32;
  const ita_model_parameters parameters = {.student_t_filter = &options};
  assert (ita_model_run_with_parameters (&request, &parameters, &result) == ITA_OK && result);
  assert (result->value.student_t_filter->particles == 32);
  assert (result->value.student_t_filter->observed_count[0] == 1);
  ita_model_result_free (result);
}

struct model_log {
  unsigned counts[CRPX_ERROR_INCREASE + 1];
  int reenter;
};

static void
record_model_log (void *user_data, crpx_status status, const char *file, int line, const char *function)
{
  struct model_log *log = user_data;
  assert (status >= CRPX_OK && status <= CRPX_ERROR_INCREASE && file && *file && line > 0 && function && *function);
  ++log->counts[status];
  if (status == CRPX_ERROR_CONVERGENCE && log->reenter) {
    /* A nested operation still runs, while its diagnostic leaves the outer failure in place. */
    log->reenter = 0;
    ita_model_result *result = NULL;
    assert (ita_model_run (NULL, &result) == ITA_INVALID && !result);
    ita_model_request request = request_for (ITA_MODEL_DIFFERENCE);
    assert (ita_model_run (&request, &result) == ITA_OK && result);
    assert (crpx_status_last_error () == CRPX_ERROR_CONVERGENCE);
    ita_model_result_free (result);
  }
}

static void
dispatch_diagnostics (void)
{
  struct model_log log = {0}, temporary = {0};
  crpx_status_handler original = crpx_status_set_handler (record_model_log, &log);
  crpx_status_clear_error ();
  ita_model_request difference = request_for (ITA_MODEL_DIFFERENCE);
  ita_model_result *result = NULL;
  assert (ita_model_run (&difference, &result) == ITA_OK && result);
  assert (log.counts[CRPX_OK] == 1 && crpx_status_last_error () == CRPX_OK);
  ita_model_result_free (result);

  ita_model_request asls = request_for (ITA_MODEL_ASLS);
  ita_baseline_options options = ita_baseline_options_for (ITA_BASELINE_ASLS);
  options.control = (ita_control){1, 0, 0};
  asls.options.baseline.parameters = &options;
  log.reenter = 1;
  assert (ita_model_run (&asls, &result) == ITA_CONVERGENCE);
  assert (result && result->row_reports[0].reason == ITA_STOP_LIMIT);
  assert (!log.reenter && log.counts[CRPX_ERROR_CONVERGENCE] == 1);
  assert (log.counts[CRPX_OK] == 1 && log.counts[CRPX_ERROR_INVALID_ARGUMENT] == 0);
  assert (crpx_status_last_error () == CRPX_ERROR_CONVERGENCE);
  ita_model_result_free (result);

  crpx_status_handler previous = crpx_status_set_handler (record_model_log, &temporary);
  assert (previous.callback == record_model_log && previous.user_data == &log);
  assert (ita_model_run (NULL, &result) == ITA_INVALID && !result);
  assert (temporary.counts[CRPX_ERROR_INVALID_ARGUMENT] == 1);
  assert (log.counts[CRPX_ERROR_INVALID_ARGUMENT] == 0);
  crpx_status_handler replaced = crpx_status_set_handler (previous.callback, previous.user_data);
  assert (replaced.callback == record_model_log && replaced.user_data == &temporary);

  assert (ita_model_run (&difference, &result) == ITA_OK && result);
  assert (log.counts[CRPX_OK] == 2 && temporary.counts[CRPX_OK] == 0);
  assert (crpx_status_last_error () == CRPX_ERROR_INVALID_ARGUMENT);
  ita_model_result_free (result);

  ita_model_request huber = request_for (ITA_MODEL_HUBER_MCR);
  huber.components = 1;
  ita_huber_mcr_options robust = ita_huber_mcr_options_default ();
  robust.delta = 0;
  const ita_model_parameters parameters = {.huber_mcr = &robust};
  assert (ita_model_run_with_parameters (&huber, &parameters, &result) == ITA_INVALID && !result);
  assert (log.counts[CRPX_ERROR_INVALID_ARGUMENT] == 1);
  crpx_status_clear_error ();
  assert (crpx_status_last_error () == CRPX_OK);

  crpx_status_handler disabled = crpx_status_set_handler (NULL, NULL);
  assert (disabled.callback == record_model_log && disabled.user_data == &log);
  assert (ita_model_run (&difference, &result) == ITA_OK && result);
  ita_model_result_free (result);
  assert (ita_model_run (NULL, &result) == ITA_INVALID && !result);
  assert (log.counts[CRPX_OK] == 2 && log.counts[CRPX_ERROR_INVALID_ARGUMENT] == 1);
  assert (crpx_status_last_error () == CRPX_ERROR_INVALID_ARGUMENT);
  crpx_status_clear_error ();
  crpx_status_set_handler (original.callback, original.user_data);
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
  new_unmixing_methods ();
  student_t_dispatch ();
  dispatch_diagnostics ();

  ita_model_request request = request_for ((ita_model_method)ita_model_count ());
  ita_model_result *result = NULL;
  assert (ita_model_run (&request, &result) == ITA_INVALID && result == NULL);
  ita_model_result_free (NULL);
  return 0;
}
