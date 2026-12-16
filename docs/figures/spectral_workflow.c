/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/* Generate the synthetic observations and predictions for the spectral tutorial. */
#include <itauba/model.h>
#include <math.h>
#include <stdio.h>

enum { channels = 161, training = 32, held_out = 12, rows = training + held_out, components = 2, shown = 12 };

/* Use peak positions and widths in the same units as the synthetic axis. */
static double
gaussian (double axis, double centre, double width)
{
  double offset = (axis - centre) / width;
  return exp (-0.5 * offset * offset);
}

/* Use numbered series with a shared CSV schema for the plotting script. */
static void
point (const char *series, double x, double y)
{
  printf ("%s,%.17g,%.17g\n", series, x, y);
}

int
main (void)
{
  double axis[channels], reference[components * channels], spectra[rows * channels];
  double response[rows], true_baseline[channels], true_signal[channels];
  ita_rng rng;
  ita_rng_seed (&rng, 2006);
  for (size_t j = 0; j < channels; ++j) {
    double coordinate = 400.0 + 5.0 * j;
    axis[j] = coordinate;
    reference[j] = gaussian (coordinate, 605, 24) + 0.42 * gaussian (coordinate, 945, 32);
    reference[channels + j] = 0.8 * gaussian (coordinate, 680, 29) + gaussian (coordinate, 1040, 24);
  }
  for (size_t i = 0; i < rows; ++i) {
    response[i] = 0.15 + 1.25 * ita_rng_uniform (&rng);
    double second_amount = 0.10 + 1.2 * ita_rng_uniform (&rng);
    double offset = 0.15 + 0.08 * ita_rng_uniform (&rng);
    double slope = 0.06 + 0.15 * ita_rng_uniform (&rng);
    for (size_t j = 0; j < channels; ++j) {
      double u = (axis[j] - axis[0]) / (axis[channels - 1] - axis[0]);
      double baseline = offset + slope * u + 0.2 * (u - 0.6) * (u - 0.6);
      double signal = response[i] * reference[j] + second_amount * reference[channels + j];
      spectra[i * channels + j] = baseline + signal + 0.007 * ita_rng_normal (&rng);
      if (i == shown) {
        true_baseline[j] = baseline;
        true_signal[j] = signal;
      }
    }
  }

  int exit_code = 1;
  ita_model_result *corrected = NULL, *estimated = NULL, *mixture = NULL, *calibration = NULL;
  ita_matrix *prediction = NULL;
  ita_model_request request = ita_model_request_default (ITA_MODEL_ARPLS);
  request.x = spectra;
  request.rows = rows;
  request.cols = channels;
  request.axis = axis;
  ita_baseline_options baseline = ita_baseline_options_for (ITA_BASELINE_ARPLS);
  baseline.lambda = 5e4;
  baseline.control.max_iter = 200;
  baseline.control.rel_tol = 0.005;
  request.options.baseline.parameters = &baseline;
  ita_status status = ita_model_run (&request, &corrected);
  if (status != ITA_OK) goto done;

  request.x = spectra + shown * channels;
  request.rows = 1;
  request.options.baseline.estimate = 1;
  status = ita_model_run (&request, &estimated);
  if (status != ITA_OK) goto done;

  /* Anchor the first spectrum to a reference and initialise the second at a shifted peak shape. */
  double initial[components * channels];
  for (size_t j = 0; j < channels; ++j) {
    initial[j] = reference[j];
    initial[channels + j] = 0.8 * gaussian (axis[j], 690, 31) + gaussian (axis[j], 1050, 27);
  }
  ita_ridge_mcr_options ridge = ita_ridge_mcr_options_default ();
  ridge.mcr.nonnegative = 0;
  ridge.mcr.fixed_count = 1;
  ridge.mcr.fixed = reference;
  ridge.mcr.initial_s = initial;
  ridge.mcr.control.rel_tol = 1e-4;
  ridge.mcr.control.max_iter = 500;
  ridge.lambda_a = 0.03;
  ridge.lambda_s = 0.03;
  request = ita_model_request_default (ITA_MODEL_RIDGE_MCR);
  request.x = corrected->value.matrix->data;
  request.rows = training;
  request.cols = channels;
  request.components = components;
  request.options.ridge_mcr = &ridge;
  status = ita_model_run (&request, &mixture);
  if (status != ITA_OK) goto done;

  request = ita_model_request_default (ITA_MODEL_PLS1);
  request.x = corrected->value.matrix->data;
  request.rows = training;
  request.cols = channels;
  request.components = 2;
  request.options.pls1_response = response;
  status = ita_model_run (&request, &calibration);
  if (status != ITA_OK) goto done;
  status = ita_pls1_predict (calibration->value.pls1, request.x + training * channels, held_out, &prediction);
  if (status != ITA_OK) goto done;

  printf ("series,x,y\n");
  for (size_t j = 0; j < channels; ++j) {
    double value = corrected->value.matrix->data[shown * channels + j];
    point ("observed", axis[j], spectra[shown * channels + j]);
    point ("true_baseline", axis[j], true_baseline[j]);
    point ("estimated_baseline", axis[j], estimated->value.matrix->data[j]);
    point ("corrected", axis[j], value);
    point ("true_signal", axis[j], true_signal[j]);
    point ("mcr_reconstruction", axis[j], value - mixture->value.unmix->residual->data[shown * channels + j]);
  }
  for (size_t i = 0; i < held_out; ++i)
    point ("held_out_prediction", response[training + i], prediction->data[i]);
  exit_code = 0;
done:
  if (status != ITA_OK) fprintf (stderr, "%d: %s\n", (int) request.method, ita_status_string (status));
  ita_matrix_free (prediction);
  ita_model_result_free (calibration);
  ita_model_result_free (mixture);
  ita_model_result_free (estimated);
  ita_model_result_free (corrected);
  return exit_code;
}
