/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file _models.c
   \brief Native CPython adapters for explicitly specified Bayesian and state-space models.

   The filter and extended sampler keep a native result for smoothing, sampling or prediction. Public arrays own separate copies. */
#include "native.h"

/* Reject misspelled controls rather than silently running a different model. */
static int
model_keys (PyObject *options, const char *const *names)
{
  if (!options || options == Py_None) return 1;
  if (!PyDict_Check (options)) { PyErr_SetString (PyExc_TypeError, "options/model must be a dictionary"); return 0; }
  Py_ssize_t position = 0;
  PyObject *key, *value;
  while (PyDict_Next (options, &position, &key, &value)) {
    const char *name = PyUnicode_Check (key) ? PyUnicode_AsUTF8 (key) : NULL;
    int known = 0;
    if (!name) { PyErr_SetString (PyExc_TypeError, "option names must be strings"); return 0; }
    for (size_t i = 0; names[i]; ++i) if (!strcmp (name, names[i])) { known = 1; break; }
    if (!known) { PyErr_Format (PyExc_TypeError, "unknown option '%s'", name); return 0; }
  }
  return 1;
}

/* Read a borrowed dictionary item, treating absent/None dictionaries uniformly. */
static PyObject *
model_option (PyObject *options, const char *name)
{
  return options && options != Py_None ? PyDict_GetItemString (options, name) : NULL;
}

/* Hold the argument during __index__, which can remove a dictionary entry. */
static int
seed_value (PyObject *item, uint64_t *value)
{
  if (!item) return 1;
  Py_INCREF (item);
  PyObject *index = PyNumber_Index (item);
  Py_DECREF (item);
  if (!index) return 0;
  unsigned long long converted = PyLong_AsUnsignedLongLong (index);
  Py_DECREF (index);
  if (PyErr_Occurred ()) return 0;
  *value = (uint64_t)converted;
  return 1;
}

#if ITAUBA_WITH_BAYES
/* Model-specific domain constraints remain enforced by the C implementation. */
static int
model_double (PyObject *options, const char *name, double *value)
{
  PyObject *item = model_option (options, name);
  if (!item) return 1;
  /* __float__ is arbitrary Python code, including dictionary mutation. */
  Py_INCREF (item);
  *value = PyFloat_AsDouble (item);
  Py_DECREF (item);
  return !PyErr_Occurred ();
}
#endif

/* Copy an optional array with a known entry count. The caller owns the copy. */
static int
model_array (PyObject *object, size_t count, itapy_input *input, const char *name)
{
  if (!itapy_optional_input (object, input, name)) return 0;
  if (input->data && input->count != count) {
    itapy_input_clear (input);
    PyErr_Format (PyExc_ValueError, "%s has the wrong number of entries", name);
    return 0;
  }
  return 1;
}

/* Add a copied matrix to the result dictionary. */
static int
model_matrix (PyObject *module, PyObject *result, const char *name, const double *data, size_t rows, size_t cols)
{
  return itapy_dict_set (result, name, data ? itapy_array (module, data, rows, cols) : Py_NewRef (Py_None));
}

/* Preserve the natural draw/tensor dimensions in the Python buffer protocol. */
static int
model_tensor (PyObject *module, PyObject *result, const char *name, const double *data, size_t ndim,
              const size_t *shape)
{
  return itapy_dict_set (result, name, data ? itapy_tensor (module, data, ndim, shape) : Py_NewRef (Py_None));
}

/* Capsule destruction calls exactly the matching library destructor. */
static void
kalman_capsule_free (PyObject *capsule)
{
  ita_kalman_result *filter = PyCapsule_GetPointer (capsule, "itauba.kalman_filter");
  if (filter) ita_kalman_result_free (filter);
  else PyErr_Clear ();
}

/* A retained native result is accepted only from the matching operation. */
static ita_kalman_result *
kalman_pointer (PyObject *result, PyObject **owner)
{
  PyObject *capsule = PyDict_Check (result) ? PyDict_GetItemString (result, "_native") : NULL;
  if (!capsule) { PyErr_SetString (PyExc_TypeError, "expected an unmodified kalman_filter result"); return NULL; }
  ita_kalman_result *filter = PyCapsule_GetPointer (capsule, "itauba.kalman_filter");
  if (filter) { Py_INCREF (capsule); *owner = capsule; }
  return filter;
}

/* Validate a strided model array before exposing its pointer to C. */
static int
kalman_block (PyObject *model, const char *name, size_t blocks, size_t entries, size_t stride, itapy_input *out)
{
  PyObject *object = model_option (model, name);
  if (!blocks) return 1;
  if (!object || object == Py_None) { PyErr_Format (PyExc_ValueError, "model requires %s", name); return 0; }
  if (stride && stride < entries) {
    PyErr_Format (PyExc_ValueError, "%s stride is smaller than one block", name);
    return 0;
  }
  if (stride && blocks - 1 > (SIZE_MAX - entries) / stride) {
    PyErr_SetString (PyExc_OverflowError, "strided model dimensions overflow");
    return 0;
  }
  Py_INCREF (object);
  int success = model_array (object, entries + (blocks - 1) * stride, out, name);
  Py_DECREF (object);
  return success;
}

/* Both filters expose the same predicted and filtered state moment shapes. */
static PyObject *
filter_moments (PyObject *module, size_t steps, size_t variables, size_t states, double log_likelihood,
                const double *predicted_mean, const double *predicted_covariance, const double *filtered_mean,
                const double *filtered_covariance)
{
  PyObject *result = PyDict_New ();
  if (!result) return NULL;
  if (!itapy_dict_set (result, "shape", Py_BuildValue ("(nnn)", (Py_ssize_t)steps, (Py_ssize_t)variables,
                                                       (Py_ssize_t)states)) ||
      !itapy_dict_set (result, "log_likelihood", PyFloat_FromDouble (log_likelihood)) ||
      !model_matrix (module, result, "predicted_mean", predicted_mean, steps, states) ||
      !model_tensor (module, result, "predicted_covariance", predicted_covariance, 3,
                     (size_t[]){steps, states, states}) ||
      !model_matrix (module, result, "filtered_mean", filtered_mean, steps, states) ||
      !model_tensor (module, result, "filtered_covariance", filtered_covariance, 3, (size_t[]){steps, states, states}))
    Py_CLEAR (result);
  return result;
}

/* Preserve exact counts for each time step. */
static PyObject *
filter_counts (const size_t *observed_count, size_t steps)
{
  PyObject *counts = PyTuple_New ((Py_ssize_t)steps);
  if (!counts) return NULL;
  for (size_t i = 0; i < steps; ++i) {
    PyObject *count = PyLong_FromSize_t (observed_count[i]);
    if (!count) { Py_DECREF (counts); return NULL; }
    PyTuple_SET_ITEM (counts, (Py_ssize_t)i, count);
  }
  return counts;
}

/* Run a Student-t filter on the same validated model blocks as the Gaussian filter. */
static PyObject *
student_t_output (PyObject *module, const itapy_input *y, const unsigned char *observed, const ita_kalman_model *model,
                  const ita_student_t_filter_options *options)
{
  ita_student_t_filter_result *filter = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_student_t_filter (y->data, y->rows, y->cols, observed, model, options, &filter);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) return NULL;
  size_t steps = filter->steps;
  PyObject *result = filter_moments (module, steps, filter->variables, filter->states, filter->log_likelihood,
                                     filter->predicted_mean, filter->predicted_covariance, filter->filtered_mean,
                                     filter->filtered_covariance);
  if (result && (!itapy_dict_set (result, "particles", PyLong_FromSize_t (filter->particles)) ||
                 !itapy_dict_set (result, "observed_count", filter_counts (filter->observed_count, steps)) ||
                 !model_matrix (module, result, "effective_sample_size", filter->effective_sample_size, steps, 1) ||
                 !model_matrix (module, result, "log_likelihood_increment", filter->log_likelihood_increment,
                                steps, 1) ||
                 !itapy_dict_set (result, "resampled", itapy_mask_array (module, filter->resampled, steps, 1))))
    Py_CLEAR (result);
  ita_student_t_filter_result_free (filter);
  return result;
}

/* Parse observations, model blocks and missing measurements for either filter. */
static PyObject *
kalman_call (PyObject *module, PyObject *args, PyObject *kwargs, int student_t)
{
  static char *keywords[] = {"y", "model", "observed", NULL};
  static char *student_keywords[] = {"y", "model", "observed", "options", NULL};
  static const char *const names[] = {"states",
                                      "transition",
                                      "observation",
                                      "process_covariance",
                                      "measurement_covariance",
                                      "initial_mean",
                                      "initial_covariance",
                                      "transition_stride",
                                      "observation_stride",
                                      "process_stride",
                                      "measurement_stride",
                                      NULL};
  PyObject *y_object, *model, *mask_object = Py_None, *result = NULL;
  itapy_input y = {0}, mask_values = {0}, initial_mean = {0}, initial_covariance = {0};
  itapy_input transition = {0}, observation = {0}, process = {0}, measurement = {0};
  unsigned char *mask = NULL;
  ita_kalman_result *filter = NULL;
  ita_kalman_model specification = {0};
  ita_student_t_filter_options student = ita_student_t_filter_default ();
  if (student_t) {
    PyObject *options = Py_None;
    if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|OO:student_t_filter", student_keywords,
                                      &y_object, &model, &mask_object, &options) ||
        !itapy_check_keys (options, "particles degrees_of_freedom resample_fraction seed") ||
        !itapy_size (options, "particles", &student.particles) ||
        !itapy_double (options, "degrees_of_freedom", &student.degrees_of_freedom) ||
        !itapy_double (options, "resample_fraction", &student.resample_fraction) ||
        !seed_value (model_option (options, "seed"), &student.seed))
      return NULL;
  } else if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|O:kalman_filter", keywords,
                                           &y_object, &model, &mask_object)) {
    return NULL;
  }
  if (!model_keys (model, names)) return NULL;
  if (!itapy_input_get (y_object, &y, "y")) goto done;
  size_t steps = y.rows, variables = y.cols;
  PyObject *mean = model_option (model, "initial_mean");
  Py_XINCREF (mean);
  int have_mean = mean && itapy_input_get (mean, &initial_mean, "initial_mean");
  Py_XDECREF (mean);
  if (!have_mean) {
    if (!PyErr_Occurred ()) PyErr_SetString (PyExc_ValueError, "model requires initial_mean");
    goto done;
  }
  size_t states = initial_mean.count;
  specification.states = states;
  if (!itapy_size (model, "states", &specification.states) || specification.states != states) {
    if (!PyErr_Occurred ()) PyErr_SetString (PyExc_ValueError, "states must equal the size of initial_mean");
    goto done;
  }
  if (!states || states > SIZE_MAX / states || variables > SIZE_MAX / variables || variables > SIZE_MAX / states) {
    PyErr_SetString (PyExc_OverflowError, "invalid or overflowing model dimensions");
    goto done;
  }
  if (!itapy_size (model, "transition_stride", &specification.transition_stride) ||
      !itapy_size (model, "observation_stride", &specification.observation_stride) ||
      !itapy_size (model, "process_stride", &specification.process_stride) ||
      !itapy_size (model, "measurement_stride", &specification.measurement_stride) ||
      !kalman_block (model, "transition", steps - 1, states * states, specification.transition_stride, &transition) ||
      !kalman_block (model, "observation", steps, variables * states, specification.observation_stride, &observation) ||
      !kalman_block (model, "process_covariance", steps - 1, states * states, specification.process_stride,
                     &process) ||
      !kalman_block (model, "measurement_covariance", steps, variables * variables, specification.measurement_stride,
                     &measurement) ||
      !kalman_block (model, "initial_covariance", 1, states * states, 0, &initial_covariance) ||
      !model_array (mask_object, y.count, &mask_values, "observed") || !itapy_mask (&mask_values, &mask, "observed"))
    goto done;
  specification.transition = transition.data;
  specification.observation = observation.data;
  specification.process_covariance = process.data;
  specification.measurement_covariance = measurement.data;
  specification.initial_mean = initial_mean.data;
  specification.initial_covariance = initial_covariance.data;
  if (student_t) {
    result = student_t_output (module, &y, mask, &specification, &student);
    goto done;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_kalman_filter (y.data, steps, variables, mask, &specification, &filter);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  result = filter_moments (module, steps, variables, states, filter->log_likelihood, filter->predicted_mean,
                           filter->predicted_covariance, filter->filtered_mean, filter->filtered_covariance);
  if (!result || !model_matrix (module, result, "innovation", filter->innovation, steps, variables) ||
      !model_tensor (module, result, "innovation_covariance", filter->innovation_covariance, 3,
                     (size_t[]){steps, variables, variables}) ||
      !itapy_dict_set (result, "observed_count", filter_counts (filter->observed_count, steps))) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *capsule = PyCapsule_New (filter, "itauba.kalman_filter", kalman_capsule_free);
  if (!capsule) { Py_CLEAR (result); goto done; }
  filter = NULL; /* The capsule owns the result even if dictionary insertion fails. */
  if (!itapy_dict_set (result, "_native", capsule)) Py_CLEAR (result);
done:
  ita_kalman_result_free (filter);
  itapy_input_clear (&y);
  itapy_input_clear (&mask_values);
  itapy_input_clear (&transition);
  itapy_input_clear (&observation);
  itapy_input_clear (&process);
  itapy_input_clear (&measurement);
  itapy_input_clear (&initial_mean);
  itapy_input_clear (&initial_covariance);
  free (mask);
  return result;
}

/* Expose the Gaussian filter with its existing argument order. */
static PyObject *
py_kalman_filter (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return kalman_call (module, args, kwargs, 0);
}

/* Expose heavy-tailed measurements and particle options. */
static PyObject *
py_student_t_filter (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return kalman_call (module, args, kwargs, 1);
}

/* RTS returns independent marginal moments while retaining no filter view. */
static PyObject *
py_kalman_smooth (PyObject *module, PyObject *object)
{
  PyObject *owner = NULL;
  ita_kalman_result *filter = kalman_pointer (object, &owner);
  ita_kalman_smooth_result *smooth = NULL;
  if (!filter) return NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_kalman_smooth (filter, &smooth);
  Py_END_ALLOW_THREADS Py_DECREF (owner);
  if (!itapy_status (module, status, NULL, NULL)) return NULL;
  PyObject *result = PyDict_New ();
  if (!result ||
      !itapy_dict_set (result, "shape", Py_BuildValue ("(nn)", (Py_ssize_t)smooth->steps, (Py_ssize_t)smooth->states)) ||
      !model_matrix (module, result, "mean", smooth->mean, smooth->steps, smooth->states) ||
      !model_tensor (module, result, "covariance", smooth->covariance, 3,
                     (size_t[]){smooth->steps, smooth->states, smooth->states}))
    Py_CLEAR (result);
  ita_kalman_smooth_result_free (smooth);
  return result;
}

/* FFBS draws full paths, preserving cross-time posterior dependence. */
static PyObject *
py_kalman_sample (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"filter", "draws", "seed", NULL};
  PyObject *object, *seed_object = NULL;
  Py_ssize_t draws;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:kalman_sample", keywords, &object, &draws, &seed_object))
    return NULL;
  if (draws <= 0) { PyErr_SetString (PyExc_ValueError, "draws must be positive"); return NULL; }
  uint64_t seed = 1;
  if (!seed_value (seed_object, &seed)) return NULL;
  PyObject *owner = NULL;
  ita_kalman_result *filter = kalman_pointer (object, &owner);
  if (!filter) return NULL;
  ita_matrix *draws_result = NULL;
  ita_rng rng;
  ita_rng_seed (&rng, seed);
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_kalman_sample (filter, (size_t)draws, &rng, &draws_result);
  Py_END_ALLOW_THREADS PyObject *result = NULL;
  if (itapy_status (module, status, NULL, NULL))
    result = itapy_tensor (module, draws_result->data, 3, (size_t[]){(size_t)draws, filter->steps, filter->states});
  Py_DECREF (owner);
  ita_matrix_free (draws_result);
  return result;
}

#if ITAUBA_WITH_BAYES
/* Accepted sampler keys are explicit so model misspellings cannot pass unnoticed. */
static const char *const bayes_names[] = {
    "warmup",      "samples",     "thin",           "chains",          "seed",           "rate_a", "rate_s",
    "noise_shape", "noise_scale", "fixed_variance", "baseline_lambda", "baseline_ridge", NULL};

/* Parse the common Gibbs schedule and priors without converting model semantics. */
static int
bayes_options (PyObject *dictionary, ita_bayes_options *options)
{
  return model_keys (dictionary, bayes_names) && itapy_size (dictionary, "warmup", &options->warmup) &&
         itapy_size (dictionary, "samples", &options->samples) && itapy_size (dictionary, "thin", &options->thin) &&
         itapy_size (dictionary, "chains", &options->chains) && seed_value (model_option (dictionary, "seed"), &options->seed) &&
         model_double (dictionary, "rate_a", &options->rate_a) &&
         model_double (dictionary, "rate_s", &options->rate_s) &&
         model_double (dictionary, "noise_shape", &options->noise_shape) &&
         model_double (dictionary, "noise_scale", &options->noise_scale) &&
         model_double (dictionary, "fixed_variance", &options->fixed_variance) &&
         model_double (dictionary, "baseline_lambda", &options->baseline_lambda) &&
         model_double (dictionary, "baseline_ridge", &options->baseline_ridge);
}

/* Default dictionaries are fresh objects and never act as mutable global state. */
static PyObject *
bayes_options_dict (const ita_bayes_options *options)
{
  return Py_BuildValue ("{s:n,s:n,s:n,s:n,s:K,s:d,s:d,s:d,s:d,s:d,s:d,s:d}", "warmup", (Py_ssize_t)options->warmup,
                        "samples", (Py_ssize_t)options->samples, "thin", (Py_ssize_t)options->thin, "chains",
                        (Py_ssize_t)options->chains, "seed", (unsigned long long)options->seed, "rate_a",
                        options->rate_a, "rate_s", options->rate_s, "noise_shape", options->noise_shape, "noise_scale",
                        options->noise_scale, "fixed_variance", options->fixed_variance, "baseline_lambda",
                        options->baseline_lambda, "baseline_ridge", options->baseline_ridge);
}

/* Expose C defaults by value; their scientific appropriateness is model dependent. */
static PyObject *
py_bayes_options_default (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  ita_bayes_options options = ita_bayes_options_default ();
  return bayes_options_dict (&options);
}

/* Copy retained factor draws using [chain,sample,observation,component] orientation. */
static PyObject *
py_bayes_fit (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"x", "components", "references", "initial_s", "options", NULL};
  PyObject *x_object, *reference_object = Py_None, *initial_object = Py_None;
  PyObject *options_object = Py_None, *result = NULL;
  Py_ssize_t components;
  itapy_input x = {0}, references = {0}, initial = {0};
  ita_bayes_result *posterior = NULL;
  ita_bayes_options options = ita_bayes_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|OOO:bayes_fit", keywords, &x_object, &components,
                                    &reference_object, &initial_object, &options_object) ||
      !bayes_options (options_object, &options))
    return NULL;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "components must be positive"); return NULL; }
  size_t k = (size_t)components;
  if (!itapy_input_get (x_object, &x, "x")) goto done;
  size_t n = x.rows, p = x.cols;
  if (k > SIZE_MAX / p) { PyErr_SetString (PyExc_OverflowError, "component dimensions overflow"); goto done; }
  if (!itapy_optional_input (reference_object, &references, "references")) goto done;
  if (references.data && (references.cols != p || references.rows > k)) {
    PyErr_SetString (PyExc_ValueError, "references must have at most components rows and x.cols columns");
    goto done;
  }
  if (!model_array (initial_object, k * p, &initial, "initial_s")) goto done;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_bayes_fit (x.data, n, p, k, references.data, references.rows, initial.data, &options, &posterior);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  size_t chains = posterior->chains, samples = posterior->samples;
  result = PyDict_New ();
  if (!result || !model_tensor (module, result, "a", posterior->a, 4, (size_t[]){chains, samples, n, k}) ||
      !model_tensor (module, result, "s", posterior->s, 4, (size_t[]){chains, samples, k, p}) ||
      !model_tensor (module, result, "baseline", posterior->baseline, 4, (size_t[]){chains, samples, n, p}) ||
      !model_matrix (module, result, "noise_variance", posterior->noise_variance, chains, samples) ||
      !itapy_dict_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps)))
    Py_CLEAR (result);
done:
  ita_bayes_result_free (posterior);
  itapy_input_clear (&x);
  itapy_input_clear (&references);
  itapy_input_clear (&initial);
  return result;
}

/* Diagnostics describe mixing heuristics, never certify it from reconstruction error. */
static PyObject *
py_bayes_diagnose (PyObject *module, PyObject *object)
{
  itapy_input values = {0};
  if (!itapy_input_get (object, &values, "values")) return NULL;
  ita_chain_diagnostic diagnostic = {0};
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_bayes_diagnose (values.data, values.rows, values.cols, &diagnostic);
  Py_END_ALLOW_THREADS itapy_input_clear (&values);
  PyObject *result = Py_BuildValue ("{s:d,s:d,s:d,s:d,s:d,s:n}", "mean", diagnostic.mean, "standard_deviation",
                                    diagnostic.standard_deviation, "split_rhat", diagnostic.split_rhat,
                                    "effective_sample_size", diagnostic.effective_sample_size, "monte_carlo_se",
                                    diagnostic.monte_carlo_se, "used_samples", (Py_ssize_t)diagnostic.used_samples);
  if (!result) return NULL;
  if (status != ITA_OK) {
    itapy_status (module, status, status == ITA_NUMERIC ? result : NULL, NULL);
    Py_DECREF (result);
    return NULL;
  }
  return result;
}

/* Smooth-baseline controls define a proper prior, independent of likelihood scale. */
static int
smooth_options (PyObject *dictionary, ita_bayes_smooth_options *options)
{
  static const char *const names[] = {"penalty", "lambda", "ridge",  "variance", "asymmetry", "warmup",
                                      "samples", "thin",   "chains", "seed",     NULL};
  if (!model_keys (dictionary, names)) return 0;
  PyObject *penalty = model_option (dictionary, "penalty");
  if (penalty) {
    const char *name = PyUnicode_Check (penalty) ? PyUnicode_AsUTF8 (penalty) : NULL;
    if (!name || (strcmp (name, "index_second") && strcmp (name, "cubic_spline"))) {
      PyErr_SetString (PyExc_ValueError, "penalty must be 'index_second' or 'cubic_spline'");
      return 0;
    }
    options->penalty = !strcmp (name, "cubic_spline") ? ITA_PRIOR_CUBIC_SPLINE : ITA_PRIOR_INDEX_SECOND;
  }
  return model_double (dictionary, "lambda", &options->lambda) && model_double (dictionary, "ridge", &options->ridge) &&
         model_double (dictionary, "variance", &options->variance) &&
         model_double (dictionary, "asymmetry", &options->asymmetry) &&
         itapy_size (dictionary, "warmup", &options->warmup) && itapy_size (dictionary, "samples", &options->samples) &&
         itapy_size (dictionary, "thin", &options->thin) && itapy_size (dictionary, "chains", &options->chains) &&
         seed_value (model_option (dictionary, "seed"), &options->seed);
}

/* Return a new smooth-model defaults dictionary on each call. */
static PyObject *
py_bayes_smooth_default (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  ita_bayes_smooth_options o = ita_bayes_smooth_default ();
  return Py_BuildValue ("{s:s,s:d,s:d,s:d,s:d,s:n,s:n,s:n,s:n,s:K}", "penalty", "index_second", "lambda", o.lambda,
                        "ridge", o.ridge, "variance", o.variance, "asymmetry", o.asymmetry, "warmup",
                        (Py_ssize_t)o.warmup, "samples", (Py_ssize_t)o.samples, "thin", (Py_ssize_t)o.thin, "chains",
                        (Py_ssize_t)o.chains, "seed", (unsigned long long)o.seed);
}

/* Joint Gaussian draws or asymmetric Gibbs draws retain every scheduled baseline. */
static PyObject *
py_bayes_smooth (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"x", "axis", "prior_mean", "options", NULL};
  PyObject *object, *axis_object = Py_None, *mean_object = Py_None, *options_object = Py_None;
  PyObject *result = NULL;
  itapy_input x = {0}, axis = {0}, mean = {0};
  ita_bayes_smooth_result *posterior = NULL;
  ita_bayes_smooth_options options = ita_bayes_smooth_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|OOO:bayes_smooth", keywords, &object, &axis_object, &mean_object,
                                    &options_object) ||
      !smooth_options (options_object, &options) || !itapy_input_get (object, &x, "x"))
    return NULL;
  if (!model_array (axis_object, x.cols, &axis, "axis") || !model_array (mean_object, x.count, &mean, "prior_mean"))
    goto done;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_bayes_smooth (x.data, x.rows, x.cols, axis.data, mean.data, &options, &posterior);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  result = PyDict_New ();
  if (!result ||
      !model_tensor (module, result, "draws", posterior->draws, 4,
                     (size_t[]){posterior->chains, posterior->samples, x.rows, x.cols}) ||
      !itapy_dict_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps)))
    Py_CLEAR (result);
done:
  ita_bayes_smooth_free (posterior);
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&mean);
  return result;
}

/* Extended controls nest the shared sampler, keeping the separate signal priors clear. */
static int
extended_options (PyObject *dictionary, ita_bayes_extended_options *options)
{
  static const char *const names[] = {"sampler", "reference_variance", "group_variance", "student_df", NULL};
  if (!model_keys (dictionary, names)) return 0;
  /* Sampler value conversions can clear the outer dictionary, dropping its sole ownership of this nested dictionary while parsing is still
     active. */
  PyObject *sampler = model_option (dictionary, "sampler");
  Py_XINCREF (sampler);
  int valid_sampler = bayes_options (sampler, &options->sampler);
  Py_XDECREF (sampler);
  return valid_sampler && model_double (dictionary, "reference_variance", &options->reference_variance) &&
         model_double (dictionary, "group_variance", &options->group_variance) &&
         model_double (dictionary, "student_df", &options->student_df);
}

/* Retain the native posterior for conditional reconstruction/replication operations. */
static void
extended_capsule_free (PyObject *capsule)
{
  ita_bayes_extended_result *posterior = PyCapsule_GetPointer (capsule, "itauba.bayes_extended");
  if (posterior) ita_bayes_extended_result_free (posterior);
  else PyErr_Clear ();
}

/* Return a defaults dictionary whose nested sampler is independently owned. */
static PyObject *
py_bayes_extended_options_default (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  ita_bayes_extended_options options = ita_bayes_extended_options_default ();
  PyObject *result = Py_BuildValue ("{s:d,s:d,s:d}", "reference_variance", options.reference_variance, "group_variance",
                                    options.group_variance, "student_df", options.student_df);
  if (result && !itapy_dict_set (result, "sampler", bayes_options_dict (&options.sampler))) Py_CLEAR (result);
  return result;
}

/* Copy signed-reference hierarchy draws and retain an immutable native predictive source. */
static PyObject *
py_bayes_extended_fit (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"x", "reference_mean", "group_ids", "groups", "fixed_count", "fixed_a", "options", NULL};
  PyObject *object, *reference_object, *ids_object = Py_None, *fixed_object = Py_None;
  PyObject *options_object = Py_None, *result = NULL;
  Py_ssize_t groups_arg = 1, fixed_arg = 0;
  itapy_input x = {0}, references = {0}, id_values = {0}, fixed_a = {0};
  size_t *ids = NULL;
  ita_bayes_extended_result *posterior = NULL;
  ita_bayes_extended_options options = ita_bayes_extended_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|OnnOO:bayes_extended_fit", keywords, &object, &reference_object,
                                    &ids_object, &groups_arg, &fixed_arg, &fixed_object, &options_object) ||
      !extended_options (options_object, &options))
    return NULL;
  if (groups_arg <= 0 || fixed_arg < 0) {
    PyErr_SetString (PyExc_ValueError, "groups must be positive and fixed_count nonnegative");
    return NULL;
  }
  if (!itapy_input_get (object, &x, "x") || !itapy_input_get (reference_object, &references, "reference_mean"))
    goto done;
  size_t n = x.rows, p = x.cols, k = references.rows;
  if (references.cols != p || (size_t)fixed_arg > k || k > SIZE_MAX / n) {
    PyErr_SetString (PyExc_ValueError, "reference_mean must be components by x.cols and fixed_count<=components");
    goto done;
  }
  if (!model_array (ids_object, n, &id_values, "group_ids") || !model_array (fixed_object, n * k, &fixed_a, "fixed_a"))
    goto done;
  if (id_values.data) {
    ids = malloc (n * sizeof (*ids));
    if (!ids) { PyErr_NoMemory (); goto done; }
    for (size_t i = 0; i < n; ++i) {
      double value = id_values.data[i];
      if (!isfinite (value) || value < 0 || value >= (double)groups_arg || floor (value) != value) {
        PyErr_SetString (PyExc_ValueError, "group_ids must be integers in [0,groups)");
        goto done;
      }
      ids[i] = (size_t)value;
    }
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_bayes_extended_fit (x.data, n, p, k, ids, (size_t)groups_arg, references.data,
                                                          (size_t)fixed_arg, fixed_a.data, &options, &posterior);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  size_t chains = posterior->chains, samples = posterior->samples;
  result = PyDict_New ();
  if (!result || !model_tensor (module, result, "a", posterior->a, 4, (size_t[]){chains, samples, n, k}) ||
      !model_tensor (module, result, "group_signals", posterior->group_signals, 5,
                     (size_t[]){chains, samples, posterior->groups, k, p}) ||
      !model_tensor (module, result, "global_signals", posterior->global_signals, 4,
                     (size_t[]){chains, samples, k, p}) ||
      !model_tensor (module, result, "baseline", posterior->baseline, 4, (size_t[]){chains, samples, n, p}) ||
      !model_matrix (module, result, "noise_variance", posterior->noise_variance, chains, samples) ||
      !model_tensor (module, result, "precision", posterior->precision, 4, (size_t[]){chains, samples, n, p}) ||
      !itapy_dict_set (result, "student_df", PyFloat_FromDouble (posterior->student_df)) ||
      !itapy_dict_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps))) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *group_tuple = PyTuple_New ((Py_ssize_t)n);
  if (!group_tuple) { Py_CLEAR (result); goto done; }
  for (size_t i = 0; i < n; ++i) {
    PyObject *id = PyLong_FromSize_t (posterior->group_ids[i]);
    if (!id) { Py_DECREF (group_tuple); Py_CLEAR (result); goto done; }
    PyTuple_SET_ITEM (group_tuple, (Py_ssize_t)i, id);
  }
  if (!itapy_dict_set (result, "group_ids", group_tuple)) { Py_CLEAR (result); goto done; }
  PyObject *capsule = PyCapsule_New (posterior, "itauba.bayes_extended", extended_capsule_free);
  if (!capsule) { Py_CLEAR (result); goto done; }
  posterior = NULL;
  if (!itapy_dict_set (result, "_native", capsule)) Py_CLEAR (result);
done:
  ita_bayes_extended_result_free (posterior);
  itapy_input_clear (&x);
  itapy_input_clear (&references);
  itapy_input_clear (&id_values);
  itapy_input_clear (&fixed_a);
  free (ids);
  return result;
}

/* Predict existing rows; fresh Student-t latent weights distinguish replication from fit. */
static PyObject *
py_bayes_extended_predict (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"posterior", "add_noise", "seed", NULL};
  PyObject *object, *seed_object = NULL;
  int add_noise = 0;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|pO:bayes_extended_predict", keywords, &object, &add_noise,
                                    &seed_object))
    return NULL;
  PyObject *capsule = PyDict_Check (object) ? PyDict_GetItemString (object, "_native") : NULL;
  if (!capsule) { PyErr_SetString (PyExc_TypeError, "expected an unmodified bayes_extended_fit result"); return NULL; }
  ita_bayes_extended_result *posterior = PyCapsule_GetPointer (capsule, "itauba.bayes_extended");
  if (!posterior) return NULL;
  /* Seed conversion can invoke __index__ and remove the dictionary's owner. */
  Py_INCREF (capsule);
  uint64_t seed = 1;
  if (!seed_value (seed_object, &seed)) { Py_DECREF (capsule); return NULL; }
  ita_matrix *prediction = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_bayes_extended_predict (posterior, add_noise, seed, &prediction);
  Py_END_ALLOW_THREADS PyObject *result = NULL;
  if (itapy_status (module, status, NULL, NULL))
    result = itapy_tensor (module, prediction->data, 4,
                           (size_t[]){posterior->chains, posterior->samples, posterior->observations, posterior->variables});
  Py_DECREF (capsule);
  ita_matrix_free (prediction);
  return result;
}
#endif

/* Public native methods include units, ownership, dimensions and scientific caveats. */
PyMethodDef itapy_model_methods[] = {
    {"kalman_filter", (PyCFunction)(void (*) (void))py_kalman_filter, METH_VARARGS | METH_KEYWORDS,
     "kalman_filter(y, model, observed=None)\n--\n\n"
     "Filter y[step,variable] using a supplied signed Gaussian state model.\n"
     "model is a dictionary containing initial_mean[d], initial_covariance[d,d],\n"
     "observation[variable,d], measurement_covariance[variable,variable], and\n"
     "transition[d,d]/process_covariance[d,d] when steps>1. Optional *_stride\n"
     "values count doubles between time-varying blocks; zero reuses a block.\n"
     "observed is an equal-shaped 0/1 mask; missing y entries are ignored.\n"
     "Return independent predicted/filtered means, covariances, innovations,\n"
     "observed_count and Gaussian log_likelihood. Covariances retain rank three.\n"
     "Keep the result dictionary for smooth/sample; do not modify its _native key.\n"
     "P0/Q may be semidefinite; R must be positive definite. Parameters are known."},
    {"student_t_filter", (PyCFunction)(void (*) (void))py_student_t_filter, METH_VARARGS | METH_KEYWORDS,
     "student_t_filter(y, model, observed=None, options=None)\n--\n\n"
     "Estimate state moments with a particle filter and multivariate Student-t measurements.\n"
     "Use the Kalman model blocks and 0/1 mask. measurement_covariance supplies the Student-t scale.\n"
     "Options: particles (2048), degrees_of_freedom (4), resample_fraction (.5), seed (1).\n"
     "Returns predicted and filtered moments, observed counts, particle count, log likelihood,\n"
     "and column arrays effective_sample_size, log_likelihood_increment and resampled."},
    {"kalman_smooth", py_kalman_smooth, METH_O,
     "kalman_smooth(filter)\n--\n\n"
     "Return independent RTS mean[step,state] and covariance[step,state,state].\n"
     "filter must be an unmodified kalman_filter result. Marginal covariance\n"
     "does not describe independent draws across time; use kalman_sample for paths."},
    {"kalman_sample", (PyCFunction)(void (*) (void))py_kalman_sample, METH_VARARGS | METH_KEYWORDS,
     "kalman_sample(filter, draws, seed=1)\n--\n\n"
     "Return full FFBS trajectories[draw,step,state] with cross-time dependence.\n"
     "draws is positive; seed is an explicit uint64 including zero. The filter\n"
     "must be an unmodified kalman_filter result. Model parameters are fixed."},
#if ITAUBA_WITH_BAYES
    {"bayes_options_default", py_bayes_options_default, METH_NOARGS,
     "bayes_options_default()\n--\n\n"
     "Return a fresh dictionary of nonnegative Gaussian-factor model controls.\n"
     "Factor rates and IG noise shape/scale are priors needing scientific choice.\n"
     "warmup/samples=1000, thin=1, chains=4, seed=1; baseline disabled by default."},
    {"bayes_fit", (PyCFunction)(void (*) (void))py_bayes_fit, METH_VARARGS | METH_KEYWORDS,
     "bayes_fit(x, components, references=None, initial_s=None, options=None)\n--\n\n"
     "Sample nonnegative A/S with Gaussian errors and optional signed baseline.\n"
     "x is [observation,variable]. references[fixed_count,variable] fixes a prefix\n"
     "of S; initial_s[component,variable] initialises free signals. Return a dict\n"
     "with a[chain,sample,observation,component], s[chain,sample,component,variable],\n"
     "baseline[chain,sample,observation,variable] or None, noise_variance[chain,sample],\n"
     "and sweeps. options keys match bayes_options_default; unknown keys fail.\n"
     "Positive fixed_variance fixes noise, zero samples IG(shape,scale) noise.\n"
     "baseline_lambda>0 requires baseline_ridge>0 to anchor the prior null space.\n"
     "Arrays own their storage. Completion does not certify mixing. Factor scale,\n"
     "permutation and broader ambiguities must be resolved before averaging."},
    {"bayes_diagnose", py_bayes_diagnose, METH_O,
     "bayes_diagnose(values)\n--\n\n"
     "Summarise one scalar as values[chain,sample], chains>=2 and samples>=4.\n"
     "Return mean, standard_deviation, ordinary split_rhat, lag-capped\n"
     "effective_sample_size, monte_carlo_se and used_samples. Not rank normalised.\n"
     "Constant/unrepresentable draws raise Error with partial .result.\n"
     "These diagnostics cannot prove convergence and may miss slow mixing."},
    {"bayes_smooth_default", py_bayes_smooth_default, METH_NOARGS,
     "bayes_smooth_default()\n--\n\n"
     "Return fresh proper-baseline model controls. Prior precision is\n"
     "lambda*K+ridge*I, independent of likelihood variance; ridge is positive."},
    {"bayes_smooth", (PyCFunction)(void (*) (void))py_bayes_smooth, METH_VARARGS | METH_KEYWORDS,
     "bayes_smooth(x, axis=None, prior_mean=None, options=None)\n--\n\n"
     "Sample baseline draws[chain,sample,row,variable] for x[row,variable].\n"
     "Return {'draws': owned tensor, 'sweeps': completed sweeps}. cols>=3.\n"
     "options keys match bayes_smooth_default. penalty='index_second' uses indices;\n"
     "'cubic_spline' requires strictly increasing physical axis[variable].\n"
     "prior_mean matches x or defaults zero. asymmetry=.5 gives independent joint\n"
     "Gaussian draws with variance; otherwise proper two-piece errors use variance\n"
     "as scale, and Gibbs draws need mixing assessment. ridge anchors null spaces."},
    {"bayes_extended_options_default", py_bayes_extended_options_default, METH_NOARGS,
     "bayes_extended_options_default()\n--\n\n"
     "Return fresh signed uncertain-reference controls with nested sampler options.\n"
     "reference_variance=.01, group_variance=0, student_df=0 (Gaussian errors)."},
    {"bayes_extended_fit", (PyCFunction)(void (*) (void))py_bayes_extended_fit, METH_VARARGS | METH_KEYWORDS,
     "bayes_extended_fit(x, reference_mean, group_ids=None, groups=1, fixed_count=0, fixed_a=None, "
     "options=None)\n--\n\n"
     "Sample signed Gaussian reference hierarchy and nonnegative contributions.\n"
     "x is [n,p], reference_mean is [k,p], group_ids[n] are in [0,groups), and\n"
     "every group occurs. fixed_count anchors that signal prefix; fixed_a[n,k]\n"
     "optionally fixes contributions. options contains sampler (bayes controls),\n"
     "reference_variance, group_variance and student_df. Zero variances fix/pool\n"
     "signals. Positive student_df enables robust Student-t noise; returned\n"
     "noise_variance is then scale squared. Return owned a[c,s,n,k],\n"
     "group_signals[c,s,g,k,p], global_signals[c,s,k,p], baseline[c,s,n,p] or None,\n"
     "precision[c,s,n,p] or None, noise_variance[c,s], group_ids, student_df, sweeps.\n"
     "Keep the dictionary for predict and preserve _native. Sample completion\n"
     "does not establish mixing; uncertainty depends on the specified priors."},
    {"bayes_extended_predict", (PyCFunction)(void (*) (void))py_bayes_extended_predict, METH_VARARGS | METH_KEYWORDS,
     "bayes_extended_predict(posterior, add_noise=False, seed=1)\n--\n\n"
     "Return owned predictions[chain,sample,observation,variable] for fitted rows.\n"
     "posterior is an unmodified bayes_extended_fit result. add_noise=False gives\n"
     "AS+B; True adds fresh Gaussian/Student-t errors using the local uint64 seed.\n"
     "This does not estimate new-row contributions or new-acquisition parameters."},
#endif
    {NULL, NULL, 0, NULL}};
