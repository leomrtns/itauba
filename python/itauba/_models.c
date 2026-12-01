/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file _models.c
    \brief Native CPython adapters for explicitly specified Bayesian and state-space models.

    Numerical inputs are copied before releasing the GIL. Returned Matrix objects
    own their storage. A private capsule retains Kalman or extended-model results
    needed by subsequent operations; capsules never retain borrowed Python buffers.
    The C API remains independent of Python and reports recoverable statuses. */
#include "native.h"
#include "itauba/kalman.h"
#if ITAUBA_WITH_BAYES
#include "itauba/bayes.h"
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Transfer the private helper's input copy into this adapter's cleanup block. */
static int
ita_py_array (PyObject *object, double **data, size_t *rows, size_t *cols)
{
  itapy_input input = {0};
  if (!itapy_input_get (object, &input, "array"))
    return 0;
  *data = input.data;
  *rows = input.rows;
  *cols = input.cols;
  return 1;
}

/* Normalise native statuses through the extension's per-module exception types. */
static int
ita_py_raise (PyObject *module, ita_status status, PyObject *result)
{
  return itapy_status (module, status, result, NULL);
}

#define ita_py_matrix_copy(data, rows, cols) itapy_array (module, data, rows, cols)

/* Reject misspelled controls rather than silently running a different model. */
static int
model_keys (PyObject *options, const char *const *names)
{
  if (!options || options == Py_None)
    return 1;
  if (!PyDict_Check (options)) {
    PyErr_SetString (PyExc_TypeError, "options/model must be a dictionary");
    return 0;
  }
  Py_ssize_t position = 0;
  PyObject *key, *value;
  while (PyDict_Next (options, &position, &key, &value)) {
    const char *name = PyUnicode_Check (key) ? PyUnicode_AsUTF8 (key) : NULL;
    int known = 0;
    if (!name) {
      PyErr_SetString (PyExc_TypeError, "option names must be strings");
      return 0;
    }
    for (size_t i = 0; names[i]; ++i)
      if (!strcmp (name, names[i])) {
        known = 1;
        break;
      }
    if (!known) {
      PyErr_Format (PyExc_TypeError, "unknown option '%s'", name);
      return 0;
    }
  }
  return 1;
}

/* Read a borrowed dictionary item, treating absent/None dictionaries uniformly. */
static PyObject *
model_option (PyObject *options, const char *name)
{
  return options && options != Py_None ? PyDict_GetItemString (options, name) : NULL;
}

/* Convert nonnegative sizes without signed truncation or accepting float controls. */
static int
model_size (PyObject *options, const char *name, size_t *value)
{
  PyObject *item = model_option (options, name);
  if (!item)
    return 1;
  /* __index__ may remove its own dictionary entry. */
  Py_INCREF (item);
  PyObject *index = PyNumber_Index (item);
  Py_DECREF (item);
  if (!index)
    return 0;
  size_t converted = PyLong_AsSize_t (index);
  Py_DECREF (index);
  if (PyErr_Occurred ())
    return 0;
  *value = converted;
  return 1;
}

#if ITAUBA_WITH_BAYES
/* Seeds accept the complete uint64 domain, including reproducible seed zero. */
static int
model_seed (PyObject *options, const char *name, uint64_t *value)
{
  PyObject *item = model_option (options, name);
  if (!item)
    return 1;
  Py_INCREF (item);
  PyObject *index = PyNumber_Index (item);
  Py_DECREF (item);
  if (!index)
    return 0;
  unsigned long long converted = PyLong_AsUnsignedLongLong (index);
  Py_DECREF (index);
  if (PyErr_Occurred ())
    return 0;
  *value = (uint64_t)converted;
  return 1;
}

/* Model-specific domain constraints remain enforced by the C implementation. */
static int
model_double (PyObject *options, const char *name, double *value)
{
  PyObject *item = model_option (options, name);
  if (!item)
    return 1;
  /* __float__ is arbitrary Python code, including dictionary mutation. */
  Py_INCREF (item);
  *value = PyFloat_AsDouble (item);
  Py_DECREF (item);
  return !PyErr_Occurred ();
}
#endif

/* Set-and-release keeps dictionary result construction safe on allocation failure. */
static int
model_set (PyObject *dictionary, const char *name, PyObject *value)
{
  if (!value)
    return 0;
  int success = PyDict_SetItemString (dictionary, name, value) == 0;
  Py_DECREF (value);
  return success;
}

/* Convert optional arrays and require the exact advertised number of doubles. */
static int
model_array (PyObject *object, size_t count, double **data, const char *name)
{
  *data = NULL;
  if (!object || object == Py_None)
    return 1;
  size_t rows, cols;
  if (!ita_py_array (object, data, &rows, &cols))
    return 0;
  if (rows > SIZE_MAX / cols || rows * cols != count) {
    free (*data);
    *data = NULL;
    PyErr_Format (PyExc_ValueError, "%s has the wrong number of entries", name);
    return 0;
  }
  return 1;
}

/* Expose flattened tensors as independent 2D buffers with explicit metadata. */
static int
model_matrix (PyObject *module, PyObject *result, const char *name, const double *data, size_t rows,
              size_t cols)
{
  if (!data)
    return model_set (result, name, Py_NewRef (Py_None));
  return model_set (result, name, ita_py_matrix_copy (data, rows, cols));
}

/* Preserve the natural draw/tensor dimensions in the Python buffer protocol. */
static int
model_tensor (PyObject *module, PyObject *result, const char *name, const double *data, size_t ndim,
              const size_t *shape)
{
  return model_set (result, name,
                    data ? itapy_tensor (module, data, ndim, shape) : Py_NewRef (Py_None));
}

/* Capsule destruction calls exactly the matching library destructor. */
static void
kalman_capsule_free (PyObject *capsule)
{
  ita_kalman_result *filter = PyCapsule_GetPointer (capsule, "itauba.kalman_filter");
  if (filter)
    ita_kalman_result_free (filter);
  else
    PyErr_Clear ();
}

/* A retained native result is accepted only from the matching operation. */
static ita_kalman_result *
kalman_pointer (PyObject *result, PyObject **owner)
{
  PyObject *capsule = PyDict_Check (result) ? PyDict_GetItemString (result, "_native") : NULL;
  if (!capsule) {
    PyErr_SetString (PyExc_TypeError, "expected an unmodified kalman_filter result");
    return NULL;
  }
  ita_kalman_result *filter = PyCapsule_GetPointer (capsule, "itauba.kalman_filter");
  if (filter) {
    Py_INCREF (capsule);
    *owner = capsule;
  }
  return filter;
}

/* Validate a strided model array before exposing its pointer to C. */
static int
kalman_block (PyObject *model, const char *name, size_t blocks, size_t entries, size_t stride,
              double **out)
{
  PyObject *object = model_option (model, name);
  if (!blocks) {
    *out = NULL;
    return 1;
  }
  if (!object || object == Py_None) {
    PyErr_Format (PyExc_ValueError, "model requires %s", name);
    return 0;
  }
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

/* Filter copied observations, retaining native moments for smoothing and paths. */
static PyObject *
py_kalman_filter (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"y", "model", "observed", NULL};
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
  double *y = NULL, *mask_values = NULL, *arrays[6] = {NULL};
  unsigned char *mask = NULL;
  ita_kalman_result *filter = NULL;
  size_t steps, variables, mean_rows, mean_cols;
  ita_kalman_model specification = {0};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|O:kalman_filter", keywords, &y_object, &model,
                                    &mask_object) ||
      !model_keys (model, names))
    return NULL;
  if (!ita_py_array (y_object, &y, &steps, &variables))
    goto done;
  PyObject *mean = model_option (model, "initial_mean");
  Py_XINCREF (mean);
  int have_mean = mean && ita_py_array (mean, &arrays[4], &mean_rows, &mean_cols);
  Py_XDECREF (mean);
  if (!have_mean) {
    if (!PyErr_Occurred ())
      PyErr_SetString (PyExc_ValueError, "model requires initial_mean");
    goto done;
  }
  specification.states = mean_rows * mean_cols;
  size_t states = specification.states;
  if (!model_size (model, "states", &specification.states) || specification.states != states) {
    if (!PyErr_Occurred ())
      PyErr_SetString (PyExc_ValueError, "states must equal the size of initial_mean");
    goto done;
  }
  if (!states || states > SIZE_MAX / states || variables > SIZE_MAX / variables ||
      variables > SIZE_MAX / states) {
    PyErr_SetString (PyExc_OverflowError, "invalid or overflowing model dimensions");
    goto done;
  }
  if (!model_size (model, "transition_stride", &specification.transition_stride) ||
      !model_size (model, "observation_stride", &specification.observation_stride) ||
      !model_size (model, "process_stride", &specification.process_stride) ||
      !model_size (model, "measurement_stride", &specification.measurement_stride) ||
      !kalman_block (model, "transition", steps - 1, states * states,
                     specification.transition_stride, &arrays[0]) ||
      !kalman_block (model, "observation", steps, variables * states,
                     specification.observation_stride, &arrays[1]) ||
      !kalman_block (model, "process_covariance", steps - 1, states * states,
                     specification.process_stride, &arrays[2]) ||
      !kalman_block (model, "measurement_covariance", steps, variables * variables,
                     specification.measurement_stride, &arrays[3]) ||
      !kalman_block (model, "initial_covariance", 1, states * states, 0, &arrays[5]) ||
      !model_array (mask_object, steps * variables, &mask_values, "observed"))
    goto done;
  if (mask_values) {
    mask = malloc (steps * variables);
    if (!mask) {
      PyErr_NoMemory ();
      goto done;
    }
    for (size_t i = 0; i < steps * variables; ++i) {
      if (mask_values[i] != 0 && mask_values[i] != 1) {
        PyErr_SetString (PyExc_ValueError, "observed entries must be zero or one");
        goto done;
      }
      mask[i] = (unsigned char)mask_values[i];
    }
  }
  specification.transition = arrays[0];
  specification.observation = arrays[1];
  specification.process_covariance = arrays[2];
  specification.measurement_covariance = arrays[3];
  specification.initial_mean = arrays[4];
  specification.initial_covariance = arrays[5];
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_kalman_filter (y, steps, variables, mask, &specification, &filter);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    ita_py_raise (module, status, NULL);
    goto done;
  }
  result = PyDict_New ();
  if (!result ||
      !model_set (
          result, "shape",
          Py_BuildValue ("(nnn)", (Py_ssize_t)steps, (Py_ssize_t)variables, (Py_ssize_t)states)) ||
      !model_set (result, "log_likelihood", PyFloat_FromDouble (filter->log_likelihood)) ||
      !model_matrix (module, result, "predicted_mean", filter->predicted_mean, steps, states) ||
      !model_tensor (module, result, "predicted_covariance", filter->predicted_covariance, 3,
                     (size_t[]){steps, states, states}) ||
      !model_matrix (module, result, "filtered_mean", filter->filtered_mean, steps, states) ||
      !model_tensor (module, result, "filtered_covariance", filter->filtered_covariance, 3,
                     (size_t[]){steps, states, states}) ||
      !model_matrix (module, result, "innovation", filter->innovation, steps, variables) ||
      !model_tensor (module, result, "innovation_covariance", filter->innovation_covariance, 3,
                     (size_t[]){steps, variables, variables})) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *counts = PyTuple_New ((Py_ssize_t)steps);
  if (!counts) {
    Py_CLEAR (result);
    goto done;
  }
  for (size_t i = 0; i < steps; ++i) {
    PyObject *count = PyLong_FromSize_t (filter->observed_count[i]);
    if (!count) {
      Py_DECREF (counts);
      Py_CLEAR (result);
      goto done;
    }
    PyTuple_SET_ITEM (counts, (Py_ssize_t)i, count);
  }
  if (!model_set (result, "observed_count", counts)) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *capsule = PyCapsule_New (filter, "itauba.kalman_filter", kalman_capsule_free);
  if (!capsule) {
    Py_CLEAR (result);
    goto done;
  }
  filter = NULL; /* The capsule owns the result even if dictionary insertion fails. */
  if (!model_set (result, "_native", capsule))
    Py_CLEAR (result);
done:
  ita_kalman_result_free (filter);
  free (y);
  free (mask_values);
  free (mask);
  for (size_t i = 0; i < 6; ++i)
    free (arrays[i]);
  return result;
}

/* RTS returns independent marginal moments while retaining no filter view. */
static PyObject *
py_kalman_smooth (PyObject *module, PyObject *object)
{
  PyObject *owner = NULL;
  ita_kalman_result *filter = kalman_pointer (object, &owner);
  ita_kalman_smooth_result *smooth = NULL;
  if (!filter)
    return NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_kalman_smooth (filter, &smooth);
  Py_END_ALLOW_THREADS Py_DECREF (owner);
  if (status != ITA_OK) {
    ita_py_raise (module, status, NULL);
    return NULL;
  }
  PyObject *result = PyDict_New ();
  if (!result ||
      !model_set (result, "shape",
                  Py_BuildValue ("(nn)", (Py_ssize_t)smooth->steps, (Py_ssize_t)smooth->states)) ||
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
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:kalman_sample", keywords, &object, &draws,
                                    &seed_object))
    return NULL;
  if (draws <= 0) {
    PyErr_SetString (PyExc_ValueError, "draws must be positive");
    return NULL;
  }
  uint64_t seed = 1;
  if (seed_object) {
    PyObject *index = PyNumber_Index (seed_object);
    if (!index)
      return NULL;
    unsigned long long value = PyLong_AsUnsignedLongLong (index);
    Py_DECREF (index);
    if (PyErr_Occurred ())
      return NULL;
    seed = (uint64_t)value;
  }
  PyObject *owner = NULL;
  ita_kalman_result *filter = kalman_pointer (object, &owner);
  if (!filter)
    return NULL;
  ita_matrix *draws_result = NULL;
  ita_rng rng;
  ita_rng_seed (&rng, seed);
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_kalman_sample (filter, (size_t)draws, &rng, &draws_result);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    Py_DECREF (owner);
    ita_py_raise (module, status, NULL);
    return NULL;
  }
  PyObject *result = itapy_tensor (module, draws_result->data, 3,
                                   (size_t[]){(size_t)draws, filter->steps, filter->states});
  Py_DECREF (owner);
  ita_matrix_free (draws_result);
  return result;
}

#if ITAUBA_WITH_BAYES
/* Accepted sampler keys are explicit so model misspellings cannot pass unnoticed. */
static const char *const bayes_names[] = {
    "warmup",          "samples",        "thin",        "chains",      "seed",
    "rate_a",          "rate_s",         "noise_shape", "noise_scale", "fixed_variance",
    "baseline_lambda", "baseline_ridge", NULL};

/* Parse the common Gibbs schedule and priors without converting model semantics. */
static int
bayes_options (PyObject *dictionary, ita_bayes_options *options, int check_keys)
{
  return (!check_keys || model_keys (dictionary, bayes_names)) &&
         model_size (dictionary, "warmup", &options->warmup) &&
         model_size (dictionary, "samples", &options->samples) &&
         model_size (dictionary, "thin", &options->thin) &&
         model_size (dictionary, "chains", &options->chains) &&
         model_seed (dictionary, "seed", &options->seed) &&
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
  return Py_BuildValue (
      "{s:n,s:n,s:n,s:n,s:K,s:d,s:d,s:d,s:d,s:d,s:d,s:d}", "warmup", (Py_ssize_t)options->warmup,
      "samples", (Py_ssize_t)options->samples, "thin", (Py_ssize_t)options->thin, "chains",
      (Py_ssize_t)options->chains, "seed", (unsigned long long)options->seed, "rate_a",
      options->rate_a, "rate_s", options->rate_s, "noise_shape", options->noise_shape,
      "noise_scale", options->noise_scale, "fixed_variance", options->fixed_variance,
      "baseline_lambda", options->baseline_lambda, "baseline_ridge", options->baseline_ridge);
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
  double *x = NULL, *references = NULL, *initial = NULL;
  size_t n, p, fixed_count = 0, reference_cols;
  ita_bayes_result *posterior = NULL;
  ita_bayes_options options = ita_bayes_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|OOO:bayes_fit", keywords, &x_object,
                                    &components, &reference_object, &initial_object,
                                    &options_object) ||
      !bayes_options (options_object, &options, 1))
    return NULL;
  if (components <= 0) {
    PyErr_SetString (PyExc_ValueError, "components must be positive");
    return NULL;
  }
  size_t k = (size_t)components;
  if (!ita_py_array (x_object, &x, &n, &p))
    goto done;
  if (k > SIZE_MAX / p) {
    PyErr_SetString (PyExc_OverflowError, "component dimensions overflow");
    goto done;
  }
  if (reference_object != Py_None) {
    if (!ita_py_array (reference_object, &references, &fixed_count, &reference_cols))
      goto done;
    if (reference_cols != p || fixed_count > k) {
      PyErr_SetString (PyExc_ValueError,
                       "references must have at most components rows and x.cols columns");
      goto done;
    }
  }
  if (!model_array (initial_object, k * p, &initial, "initial_s"))
    goto done;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_bayes_fit (x, n, p, k, references, fixed_count, initial, &options, &posterior);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    ita_py_raise (module, status, NULL);
    goto done;
  }
  size_t chains = posterior->chains, samples = posterior->samples;
  result = PyDict_New ();
  if (!result ||
      !model_tensor (module, result, "a", posterior->a, 4, (size_t[]){chains, samples, n, k}) ||
      !model_tensor (module, result, "s", posterior->s, 4, (size_t[]){chains, samples, k, p}) ||
      !model_tensor (module, result, "baseline", posterior->baseline, 4,
                     (size_t[]){chains, samples, n, p}) ||
      !model_matrix (module, result, "noise_variance", posterior->noise_variance, chains,
                     samples) ||
      !model_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps)))
    Py_CLEAR (result);
done:
  ita_bayes_result_free (posterior);
  free (x);
  free (references);
  free (initial);
  return result;
}

/* Diagnostics describe mixing heuristics, never certify it from reconstruction error. */
static PyObject *
py_bayes_diagnose (PyObject *module, PyObject *object)
{
  double *values = NULL;
  size_t chains, samples;
  if (!ita_py_array (object, &values, &chains, &samples))
    return NULL;
  ita_chain_diagnostic diagnostic = {0};
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_bayes_diagnose (values, chains, samples, &diagnostic);
  Py_END_ALLOW_THREADS free (values);
  PyObject *result = Py_BuildValue (
      "{s:d,s:d,s:d,s:d,s:d,s:n}", "mean", diagnostic.mean, "standard_deviation",
      diagnostic.standard_deviation, "split_rhat", diagnostic.split_rhat, "effective_sample_size",
      diagnostic.effective_sample_size, "monte_carlo_se", diagnostic.monte_carlo_se, "used_samples",
      (Py_ssize_t)diagnostic.used_samples);
  if (!result)
    return NULL;
  if (status != ITA_OK) {
    ita_py_raise (module, status, status == ITA_NUMERIC ? result : NULL);
    Py_DECREF (result);
    return NULL;
  }
  return result;
}

/* Smooth-baseline controls define a proper prior, independent of likelihood scale. */
static int
smooth_options (PyObject *dictionary, ita_bayes_smooth_options *options)
{
  static const char *const names[] = {"penalty",   "lambda", "ridge",   "variance",
                                      "asymmetry", "warmup", "samples", "thin",
                                      "chains",    "seed",   NULL};
  if (!model_keys (dictionary, names))
    return 0;
  PyObject *penalty = model_option (dictionary, "penalty");
  if (penalty) {
    const char *name = PyUnicode_Check (penalty) ? PyUnicode_AsUTF8 (penalty) : NULL;
    if (!name || (strcmp (name, "index_second") && strcmp (name, "cubic_spline"))) {
      PyErr_SetString (PyExc_ValueError, "penalty must be 'index_second' or 'cubic_spline'");
      return 0;
    }
    options->penalty =
        !strcmp (name, "cubic_spline") ? ITA_PRIOR_CUBIC_SPLINE : ITA_PRIOR_INDEX_SECOND;
  }
  return model_double (dictionary, "lambda", &options->lambda) &&
         model_double (dictionary, "ridge", &options->ridge) &&
         model_double (dictionary, "variance", &options->variance) &&
         model_double (dictionary, "asymmetry", &options->asymmetry) &&
         model_size (dictionary, "warmup", &options->warmup) &&
         model_size (dictionary, "samples", &options->samples) &&
         model_size (dictionary, "thin", &options->thin) &&
         model_size (dictionary, "chains", &options->chains) &&
         model_seed (dictionary, "seed", &options->seed);
}

/* Return a new smooth-model defaults dictionary on each call. */
static PyObject *
py_bayes_smooth_default (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  ita_bayes_smooth_options o = ita_bayes_smooth_default ();
  return Py_BuildValue ("{s:s,s:d,s:d,s:d,s:d,s:n,s:n,s:n,s:n,s:K}", "penalty", "index_second",
                        "lambda", o.lambda, "ridge", o.ridge, "variance", o.variance, "asymmetry",
                        o.asymmetry, "warmup", (Py_ssize_t)o.warmup, "samples",
                        (Py_ssize_t)o.samples, "thin", (Py_ssize_t)o.thin, "chains",
                        (Py_ssize_t)o.chains, "seed", (unsigned long long)o.seed);
}

/* Joint Gaussian draws or asymmetric Gibbs draws retain every scheduled baseline. */
static PyObject *
py_bayes_smooth (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"x", "axis", "prior_mean", "options", NULL};
  PyObject *object, *axis_object = Py_None, *mean_object = Py_None, *options_object = Py_None;
  PyObject *result = NULL;
  double *x = NULL, *axis = NULL, *mean = NULL;
  size_t rows, cols;
  ita_bayes_smooth_result *posterior = NULL;
  ita_bayes_smooth_options options = ita_bayes_smooth_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|OOO:bayes_smooth", keywords, &object,
                                    &axis_object, &mean_object, &options_object) ||
      !smooth_options (options_object, &options) || !ita_py_array (object, &x, &rows, &cols))
    return NULL;
  if (!model_array (axis_object, cols, &axis, "axis") ||
      !model_array (mean_object, rows * cols, &mean, "prior_mean"))
    goto done;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_bayes_smooth (x, rows, cols, axis, mean, &options, &posterior);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    ita_py_raise (module, status, NULL);
    goto done;
  }
  result = PyDict_New ();
  if (!result ||
      !model_tensor (module, result, "draws", posterior->draws, 4,
                     (size_t[]){posterior->chains, posterior->samples, rows, cols}) ||
      !model_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps)))
    Py_CLEAR (result);
done:
  ita_bayes_smooth_free (posterior);
  free (x);
  free (axis);
  free (mean);
  return result;
}

/* Extended controls nest the shared sampler, keeping the separate signal priors clear. */
static int
extended_options (PyObject *dictionary, ita_bayes_extended_options *options)
{
  static const char *const names[] = {"sampler", "reference_variance", "group_variance",
                                      "student_df", NULL};
  if (!model_keys (dictionary, names))
    return 0;
  /* Sampler value conversions can clear the outer dictionary, dropping its
     sole ownership of this nested dictionary while parsing is still active. */
  PyObject *sampler = model_option (dictionary, "sampler");
  Py_XINCREF (sampler);
  int valid_sampler = bayes_options (sampler, &options->sampler, 1);
  Py_XDECREF (sampler);
  return valid_sampler &&
         model_double (dictionary, "reference_variance", &options->reference_variance) &&
         model_double (dictionary, "group_variance", &options->group_variance) &&
         model_double (dictionary, "student_df", &options->student_df);
}

/* Retain the native posterior for conditional reconstruction/replication operations. */
static void
extended_capsule_free (PyObject *capsule)
{
  ita_bayes_extended_result *posterior = PyCapsule_GetPointer (capsule, "itauba.bayes_extended");
  if (posterior)
    ita_bayes_extended_result_free (posterior);
  else
    PyErr_Clear ();
}

/* Return a defaults dictionary whose nested sampler is independently owned. */
static PyObject *
py_bayes_extended_options_default (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  ita_bayes_extended_options options = ita_bayes_extended_options_default ();
  PyObject *result =
      Py_BuildValue ("{s:d,s:d,s:d}", "reference_variance", options.reference_variance,
                     "group_variance", options.group_variance, "student_df", options.student_df);
  if (result && !model_set (result, "sampler", bayes_options_dict (&options.sampler)))
    Py_CLEAR (result);
  return result;
}

/* Copy signed-reference hierarchy draws and retain an immutable native predictive source. */
static PyObject *
py_bayes_extended_fit (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keywords[] = {"x",           "reference_mean", "group_ids", "groups",
                             "fixed_count", "fixed_a",        "options",   NULL};
  PyObject *object, *reference_object, *ids_object = Py_None, *fixed_object = Py_None;
  PyObject *options_object = Py_None, *result = NULL;
  Py_ssize_t groups_arg = 1, fixed_arg = 0;
  double *x = NULL, *references = NULL, *id_values = NULL, *fixed_a = NULL;
  size_t *ids = NULL;
  size_t n, p, k, reference_cols;
  ita_bayes_extended_result *posterior = NULL;
  ita_bayes_extended_options options = ita_bayes_extended_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|OnnOO:bayes_extended_fit", keywords, &object,
                                    &reference_object, &ids_object, &groups_arg, &fixed_arg,
                                    &fixed_object, &options_object) ||
      !extended_options (options_object, &options))
    return NULL;
  if (groups_arg <= 0 || fixed_arg < 0) {
    PyErr_SetString (PyExc_ValueError, "groups must be positive and fixed_count nonnegative");
    return NULL;
  }
  if (!ita_py_array (object, &x, &n, &p) ||
      !ita_py_array (reference_object, &references, &k, &reference_cols))
    goto done;
  if (reference_cols != p || (size_t)fixed_arg > k || k > SIZE_MAX / n) {
    PyErr_SetString (PyExc_ValueError,
                     "reference_mean must be components by x.cols and fixed_count<=components");
    goto done;
  }
  if (!model_array (ids_object, n, &id_values, "group_ids") ||
      !model_array (fixed_object, n * k, &fixed_a, "fixed_a"))
    goto done;
  if (id_values) {
    ids = malloc (n * sizeof (*ids));
    if (!ids) {
      PyErr_NoMemory ();
      goto done;
    }
    for (size_t i = 0; i < n; ++i) {
      if (!isfinite (id_values[i]) || id_values[i] < 0 || id_values[i] >= (double)groups_arg ||
          floor (id_values[i]) != id_values[i]) {
        PyErr_SetString (PyExc_ValueError, "group_ids must be integers in [0,groups)");
        goto done;
      }
      ids[i] = (size_t)id_values[i];
    }
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_bayes_extended_fit (x, n, p, k, ids, (size_t)groups_arg, references, (size_t)fixed_arg,
                              fixed_a, &options, &posterior);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    ita_py_raise (module, status, NULL);
    goto done;
  }
  size_t chains = posterior->chains, samples = posterior->samples;
  result = PyDict_New ();
  if (!result ||
      !model_tensor (module, result, "a", posterior->a, 4, (size_t[]){chains, samples, n, k}) ||
      !model_tensor (module, result, "group_signals", posterior->group_signals, 5,
                     (size_t[]){chains, samples, posterior->groups, k, p}) ||
      !model_tensor (module, result, "global_signals", posterior->global_signals, 4,
                     (size_t[]){chains, samples, k, p}) ||
      !model_tensor (module, result, "baseline", posterior->baseline, 4,
                     (size_t[]){chains, samples, n, p}) ||
      !model_matrix (module, result, "noise_variance", posterior->noise_variance, chains,
                     samples) ||
      !model_tensor (module, result, "precision", posterior->precision, 4,
                     (size_t[]){chains, samples, n, p}) ||
      !model_set (result, "student_df", PyFloat_FromDouble (posterior->student_df)) ||
      !model_set (result, "sweeps", PyLong_FromSize_t (posterior->sweeps))) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *group_tuple = PyTuple_New ((Py_ssize_t)n);
  if (!group_tuple) {
    Py_CLEAR (result);
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    PyObject *id = PyLong_FromSize_t (posterior->group_ids[i]);
    if (!id) {
      Py_DECREF (group_tuple);
      Py_CLEAR (result);
      goto done;
    }
    PyTuple_SET_ITEM (group_tuple, (Py_ssize_t)i, id);
  }
  if (!model_set (result, "group_ids", group_tuple)) {
    Py_CLEAR (result);
    goto done;
  }
  PyObject *capsule = PyCapsule_New (posterior, "itauba.bayes_extended", extended_capsule_free);
  if (!capsule) {
    Py_CLEAR (result);
    goto done;
  }
  posterior = NULL;
  if (!model_set (result, "_native", capsule))
    Py_CLEAR (result);
done:
  ita_bayes_extended_result_free (posterior);
  free (x);
  free (references);
  free (id_values);
  free (fixed_a);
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
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|pO:bayes_extended_predict", keywords, &object,
                                    &add_noise, &seed_object))
    return NULL;
  PyObject *capsule = PyDict_Check (object) ? PyDict_GetItemString (object, "_native") : NULL;
  if (!capsule) {
    PyErr_SetString (PyExc_TypeError, "expected an unmodified bayes_extended_fit result");
    return NULL;
  }
  ita_bayes_extended_result *posterior = PyCapsule_GetPointer (capsule, "itauba.bayes_extended");
  if (!posterior)
    return NULL;
  /* Seed conversion can invoke __index__ and remove the dictionary's owner. */
  Py_INCREF (capsule);
  uint64_t seed = 1;
  if (seed_object) {
    PyObject *index = PyNumber_Index (seed_object);
    if (!index) {
      Py_DECREF (capsule);
      return NULL;
    }
    unsigned long long value = PyLong_AsUnsignedLongLong (index);
    Py_DECREF (index);
    if (PyErr_Occurred ()) {
      Py_DECREF (capsule);
      return NULL;
    }
    seed = (uint64_t)value;
  }
  ita_matrix *prediction = NULL;
  ita_status status;
  /* The retained capsule also survives concurrent key removal while C runs. */
  Py_BEGIN_ALLOW_THREADS status =
      ita_bayes_extended_predict (posterior, add_noise, seed, &prediction);
  Py_END_ALLOW_THREADS if (status != ITA_OK)
  {
    Py_DECREF (capsule);
    ita_py_raise (module, status, NULL);
    return NULL;
  }
  PyObject *result = itapy_tensor (module, prediction->data, 4,
                                   (size_t[]){posterior->chains, posterior->samples,
                                              posterior->observations, posterior->variables});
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
    {"bayes_extended_fit", (PyCFunction)(void (*) (void))py_bayes_extended_fit,
     METH_VARARGS | METH_KEYWORDS,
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
    {"bayes_extended_predict", (PyCFunction)(void (*) (void))py_bayes_extended_predict,
     METH_VARARGS | METH_KEYWORDS,
     "bayes_extended_predict(posterior, add_noise=False, seed=1)\n--\n\n"
     "Return owned predictions[chain,sample,observation,variable] for fitted rows.\n"
     "posterior is an unmodified bayes_extended_fit result. add_noise=False gives\n"
     "AS+B; True adds fresh Gaussian/Student-t errors using the local uint64 seed.\n"
     "This does not estimate new-row contributions or new-acquisition parameters."},
#endif
    {NULL, NULL, 0, NULL}};
