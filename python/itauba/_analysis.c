/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file _analysis.c
   \brief Native CPython adapters for decomposition, fitting and uncertainty.

   All input arrays become private copies before releasing the GIL. Compound results are dictionaries of independently owned arrays and
   reports. Numerical iteration limits raise an exception carrying the retained result; callbacks execute with the GIL and preserve the
   original Python exception. */
#include "native.h"
#include "itauba/calibration.h"
#include "itauba/model.h"
#include <float.h>

/* Reject misspelled options instead of silently changing scientific behaviour. */
static int
options_keys (PyObject *options, const char *const *keys)
{
  PyObject *key, *value;
  Py_ssize_t position = 0;
  if (!itapy_options (options)) return 0;
  if (!options || options == Py_None) return 1;
  while (PyDict_Next (options, &position, &key, &value)) {
    int found = 0;
    for (size_t i = 0; keys[i]; ++i) {
      int equal = PyUnicode_Check (key) && PyUnicode_CompareWithASCIIString (key, keys[i]) == 0;
      if (equal) { found = 1; break; }
    }
    if (!found) { PyErr_Format (PyExc_ValueError, "unknown option %R", key); return 0; }
  }
  return 1;
}

/* Return a borrowed optional dictionary value, using None for an absent key. */
static PyObject *
option_value (PyObject *options, const char *key)
{
  PyObject *value = options && options != Py_None ? PyDict_GetItemString (options, key) : NULL;
  return value ? value : Py_None;
}

/* Hold a dictionary value while conversion can run Python code. */
static int
option_input (PyObject *options, const char *key, itapy_input *input)
{
  PyObject *value = option_value (options, key);
  Py_INCREF (value);
  int valid = itapy_optional_input (value, input, key);
  Py_DECREF (value);
  return valid;
}

/* Seed conversion retains the entire uint64 domain rather than size_t bits. */
static int
seed_option (PyObject *options, uint64_t *seed)
{
  PyObject *object = option_value (options, "seed");
  if (object == Py_None) return 1;
  unsigned long long value = PyLong_AsUnsignedLongLong (object);
  if (PyErr_Occurred ()) return 0;
  *seed = (uint64_t)value;
  return 1;
}

/* Convert observed row identifiers to exact Python integers. */
static PyObject *
indices_list (const size_t *indices, size_t count)
{
  PyObject *out = PyList_New ((Py_ssize_t)count);
  if (!out) return NULL;
  for (size_t i = 0; i < count; ++i) {
    PyObject *value = PyLong_FromSize_t (indices[i]);
    if (!value) { Py_DECREF (out); return NULL; }
    PyList_SET_ITEM (out, (Py_ssize_t)i, value);
  }
  return out;
}

/* Build a decomposition dictionary, retaining shapes and the SVD report. */
static PyObject *
pca_dict (PyObject *module, const ita_pca_result *fit, const ita_report *report)
{
  PyObject *out = PyDict_New ();
  if (!out) return NULL;
  if (!itapy_dict_set (out, "mean", itapy_array (module, fit->mean, 1, fit->variables)) ||
      !itapy_dict_set (out, "singular_values", itapy_array (module, fit->singular_values, 1, fit->components)) ||
      !itapy_dict_set (out, "scores", itapy_array (module, fit->scores, fit->observations, fit->components)) ||
      !itapy_dict_set (out, "loadings", itapy_array (module, fit->loadings, fit->components, fit->variables)) ||
      !itapy_dict_set (out, "variance_ratio", itapy_array (module, fit->variance_ratio, 1, fit->components)) ||
      !itapy_dict_set (out, "report", itapy_report (report))) {
    Py_DECREF (out);
    return NULL;
  }
  return out;
}

/* Read only the arrays needed by projection/reconstruction; validate cross-shapes. */
static int
pca_inputs (PyObject *object, ita_pca_result *fit, itapy_input *mean, itapy_input *loadings, itapy_input *scores,
            int with_scores)
{
  memset (fit, 0, sizeof (*fit));
  if (!PyDict_Check (object)) { PyErr_SetString (PyExc_TypeError, "fit must be a PCA result dictionary"); return 0; }
  PyObject *m = PyDict_GetItemString (object, "mean");
  PyObject *l = PyDict_GetItemString (object, "loadings");
  PyObject *s = PyDict_GetItemString (object, "scores");
  if (!m || !l || (with_scores && !s)) {
    PyErr_SetString (PyExc_ValueError, "PCA fit requires mean, loadings and training scores");
    return 0;
  }
  if (!itapy_input_get (m, mean, "mean") || !itapy_input_get (l, loadings, "loadings") ||
      (with_scores && !itapy_input_get (s, scores, "scores")))
    return 0;
  if (mean->count != loadings->cols || (with_scores && scores->cols != loadings->rows)) {
    PyErr_SetString (PyExc_ValueError, "inconsistent PCA result array shapes");
    return 0;
  }
  fit->variables = loadings->cols;
  fit->components = loadings->rows;
  fit->mean = mean->data;
  fit->loadings = loadings->data;
  fit->observations = scores->rows;
  fit->scores = scores->data;
  return 1;
}

/* Centre observations and fit a thin PCA using bounded SVD controls. */
static PyObject *
py_pca (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "components", "control", NULL};
  PyObject *x, *control = Py_None, *out = NULL, *r = NULL;
  Py_ssize_t components;
  itapy_input input = {0};
  ita_pca_result *fit = NULL;
  ita_report report = {ITA_STOP_NONE, 0, INFINITY};
  ita_control c = {100, 0, 8 * DBL_EPSILON};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:pca", keys, &x, &components, &control) ||
      !itapy_input_get (x, &input, "x") || !itapy_control (control, &c))
    goto done;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "components must be positive"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_pca (input.data, input.rows, input.cols, (size_t)components, &c, &fit, &report);
  Py_END_ALLOW_THREADS if (fit) out = pca_dict (module, fit, &report);
  if (PyErr_Occurred ()) goto done;
  r = itapy_report (&report);
  if (!r || !itapy_status (module, status, out, r)) { Py_CLEAR (out); goto done; }
done:
  Py_XDECREF (r);
  ita_pca_free (fit);
  itapy_input_clear (&input);
  return out;
}

/* Reuse a fitted PCA decomposition without running SVD again. */
static PyObject *
py_pca_transform (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"fit", "x", NULL};
  PyObject *object, *x, *out = NULL;
  itapy_input mean = {0}, loadings = {0}, scores = {0}, input = {0};
  ita_pca_result fit;
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO:pca_transform", keys, &object, &x) ||
      !pca_inputs (object, &fit, &mean, &loadings, &scores, 0) || !itapy_input_get (x, &input, "x"))
    goto done;
  if (input.cols != fit.variables) {
    PyErr_SetString (PyExc_ValueError, "x columns differ from PCA variables");
    goto done;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_pca_transform (&fit, input.data, input.rows, &result);
  Py_END_ALLOW_THREADS out = itapy_matrix_result (module, status, result);
done:
  itapy_input_clear (&mean);
  itapy_input_clear (&loadings);
  itapy_input_clear (&scores);
  itapy_input_clear (&input);
  return out;
}

/* Reconstruct supplied scores, or the fit's training observations when omitted. */
static PyObject *
py_pca_reconstruct (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"fit", "scores", NULL};
  PyObject *object, *s = Py_None, *out = NULL;
  itapy_input mean = {0}, loadings = {0}, training = {0}, input = {0};
  ita_pca_result fit;
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|O:pca_reconstruct", keys, &object, &s) ||
      !pca_inputs (object, &fit, &mean, &loadings, &training, s == Py_None) ||
      !itapy_optional_input (s, &input, "scores"))
    goto done;
  if (s != Py_None && input.cols != fit.components) {
    PyErr_SetString (PyExc_ValueError, "scores columns differ from PCA components");
    goto done;
  }
  size_t rows = s == Py_None ? fit.observations : input.rows;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_pca_reconstruct (&fit, input.data, rows, &result);
  Py_END_ALLOW_THREADS out = itapy_matrix_result (module, status, result);
done:
  itapy_input_clear (&mean);
  itapy_input_clear (&loadings);
  itapy_input_clear (&training);
  itapy_input_clear (&input);
  return out;
}

/* Parse symbolic or integer methods without relying on enum integer coincidence. */
static int
method_index (PyObject *object, const char *const *names, size_t count, int *method)
{
  if (PyUnicode_Check (object)) {
    for (size_t i = 0; i < count; ++i)
      if (PyUnicode_CompareWithASCIIString (object, names[i]) == 0) { *method = (int)i; return 1; }
    PyErr_Format (PyExc_ValueError, "unknown method %R", object);
    return 0;
  }
  long value = PyLong_AsLong (object);
  if (PyErr_Occurred ()) return 0;
  if (value < 0 || (unsigned long)value >= count) {
    PyErr_SetString (PyExc_ValueError, "method index is out of range");
    return 0;
  }
  *method = (int)value;
  return 1;
}

/* Preserve exact selected-row indices/counts alongside copied signal rows. */
static PyObject *
extraction_dict (PyObject *module, const ita_extract_result *result, size_t observations)
{
  PyObject *out = PyDict_New ();
  if (!out) return NULL;
  if (!itapy_dict_set (out, "signals",
                       itapy_array (module, result->signals->data, result->signals->rows, result->signals->cols)) ||
      !itapy_dict_set (out, "indices", indices_list (result->indices, result->signals->rows)) ||
      !itapy_dict_set (out, "counts",
                       result->counts ? indices_list (result->counts, observations) : Py_NewRef (Py_None)) ||
      !itapy_dict_set (out, "report", itapy_report (&result->report))) {
    Py_DECREF (out);
    return NULL;
  }
  return out;
}

/* Validate the separate exchange and SVD controls used by extract/ensemble. */
static int
extract_options (PyObject *object, ita_extract_options *options)
{
  static const char *const keys[] = {"starts", "projections", "seed", "control", "svd_control", NULL};
  *options = ita_extract_options_default ();
  return options_keys (object, keys) && itapy_size (object, "starts", &options->starts) &&
         itapy_size (object, "projections", &options->projections) && seed_option (object, &options->seed) &&
         itapy_control (option_value (object, "control"), &options->control) &&
         itapy_control (option_value (object, "svd_control"), &options->svd_control);
}

/* Select general observed rows with N-FINDR, ATGP or PPI. */
static PyObject *
py_extract (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "components", "method", "options", NULL};
  static const char *const names[] = {"nfindr", "atgp", "ppi"};
  PyObject *x, *method = NULL, *options = Py_None, *out = NULL;
  Py_ssize_t components;
  int selection = ITA_NFINDR;
  itapy_input input = {0};
  ita_extract_options config;
  ita_extract_result *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|OO:extract", keys, &x, &components, &method, &options) ||
      !itapy_input_get (x, &input, "x") || !extract_options (options, &config) ||
      (method && !method_index (method, names, 3, &selection)))
    goto done;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "components must be positive"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_extract (input.data, input.rows, input.cols, (size_t)components,
                                               (ita_extract_method)selection, &config, &result);
  Py_END_ALLOW_THREADS if (result) out = extraction_dict (module, result, input.rows);
  if (PyErr_Occurred ()) goto done;
  PyObject *report = result ? itapy_report (&result->report) : NULL;
  if (!itapy_status (module, status, out, report)) Py_CLEAR (out);
  Py_XDECREF (report);
done:
  ita_extract_free (result);
  itapy_input_clear (&input);
  return out;
}

/* VCA adds explicit branch/SNR diagnostics to the shared extraction result. */
static PyObject *
py_vca (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "components", "options", NULL};
  static const char *const option_keys[] = {"seed", "branch", "svd_control", NULL};
  static const char *const branches[] = {"auto", "low", "high"};
  PyObject *x, *options = Py_None, *out = NULL, *diagnostic = NULL, *report = NULL;
  Py_ssize_t components;
  itapy_input input = {0};
  ita_vca_options config = ita_vca_options_default ();
  ita_vca_diagnostics info = {0};
  ita_extract_result *result = NULL;
  int branch = config.branch;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:vca", keys, &x, &components, &options) ||
      !itapy_input_get (x, &input, "x") || !options_keys (options, option_keys) ||
      !seed_option (options, &config.seed) ||
      !itapy_control (option_value (options, "svd_control"), &config.svd_control))
    goto done;
  if (option_value (options, "branch") != Py_None &&
      !method_index (option_value (options, "branch"), branches, 3, &branch))
    goto done;
  config.branch = (ita_vca_branch)branch;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "components must be positive"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_vca (input.data, input.rows, input.cols, (size_t)components, &config, &result, &info);
  Py_END_ALLOW_THREADS report = itapy_report (&info.svd_report);
  if (!report) goto done;
  if (result) {
    out = extraction_dict (module, result, input.rows);
    diagnostic = PyDict_New ();
    if (!out || !diagnostic || !itapy_dict_set (diagnostic, "snr_db", PyFloat_FromDouble (info.snr_db)) ||
        !itapy_dict_set (diagnostic, "threshold_db", PyFloat_FromDouble (info.threshold_db)) ||
        !itapy_dict_set (diagnostic, "branch", PyLong_FromLong (info.branch)) ||
        !itapy_dict_set (diagnostic, "svd_report", Py_NewRef (report))) {
      Py_CLEAR (out);
      goto done;
    }
    if (!itapy_dict_set (out, "diagnostics", diagnostic)) { diagnostic = NULL; Py_CLEAR (out); goto done; }
    diagnostic = NULL;
  }
  if (!itapy_status (module, status, out, report)) Py_CLEAR (out);
done:
  Py_XDECREF (report);
  Py_XDECREF (diagnostic);
  ita_extract_free (result);
  itapy_input_clear (&input);
  return out;
}

/* FIPPI may grow beyond its seed count; expose the actual selected rows. */
static PyObject *
py_fippi (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "initial_components", "control", NULL};
  PyObject *x, *control = Py_None, *out = NULL;
  Py_ssize_t components;
  itapy_input input = {0};
  ita_extract_result *result = NULL;
  ita_fippi_options config = ita_fippi_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:fippi", keys, &x, &components, &control) ||
      !itapy_input_get (x, &input, "x") || !itapy_control (control, &config.control))
    goto done;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "initial_components must be positive"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_fippi (input.data, input.rows, input.cols, (size_t)components, &config, &result);
  Py_END_ALLOW_THREADS if (result) out = extraction_dict (module, result, input.rows);
  if (PyErr_Occurred ()) goto done;
  PyObject *report = result ? itapy_report (&result->report) : NULL;
  if (!itapy_status (module, status, out, report)) Py_CLEAR (out);
  Py_XDECREF (report);
done:
  ita_extract_free (result);
  itapy_input_clear (&input);
  return out;
}

/* Integrals use supplied physical coordinates and retain amplitude*coordinate units. */
static PyObject *
py_band_integral (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"axis", "x", "lower", "upper", "subtract_line", NULL};
  PyObject *axis, *x, *out = NULL;
  double lower, upper;
  int subtract = 0;
  itapy_input t = {0}, input = {0};
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OOdd|p:band_integral", keys, &axis, &x, &lower, &upper, &subtract) ||
      !itapy_input_get (axis, &t, "axis") || !itapy_input_get (x, &input, "x"))
    goto done;
  if (t.count != input.cols) { PyErr_SetString (PyExc_ValueError, "axis length must equal x columns"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_band_integral (t.data, input.data, input.rows, input.cols, lower, upper, subtract, &result);
  Py_END_ALLOW_THREADS out = itapy_matrix_result (module, status, result);
done:
  itapy_input_clear (&t);
  itapy_input_clear (&input);
  return out;
}

/* Scalar distance; undefined norms/correlations remain recoverable failures. */
static PyObject *
py_distance (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"first", "second", "method", NULL};
  static const char *const names[] = {"euclidean", "sam", "cosine", "correlation", "sid"};
  PyObject *a, *b, *method = NULL, *out = NULL;
  int index = ITA_DISTANCE_EUCLIDEAN;
  itapy_input first = {0}, second = {0};
  double distance;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|O:distance", keys, &a, &b, &method) ||
      !itapy_input_get (a, &first, "first") || !itapy_input_get (b, &second, "second") ||
      (method && !method_index (method, names, 5, &index)))
    goto done;
  if (first.count != second.count) { PyErr_SetString (PyExc_ValueError, "distance vector lengths differ"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_distance (first.data, second.data, first.count, (ita_distance_method)index, &distance);
  Py_END_ALLOW_THREADS if (itapy_status (module, status, NULL, NULL)) out = PyFloat_FromDouble (distance);
done:
  itapy_input_clear (&first);
  itapy_input_clear (&second);
  return out;
}

/* Composition entropy is distinct from posterior or Monte Carlo uncertainty. */
static PyObject *
py_entropy (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", NULL};
  PyObject *x;
  itapy_input input = {0};
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O:entropy", keys, &x) || !itapy_input_get (x, &input, "x"))
    return NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_entropy (input.data, input.rows, input.cols, &result);
  Py_END_ALLOW_THREADS itapy_input_clear (&input);
  return itapy_matrix_result (module, status, result);
}

/* Average consecutive rows; columns are variables, not time points. */
static PyObject *
py_block_average (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "block_size", "drop", NULL};
  PyObject *x;
  Py_ssize_t block;
  int drop = 0;
  itapy_input input = {0};
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|p:block_average", keys, &x, &block, &drop) ||
      !itapy_input_get (x, &input, "x"))
    return NULL;
  if (block <= 0) {
    itapy_input_clear (&input);
    PyErr_SetString (PyExc_ValueError, "block_size must be positive");
    return NULL;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_block_average (input.data, input.rows, input.cols, (size_t)block, drop, &result);
  Py_END_ALLOW_THREADS itapy_input_clear (&input);
  return itapy_matrix_result (module, status, result);
}

/* Biased autocorrelation over ordered rows, retaining lag zero. */
static PyObject *
py_autocorrelation (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "max_lag", NULL};
  PyObject *x;
  Py_ssize_t lag;
  itapy_input input = {0};
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On:autocorrelation", keys, &x, &lag) ||
      !itapy_input_get (x, &input, "x"))
    return NULL;
  if (lag < 0) {
    itapy_input_clear (&input);
    PyErr_SetString (PyExc_ValueError, "max_lag cannot be negative");
    return NULL;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_autocorrelation (input.data, input.rows, input.cols, (size_t)lag, &result);
  Py_END_ALLOW_THREADS itapy_input_clear (&input);
  return itapy_matrix_result (module, status, result);
}

/* Mean row distances at lags 1..max_lag, without dropping undefined pairs. */
static PyObject *
py_lag_distances (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "max_lag", "method", NULL};
  static const char *const names[] = {"euclidean", "sam", "cosine", "correlation", "sid"};
  PyObject *x, *method = NULL;
  Py_ssize_t lag;
  int index = ITA_DISTANCE_EUCLIDEAN;
  itapy_input input = {0};
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:lag_distances", keys, &x, &lag, &method) ||
      !itapy_input_get (x, &input, "x") || (method && !method_index (method, names, 5, &index))) {
    itapy_input_clear (&input);
    return NULL;
  }
  if (lag <= 0) {
    itapy_input_clear (&input);
    PyErr_SetString (PyExc_ValueError, "max_lag must be positive");
    return NULL;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_lag_distances (input.data, input.rows, input.cols, (size_t)lag, (ita_distance_method)index, &result);
  Py_END_ALLOW_THREADS itapy_input_clear (&input);
  return itapy_matrix_result (module, status, result);
}

/* Convert factors together so their independent arrays retain a common report. */
static PyObject *
unmix_dict (PyObject *module, const ita_unmix_result *result)
{
  PyObject *out = PyDict_New ();
  if (!out) return NULL;
  if (!itapy_dict_set (out, "a", itapy_array (module, result->a->data, result->a->rows, result->a->cols)) ||
      !itapy_dict_set (out, "s", itapy_array (module, result->s->data, result->s->rows, result->s->cols)) ||
      !itapy_dict_set (out, "residual",
                       itapy_array (module, result->residual->data, result->residual->rows, result->residual->cols)) ||
      !itapy_dict_set (out, "report", itapy_report (&result->report)) ||
      !itapy_dict_set (out, "inner_report", itapy_report (&result->inner_report)) ||
      !itapy_dict_set (out, "history",
                       result->history_length ? itapy_array (module, result->history, 1, result->history_length)
                                              : Py_NewRef (Py_None))) {
    Py_DECREF (out);
    return NULL;
  }
  return out;
}

/* Copy retained factors into Python before attaching any solver exception. */
static PyObject *
unmix_output (PyObject *module, ita_status status, ita_unmix_result *result)
{
  PyObject *out = result ? unmix_dict (module, result) : NULL;
  ita_unmix_result_free (result);
  if (!PyErr_Occurred ()) {
    PyObject *report = out ? PyDict_GetItemString (out, "report") : NULL;
    if (!itapy_status (module, status, out, report)) Py_CLEAR (out);
  }
  return out;
}

/* Fit exact references; FCLS enforces closure inside optimisation. */
static PyObject *
py_fit (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "references", "method", "control", NULL};
  static const char *const names[] = {"ucls", "nnls", "fcls"};
  PyObject *x, *references, *method = NULL, *control = Py_None, *out = NULL;
  int index = ITA_NNLS;
  itapy_input input = {0}, signals = {0};
  ita_control config = ita_control_default ();
  ita_unmix_result *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|OO:fit", keys, &x, &references, &method, &control) ||
      !itapy_input_get (x, &input, "x") || !itapy_input_get (references, &signals, "references") ||
      !itapy_control (control, &config) || (method && !method_index (method, names, 3, &index)))
    goto done;
  if (signals.cols != input.cols) {
    PyErr_SetString (PyExc_ValueError, "reference and observation column counts differ");
    goto done;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_fit (input.data, input.rows, input.cols, signals.data, signals.rows, (ita_fit_method)index, &config, &result);
  Py_END_ALLOW_THREADS out = unmix_output (module, status, result);
done:
  itapy_input_clear (&input);
  itapy_input_clear (&signals);
  return out;
}

/* The MCR variants share borrowed input shapes and the same retained factors. */
static PyObject *
mcr_call (PyObject *module, PyObject *args, PyObject *kwargs, ita_model_method method)
{
  static char *keys[] = {"x", "components", "options", NULL};
#define MCR_KEYS "nonnegative", "closure", "fixed", "initial_s", "seed", "control", "inner"
  static const char *const common_keys[] = {MCR_KEYS, NULL};
  static const char *const ridge_keys[] = {MCR_KEYS, "lambda_a", "lambda_s", NULL};
  static const char *const huber_keys[] = {MCR_KEYS, "delta", "weights", "observed", NULL};
  static const char *const smooth_keys[] = {MCR_KEYS, "smoothness", "lambda_a", "lambda_s", NULL};
#undef MCR_KEYS
  ita_mcr_options ordinary = {0};
  ita_ridge_mcr_options ridge = {0};
  ita_huber_mcr_options huber = {0};
  ita_smooth_mcr_options smooth = {0};
  ita_mcr_options *config;
  const char *signature;
  const char *const *option_keys;
  switch (method) {
    case ITA_MODEL_RIDGE_MCR:
      ridge = ita_ridge_mcr_options_default ();
      config = &ridge.mcr;
      signature = "On|O:ridge_mcr";
      option_keys = ridge_keys;
      break;
    case ITA_MODEL_HUBER_MCR:
      huber = ita_huber_mcr_options_default ();
      config = &huber.mcr;
      signature = "On|O:huber_mcr";
      option_keys = huber_keys;
      break;
    case ITA_MODEL_SMOOTH_MCR:
      smooth = ita_smooth_mcr_options_default ();
      config = &smooth.mcr;
      signature = "On|O:smooth_mcr";
      option_keys = smooth_keys;
      break;
    default:
      ordinary = ita_mcr_options_default ();
      config = &ordinary;
      signature = "On|O:mcr";
      option_keys = common_keys;
      break;
  }
  PyObject *x, *options = Py_None, *out = NULL;
  Py_ssize_t components;
  itapy_input input = {0}, fixed = {0}, initial = {0}, weights = {0}, observed = {0};
  unsigned char *mask = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, signature, keys, &x, &components, &options) ||
      !itapy_input_get (x, &input, "x") || !options_keys (options, option_keys) ||
      !itapy_bool (options, "nonnegative", &config->nonnegative) ||
      !itapy_bool (options, "closure", &config->closure) ||
      !seed_option (options, &config->seed) || !itapy_control (option_value (options, "control"), &config->control) ||
      !itapy_control (option_value (options, "inner"), &config->inner) ||
      !option_input (options, "fixed", &fixed) || !option_input (options, "initial_s", &initial))
    goto done;
  if (components <= 0 || (fixed.data && (fixed.cols != input.cols || fixed.rows > (size_t)components)) ||
      (initial.data && (initial.cols != input.cols || initial.rows != (size_t)components))) {
    PyErr_SetString (PyExc_ValueError, "components or fixed/initial_s shapes are inconsistent");
    goto done;
  }
  config->fixed = fixed.data;
  config->fixed_count = fixed.rows;
  config->initial_s = initial.data;
  if (method == ITA_MODEL_RIDGE_MCR &&
      (!itapy_double (options, "lambda_a", &ridge.lambda_a) || !itapy_double (options, "lambda_s", &ridge.lambda_s)))
    goto done;
  if (method == ITA_MODEL_SMOOTH_MCR &&
      (!itapy_double (options, "smoothness", &smooth.smoothness) ||
       !itapy_double (options, "lambda_a", &smooth.lambda_a) ||
       !itapy_double (options, "lambda_s", &smooth.lambda_s)))
    goto done;
  if (method == ITA_MODEL_HUBER_MCR) {
    if (!itapy_double (options, "delta", &huber.delta) || !option_input (options, "weights", &weights) ||
        !option_input (options, "observed", &observed))
      goto done;
    if (weights.data && (weights.count != input.cols || (weights.rows != 1 && weights.cols != 1))) {
      PyErr_SetString (PyExc_ValueError, "weights must contain one value per channel");
      goto done;
    }
    if (observed.data && (observed.rows != input.rows || observed.cols != input.cols)) {
      PyErr_SetString (PyExc_ValueError, "observed must match the shape of x");
      goto done;
    }
    if (!itapy_mask (&observed, &mask, "observed")) goto done;
    huber.weights = weights.data;
    huber.observed = mask;
  }
  size_t n = input.rows, p = input.cols, k = (size_t)components;
  ita_unmix_result *result = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS
  switch (method) {
    case ITA_MODEL_RIDGE_MCR: status = ita_ridge_mcr (input.data, n, p, k, &ridge, &result); break;
    case ITA_MODEL_HUBER_MCR: status = ita_huber_mcr (input.data, n, p, k, &huber, &result); break;
    case ITA_MODEL_SMOOTH_MCR: status = ita_smooth_mcr (input.data, n, p, k, &smooth, &result); break;
    default: status = ita_mcr (input.data, n, p, k, &ordinary, &result); break;
  }
  Py_END_ALLOW_THREADS out = unmix_output (module, status, result);
done:
  itapy_input_clear (&input);
  itapy_input_clear (&fixed);
  itapy_input_clear (&initial);
  itapy_input_clear (&weights);
  itapy_input_clear (&observed);
  free (mask);
  return out;
}

/* Fit factors by ordinary alternating least squares. */
static PyObject *
py_mcr (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return mcr_call (module, args, kwargs, ITA_MODEL_MCR);
}

/* Fit factors with ridge penalties on their squared norms. */
static PyObject *
py_ridge_mcr (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return mcr_call (module, args, kwargs, ITA_MODEL_RIDGE_MCR);
}

/* Fit a masked matrix with weighted Huber loss. */
static PyObject *
py_huber_mcr (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return mcr_call (module, args, kwargs, ITA_MODEL_HUBER_MCR);
}

/* Penalise changes in the slope of free spectra across channels. */
static PyObject *
py_smooth_mcr (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return mcr_call (module, args, kwargs, ITA_MODEL_SMOOTH_MCR);
}

/* Copy count data and a shared or row-specific known background. */
static PyObject *
py_poisson_nmf (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "components", "options", NULL};
  static const char *const option_keys[] = {"background", "fixed", "initial_s", "seed", "control", NULL};
  PyObject *x, *options = Py_None, *out = NULL;
  Py_ssize_t components;
  itapy_input input = {0}, fixed = {0}, initial = {0}, background = {0};
  ita_poisson_options config = ita_poisson_options_default ();
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "On|O:poisson_nmf", keys, &x, &components, &options) ||
      !itapy_input_get (x, &input, "x") || !options_keys (options, option_keys) ||
      !seed_option (options, &config.seed) || !itapy_control (option_value (options, "control"), &config.control) ||
      !option_input (options, "fixed", &fixed) || !option_input (options, "initial_s", &initial) ||
      !option_input (options, "background", &background))
    goto done;
  size_t n = input.rows, p = input.cols;
  if (components <= 0 || (fixed.data && (fixed.cols != p || fixed.rows > (size_t)components)) ||
      (initial.data && (initial.cols != p || initial.rows != (size_t)components))) {
    PyErr_SetString (PyExc_ValueError, "components or fixed/initial_s shapes are inconsistent");
    goto done;
  }
  if (background.data && (background.cols != p || (background.rows != 1 && background.rows != n))) {
    PyErr_SetString (PyExc_ValueError, "background must be one row or have the shape of x");
    goto done;
  }
  config.fixed = fixed.data;
  config.fixed_count = fixed.rows;
  config.initial_s = initial.data;
  config.background = background.data;
  config.background_stride = background.rows > 1 ? p : 0;
  ita_unmix_result *result = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_poisson_nmf (input.data, n, p, (size_t)components, &config, &result);
  Py_END_ALLOW_THREADS out = unmix_output (module, status, result);
done:
  itapy_input_clear (&input);
  itapy_input_clear (&fixed);
  itapy_input_clear (&initial);
  itapy_input_clear (&background);
  return out;
}

/* The reusable PLS1 model owns independent numerical storage through a capsule. */
static void
pls1_destroy (PyObject *capsule)
{
  ita_pls1_result *model = PyCapsule_GetPointer (capsule, "itauba.pls1");
  if (model) ita_pls1_free (model);
  else PyErr_Clear ();
}

/* Fit labelled calibration data and expose inspectable copies of the fitted coefficients. */
static PyObject *
py_pls1 (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"x", "y", "components", NULL};
  PyObject *x, *y, *out = NULL;
  Py_ssize_t components;
  itapy_input input = {0}, response = {0};
  ita_pls1_result *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OOn:pls1", keys, &x, &y, &components) ||
      !itapy_input_get (x, &input, "x") || !itapy_input_get (y, &response, "y"))
    goto done;
  if (components <= 0 || response.count != input.rows || (response.rows != 1 && response.cols != 1)) {
    PyErr_SetString (PyExc_ValueError, "components must be positive and y must contain one response per row of x");
    goto done;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_pls1 (input.data, response.data, input.rows, input.cols, (size_t)components, &result);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  out = PyDict_New ();
  if (!out) goto done;
  PyObject *model = PyCapsule_New (result, "itauba.pls1", pls1_destroy);
  if (!model) { Py_CLEAR (out); goto done; }
  if (!itapy_dict_set (out, "mean", itapy_array (module, result->mean, 1, result->variables)) ||
      !itapy_dict_set (out, "coefficients", itapy_array (module, result->coefficients, 1, result->variables)) ||
      !itapy_dict_set (out, "intercept", PyFloat_FromDouble (result->intercept)) ||
      !itapy_dict_set (out, "response_mean", PyFloat_FromDouble (result->response_mean)) ||
      !itapy_dict_set (out, "components", PyLong_FromSize_t (result->components)) ||
      !itapy_dict_set (out, "report", itapy_report (&result->report)) ||
      PyDict_SetItemString (out, "model", model) < 0)
    Py_CLEAR (out);
  Py_DECREF (model);
  result = NULL; /* The capsule now owns the fit, including on Python allocation failure. */
done:
  ita_pls1_free (result);
  itapy_input_clear (&response);
  itapy_input_clear (&input);
  return out;
}

/* Borrow the stored model with a strong reference across conversion and GIL release. */
static PyObject *
py_pls1_predict (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"fit", "x", NULL};
  PyObject *fit, *x, *out = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO:pls1_predict", keys, &fit, &x)) return NULL;
  PyObject *model = PyDict_Check (fit) ? PyDict_GetItemString (fit, "model") : fit;
  if (!model || !PyCapsule_IsValid (model, "itauba.pls1")) {
    PyErr_SetString (PyExc_TypeError, "fit must contain a retained pls1 model");
    return NULL;
  }
  const ita_pls1_result *result = PyCapsule_GetPointer (model, "itauba.pls1");
  Py_INCREF (model);
  itapy_input input = {0};
  if (!itapy_input_get (x, &input, "x")) goto done;
  if (input.cols != result->variables) {
    PyErr_SetString (PyExc_ValueError, "prediction column count differs from the calibration data");
    goto done;
  }
  ita_matrix *prediction = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_pls1_predict (result, input.data, input.rows, &prediction);
  Py_END_ALLOW_THREADS out = itapy_matrix_result (module, status, prediction);
done:
  itapy_input_clear (&input);
  Py_DECREF (model);
  return out;
}

/* Summarise complete draws without assigning them an implicit posterior law. */
static PyObject *
py_draw_summarise (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"values", "lower_probability", "upper_probability", "thresholds", NULL};
  PyObject *values, *thresholds = Py_None, *out = NULL;
  double lower = .025, upper = .975;
  itapy_input input = {0}, threshold = {0};
  ita_draw_summary *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|ddO:draw_summarise", keys, &values, &lower, &upper, &thresholds) ||
      !itapy_input_get (values, &input, "values") || !itapy_optional_input (thresholds, &threshold, "thresholds"))
    goto done;
  if (threshold.data && threshold.count != input.cols) {
    PyErr_SetString (PyExc_ValueError, "threshold length differs from variable count");
    goto done;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_draw_summarise (input.data, input.rows, input.cols, lower, upper, threshold.data, &result);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  out = PyDict_New ();
  if (!out) goto done;
  if (!itapy_dict_set (out, "mean", itapy_array (module, result->mean, 1, result->variables)) ||
      !itapy_dict_set (out, "standard_deviation",
                       itapy_array (module, result->standard_deviation, 1, result->variables)) ||
      !itapy_dict_set (out, "lower", itapy_array (module, result->lower, 1, result->variables)) ||
      !itapy_dict_set (out, "median", itapy_array (module, result->median, 1, result->variables)) ||
      !itapy_dict_set (out, "upper", itapy_array (module, result->upper, 1, result->variables)) ||
      !itapy_dict_set (out, "exceedance",
                       result->exceedance ? itapy_array (module, result->exceedance, 1, result->variables)
                                          : Py_NewRef (Py_None)))
    Py_CLEAR (out);
done:
  ita_draw_summary_free (result);
  itapy_input_clear (&input);
  itapy_input_clear (&threshold);
  return out;
}

/* Check explicitly supplied tensor dimensions without overflowing their product. */
static int
draw_dimensions (Py_ssize_t draws, Py_ssize_t rows, Py_ssize_t cols, size_t count)
{
  if (draws <= 0 || rows <= 0 || cols <= 0 || (size_t)draws > SIZE_MAX / (size_t)rows ||
      (size_t)draws * (size_t)rows > SIZE_MAX / (size_t)cols || (size_t)draws * (size_t)rows * (size_t)cols != count) {
    PyErr_SetString (PyExc_ValueError, "draws*rows*cols must match the supplied finite values");
    return 0;
  }
  return 1;
}

typedef struct {
  PyObject *module, *callback;
} callback_context;

/* The outer wrapper deliberately retains the GIL for Python callbacks. Each callback receives an owned copy, so retaining it is safe after
   return. */
static ita_status
python_transform (const double *draw, size_t rows, size_t cols, void *opaque, double *output, size_t output_size)
{
  callback_context *context = opaque;
  PyObject *argument = itapy_array (context->module, draw, rows, cols);
  if (!argument) return ITA_ALLOC;
  PyObject *answer = PyObject_CallOneArg (context->callback, argument);
  Py_DECREF (argument);
  if (!answer) return ITA_INVALID;
  itapy_input values = {0};
  int valid = itapy_input_get (answer, &values, "callback result");
  Py_DECREF (answer);
  if (valid && values.count != output_size) {
    PyErr_SetString (PyExc_ValueError, "callback output length differs from output_size");
    valid = 0;
  }
  if (valid) memcpy (output, values.data, output_size * sizeof (double));
  itapy_input_clear (&values);
  return valid ? ITA_OK : ITA_INVALID;
}

/* Propagate every complete draw; callback exceptions abort and are not replaced. */
static PyObject *
py_draw_propagate (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"values", "draws", "rows", "cols", "output_size", "transform", NULL};
  PyObject *values, *transform;
  Py_ssize_t draws, rows, cols, output_size;
  double *input = NULL;
  size_t count = 0;
  ita_matrix *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OnnnnO:draw_propagate", keys, &values, &draws, &rows, &cols,
                                    &output_size, &transform))
    return NULL;
  if (!PyCallable_Check (transform)) { PyErr_SetString (PyExc_TypeError, "transform must be callable"); return NULL; }
  if (output_size <= 0) { PyErr_SetString (PyExc_ValueError, "output_size must be positive"); return NULL; }
  if (!itapy_flat_get (values, &input, &count, "values") || !draw_dimensions (draws, rows, cols, count)) {
    free (input);
    return NULL;
  }
  callback_context context = {module, transform};
  ita_status status = ita_draw_propagate (input, (size_t)draws, (size_t)rows, (size_t)cols, (size_t)output_size,
                                          python_transform, &context, &result);
  free (input);
  if (PyErr_Occurred ()) { ita_matrix_free (result); return NULL; }
  return itapy_matrix_result (module, status, result);
}

/* Propagate observed-row selection through caller-supplied matrix draws. */
static PyObject *
py_extract_ensemble (PyObject *module, PyObject *args, PyObject *kwargs)
{
  static char *keys[] = {"values", "draws", "observations", "variables", "components", "method", "options", NULL};
  static const char *const names[] = {"nfindr", "atgp", "ppi"};
  PyObject *values, *method = NULL, *options = Py_None, *out = NULL;
  Py_ssize_t draws, rows, cols, components;
  int selection = ITA_NFINDR;
  double *input = NULL;
  size_t count = 0;
  ita_extract_options config;
  ita_selection_ensemble *result = NULL;
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "Onnnn|OO:extract_ensemble", keys, &values, &draws, &rows, &cols,
                                    &components, &method, &options) ||
      !itapy_flat_get (values, &input, &count, "values") || !draw_dimensions (draws, rows, cols, count) ||
      !extract_options (options, &config) || (method && !method_index (method, names, 3, &selection)))
    goto done;
  if (components <= 0) { PyErr_SetString (PyExc_ValueError, "components must be positive"); goto done; }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_extract_ensemble (input, (size_t)draws, (size_t)rows, (size_t)cols, (size_t)components,
                            (ita_extract_method)selection, &config, &result);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL)) goto done;
  out = PyDict_New ();
  if (!out) goto done;
  size_t signal_shape[] = {(size_t)draws, (size_t)components, (size_t)cols};
  if (!itapy_dict_set (out, "signals", itapy_tensor (module, result->signals->data, 3, signal_shape)) ||
      !itapy_dict_set (out, "indices", indices_list (result->indices, (size_t)draws * (size_t)components)) ||
      !itapy_dict_set (out, "selection_frequency",
                       itapy_array (module, result->selection_frequency, 1, (size_t)rows)) ||
      !itapy_dict_set (out, "reports", itapy_reports (result->reports, (size_t)draws)))
    Py_CLEAR (out);
done:
  ita_selection_ensemble_free (result);
  free (input);
  return out;
}

/* Project the compiled C catalogue into an immutable sequence for Python discovery. */
static PyObject *
py_model_methods (PyObject *module, PyObject *unused)
{
  (void)module;
  (void)unused;
  PyObject *names = PyList_New (0);
  if (!names) return NULL;
  for (size_t i = 0; i < ita_model_count (); ++i) {
    const ita_model_info *info = ita_model_get (i);
    if (!info->available) continue;
    PyObject *name = PyUnicode_FromString (info->name);
    int appended = name ? PyList_Append (names, name) : -1;
    Py_XDECREF (name);
    if (appended < 0) { Py_DECREF (names); return NULL; }
  }
  PyObject *out = PyList_AsTuple (names);
  Py_DECREF (names);
  return out;
}

/* Public docstrings describe shapes, options and interpretation. The C guides give the mathematical contracts. */
#define METHOD(name, function, documentation)                                                                          \
  {name, (PyCFunction)(void (*) (void))function, METH_VARARGS | METH_KEYWORDS, documentation}
PyMethodDef itapy_analysis_methods[] = {
    {"model_methods", py_model_methods, METH_NOARGS,
     "model_methods()\n--\n\nReturn the selector names available in this build for run_model."},
    METHOD ("pca", py_pca,
            "pca(x, components, control=None)\n--\n\nFit centred PCA to observation-by-variable x. "
            "Return mean, singular_values, scores (n,k), loadings (k,p), variance_ratio and SVD "
            "report. control: max_iter, abs_tol, rel_tol; SVD tolerances concern dimensionless "
            "column correlations. Discarded components are not automatically background."),
    METHOD ("pca_transform", py_pca_transform,
            "pca_transform(fit, x)\n--\n\nProject new observation rows with the mean and loadings "
            "in a pca result dictionary. Return owned (n,k) scores; x must have the training "
            "variable count."),
    METHOD ("pca_reconstruct", py_pca_reconstruct,
            "pca_reconstruct(fit, scores=None)\n--\n\nReconstruct (n,p) observations from (n,k) "
            "scores and the training mean. Omitted scores reconstruct training data. Array shapes "
            "are validated before calling C."),
    METHOD ("extract", py_extract,
            "extract(x, components, method='nfindr', options=None)\n--\n\nSelect observed rows of "
            "general (n,p) x with nfindr, atgp or ppi. Return signals, exact indices, optional "
            "counts and report. options: starts, projections, seed, control, svd_control. N-FINDR "
            "is a local search, not proof of physical purity. A retained iteration-limit result is "
            "attached to the exception.result."),
    METHOD ("vca", py_vca,
            "vca(x, components, options=None)\n--\n\nSelect VCA observed vertices from (n,p) x. "
            "options: seed, branch ('auto', 'low', 'high'), svd_control. Return signals, indices, "
            "report and diagnostics with SNR/branch/SVD report. Rank and projective-pole failures "
            "raise exceptions."),
    METHOD ("fippi", py_fippi,
            "fippi(x, initial_components, control=None)\n--\n\nGrow deterministic ATGP-seeded "
            "iterative-skewer candidates from (n,p) x. The final candidate count may exceed "
            "initial_components. control bounds whole sweeps; abs_tol is added count and rel_tol "
            "added/previous count. Limits retain exception.result."),
    METHOD ("band_integral", py_band_integral,
            "band_integral(axis, x, lower, upper, subtract_line=False)\n--\n\nIntegrate each row "
            "of (n,p) x by piecewise-linear interpolation over increasing physical axis[p]. Bounds "
            "must lie inside the measured domain. Return (n,1) amplitude*axis integrals; "
            "subtract_line removes the endpoint chord."),
    METHOD ("distance", py_distance,
            "distance(first, second, method='euclidean')\n--\n\nCompare equal-length finite "
            "vectors. Methods: euclidean, sam (radians), cosine, correlation, sid. Undefined "
            "norms/correlations fail; disjoint nonnegative SID supports can give infinity."),
    METHOD ("entropy", py_entropy,
            "entropy(x)\n--\n\nReturn (n,1) Shannon entropy in nats for nonnegative composition "
            "rows x[n,k]. Zero-total rows give NaN. This is composition entropy, not posterior "
            "uncertainty."),
    METHOD ("block_average", py_block_average,
            "block_average(x, block_size, drop=False)\n--\n\nAverage consecutive ordered rows of "
            "x[n,p]. An incomplete block raises unless drop=True. For one-dimensional time series "
            "supply [[x0], [x1], ...], because a plain vector denotes one observation."),
    METHOD ("autocorrelation", py_autocorrelation,
            "autocorrelation(x, max_lag)\n--\n\nReturn biased ACF at lags 0..max_lag for columns "
            "of ordered x[n,p]. Require max_lag<n; constant variables give NaN. Supply column "
            "matrices for scalar time series."),
    METHOD ("lag_distances", py_lag_distances,
            "lag_distances(x, max_lag, method='euclidean')\n--\n\nReturn (max_lag,1) mean row "
            "distances at lags 1..max_lag of x[n,p]. Supported here: euclidean, cosine, "
            "correlation. Undefined pairs fail instead of being omitted."),
    METHOD ("fit", py_fit,
            "fit(x, references, method='nnls', control=None)\n--\n\nFit x[n,p] against "
            "full-row-rank references[k,p] with ucls, nnls or fcls. Return a[n,k], s[k,p], signed "
            "residual[n,p], report and inner_report. FCLS imposes nonnegativity and sum-to-one "
            "during fitting. control: max_iter, abs_tol (RSS), rel_tol (relative RSS improvement). "
            "Limits attach the feasible result to exception.result."),
    METHOD ("mcr", py_mcr,
            "mcr(x, components, options=None)\n--\n\nFit MCR-ALS x[n,p]=a[n,k]@s[k,p]+residual. "
            "options: nonnegative, closure, fixed[prefix,p], initial_s[k,p], seed, control, inner. "
            "Return factors, signed residual, RSS history, outer/inner reports. Signed fitting is "
            "explicit; closure requires nonnegative fitting. Local optima and factor ambiguities "
            "remain. Limit/increase exceptions retain result."),
    METHOD ("ridge_mcr", py_ridge_mcr,
            "ridge_mcr(x, components, options=None)\n--\n\nFit MCR-ALS with squared-norm "
            "penalties on contributions and free signals. Options take the MCR keys and nonnegative "
            "lambda_a and lambda_s. Report and history use the penalised objective. The residual "
            "retains the signed data error. Zero penalties recover the unpenalised fit."),
    METHOD ("huber_mcr", py_huber_mcr,
            "huber_mcr(x, components, options=None)\n--\n\nFit factors with weighted Huber loss. "
            "Options take the MCR keys, positive delta, nonnegative channel weights and a same-shape "
            "0/1 observed mask. Excluded residuals are NaN. Returns the standard unmixing dictionary."),
    METHOD ("smooth_mcr", py_smooth_mcr,
            "smooth_mcr(x, components, options=None)\n--\n\nFit MCR with an index second-difference "
            "penalty on free spectra. Options take the MCR keys, smoothness, lambda_a and lambda_s. "
            "Report and history include the penalties. Residuals are signed data errors."),
    METHOD ("poisson_nmf", py_poisson_nmf,
            "poisson_nmf(x, components, options=None)\n--\n\nFit nonnegative factors to count data. "
            "Options: background (one channel row or the shape of x), fixed (leading known spectra), "
            "initial_s, seed and control. Report and history use half the Poisson deviance. "
            "Residuals are x minus the fitted mean including background."),
    METHOD ("pls1", py_pls1,
            "pls1(x, y, components)\n--\n\nFit a mean-centred single-response PLS calibration. "
            "x has shape (n,p) and y has one labelled response per row. Returns a reusable model, "
            "coefficients, intercept, training means, component count and residual-sum-of-squares report."),
    METHOD ("pls1_predict", py_pls1_predict,
            "pls1_predict(fit, x)\n--\n\nPredict one response per row of x from a retained pls1 "
            "calibration. x must have the training variable count. Returns an owned (n,1) Array."),
    METHOD ("draw_summarise", py_draw_summarise,
            "draw_summarise(values, lower_probability=0.025, upper_probability=0.975, "
            "thresholds=None)\n--\n\nSummarise finite draws-by-variables values, requiring at "
            "least two draws. Return means, sample SDs, interpolated lower/median/upper quantiles "
            "and optional strict exceedance fractions P(value>threshold). No inference, factor "
            "alignment or mixing assessment is performed."),
    METHOD ("draw_propagate", py_draw_propagate,
            "draw_propagate(values, draws, rows, cols, output_size, transform)\n--\n\nCall "
            "transform(owned_matrix) serially for every complete draw. values contains "
            "draws*rows*cols finite numbers, nested or flat. The callable returns output_size "
            "values. Return (draws,output_size). Callback exceptions abort without dropping draws "
            "and propagate unchanged; Python callbacks run with the GIL."),
    METHOD ("extract_ensemble", py_extract_ensemble,
            "extract_ensemble(values, draws, observations, variables, components, method='nfindr', "
            "options=None)\n--\n\nPropagate complete same-row-identity matrix draws through "
            "extraction. Return signals[draws,k,p], flat exact indices[draws*k], per-row "
            "selection_frequency and per-draw reports. Frequencies describe selection under the "
            "supplied draw law, not physical purity. Any failed or limited draw aborts."),
    {NULL, NULL, 0, NULL}};
