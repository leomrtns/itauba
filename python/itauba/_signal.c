/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file _signal.c
    \brief CPython wrappers for core storage, smoothing and signal correction.

    The wrapper owns copied inputs and destroys every C result on failure.
    Rows are independent signals; a vector becomes a one-row matrix. Physical
    axes must match the number of columns. Numerical work never calls Python
    while the GIL is released. Defaults and stopping rules come from the C API. */
#include "native.h"

/* Optional coordinates must have exactly one element per signal variable. */
static int
signal_axis (PyObject *object, size_t count, itapy_input *axis)
{
  if (!itapy_optional_input (object, axis, "axis"))
    return 0;
  if (axis->data && axis->count != count) {
    itapy_input_clear (axis);
    PyErr_SetString (PyExc_ValueError, "axis length must equal the number of columns");
    return 0;
  }
  return 1;
}

/* Resolve a named enumerated method while accepting its documented integer code. */
static int
signal_method (PyObject *object, const char *const *names, size_t count, int *method)
{
  if (!object || object == Py_None)
    return 1;
  if (PyUnicode_Check (object)) {
    const char *name = PyUnicode_AsUTF8 (object);
    if (!name)
      return 0;
    for (size_t i = 0; i < count; ++i)
      if (!strcmp (name, names[i])) {
        *method = (int)i;
        return 1;
      }
    PyErr_Format (PyExc_ValueError, "unknown method: %s", name);
    return 0;
  }
  long value = PyLong_AsLong (object);
  if (PyErr_Occurred ())
    return 0;
  if (value < 0 || (size_t)value >= count) {
    PyErr_SetString (PyExc_ValueError, "method code out of range");
    return 0;
  }
  *method = (int)value;
  return 1;
}

/* Select only control keys from a larger signal-options dictionary. A retained
   snapshot avoids borrowing mutable dictionary items across Python conversions. */
static int
signal_control (PyObject *options, ita_control *control)
{
  if (!options || options == Py_None)
    return 1;
  PyObject *nested = PyDict_GetItemString (options, "control");
  if (nested) {
    Py_INCREF (nested);
    int valid = itapy_control (nested, control);
    Py_DECREF (nested);
    return valid;
  }
  PyObject *selected = PyDict_New ();
  if (!selected)
    return 0;
  const char *keys[] = {"max_iter", "abs_tol", "rel_tol"};
  for (size_t i = 0; i < 3; ++i) {
    PyObject *value = PyDict_GetItemString (options, keys[i]);
    if (value && PyDict_SetItemString (selected, keys[i], value) < 0) {
      Py_DECREF (selected);
      return 0;
    }
  }
  int valid = itapy_control (selected, control);
  Py_DECREF (selected);
  return valid;
}

/* Transfer an allocated matrix only after checking the numerical return status. */
static PyObject *
signal_result (PyObject *module, ita_status status, ita_matrix *matrix)
{
  if (!itapy_status (module, status, NULL, NULL)) {
    ita_matrix_free (matrix);
    return NULL;
  }
  return itapy_matrix (module, matrix);
}

/* Per-row iterative calls retain arrays and stopping reports in limit exceptions. */
static PyObject *
signal_reported_result (PyObject *module, ita_status status, ita_matrix *matrix,
                        const ita_report *reports, size_t rows)
{
  if (!matrix) {
    itapy_status (module, status, NULL, NULL);
    return NULL;
  }
  PyObject *result = PyDict_New (), *report = itapy_reports (reports, rows);
  if (!result || !report || !itapy_dict_set (result, "values", itapy_matrix (module, matrix))) {
    if (!result || !report)
      ita_matrix_free (matrix);
    Py_XDECREF (report);
    Py_XDECREF (result);
    return NULL;
  }
  if (PyDict_SetItemString (result, "reports", report) < 0 ||
      !itapy_status (module, status, result, report)) {
    Py_DECREF (report);
    Py_DECREF (result);
    return NULL;
  }
  Py_DECREF (report);
  return result;
}

/* Normalisation is applied per row and never modifies the Python input. */
static PyObject *
py_normalise (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object = Py_None, *method_object = Py_None;
  static char *keywords[] = {"x", "method", "axis", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|OO:normalise", keywords, &object,
                                    &method_object, &axis_object))
    return NULL;
  const char *names[] = {"area", "sum", "mean", "vector", "range", "zero", "zscore"};
  int method = ITA_NORM_VECTOR;
  itapy_input x = {0}, axis = {0};
  if (!signal_method (method_object, names, 7, &method) || !itapy_input_get (object, &x, "x") ||
      !signal_axis (axis_object, x.cols, &axis))
    goto fail;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_normalise (x.data, x.rows, x.cols, (ita_normalisation)method, axis.data, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return signal_result (module, status, out);
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return NULL;
}

/* Adjacent differences preserve signal units rather than dividing by spacing. */
static PyObject *
py_difference (PyObject *module, PyObject *object)
{
  itapy_input x = {0};
  if (!itapy_input_get (object, &x, "x"))
    return NULL;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_difference (x.data, x.rows, x.cols, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  return signal_result (module, status, out);
}

/* Linear interpolation takes explicit source and destination coordinates. */
static PyObject *
py_resample (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object, *new_object;
  static char *keywords[] = {"x", "axis", "new_axis", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OOO:resample", keywords, &object, &axis_object,
                                    &new_object))
    return NULL;
  itapy_input x = {0}, axis = {0}, new_axis = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis) ||
      !itapy_input_get (new_object, &new_axis, "new_axis"))
    goto fail;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_resample (x.data, x.rows, x.cols, axis.data, new_axis.data, new_axis.count, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&new_axis);
  return signal_result (module, status, out);
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&new_axis);
  return NULL;
}

/* Savitzky--Golay fits use the supplied axis, including derivative units. */
static PyObject *
py_savgol (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object;
  Py_ssize_t window = 5, order = 2, derivative = 0;
  static char *keywords[] = {"x", "axis", "window", "order", "derivative", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|nnn:savgol", keywords, &object, &axis_object,
                                    &window, &order, &derivative))
    return NULL;
  if (window < 0 || order < 0 || derivative < 0) {
    PyErr_SetString (PyExc_ValueError, "window, order and derivative must be nonnegative");
    return NULL;
  }
  itapy_input x = {0}, axis = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis))
    goto fail;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_savgol (x.data, x.rows, x.cols, axis.data, (size_t)window,
                                              (size_t)order, (size_t)derivative, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return signal_result (module, status, out);
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return NULL;
}

/* Both baseline interfaces share parsing, allocation and retained-iterate handling. */
static PyObject *
baseline_call (PyObject *module, PyObject *args, PyObject *kwargs, int correct)
{
  PyObject *object, *axis_object = Py_None, *options = Py_None;
  static char *keywords[] = {"x", "axis", "options", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|OO:baseline", keywords, &object, &axis_object,
                                    &options))
    return NULL;
  ita_baseline_options opts = ita_baseline_default ();
  if (!itapy_check_keys (options,
                         "method lambda asymmetry order window control max_iter abs_tol rel_tol"))
    return NULL;
  PyObject *method_object = options != Py_None ? PyDict_GetItemString (options, "method") : NULL;
  const char *names[] = {"asls", "polynomial", "rubberband", "opening"};
  int method = opts.method;
  if (!signal_method (method_object, names, 4, &method) ||
      !itapy_double (options, "lambda", &opts.lambda) ||
      !itapy_double (options, "asymmetry", &opts.asymmetry) ||
      !itapy_size (options, "order", &opts.order) ||
      !itapy_size (options, "window", &opts.window) || !signal_control (options, &opts.control))
    return NULL;
  opts.method = (ita_baseline_method)method;
  itapy_input x = {0}, axis = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis))
    goto fail;
  ita_report *reports = calloc (x.rows, sizeof *reports);
  if (!reports) {
    PyErr_NoMemory ();
    goto fail;
  }
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      correct ? ita_baseline_correct (x.data, x.rows, x.cols, axis.data, &opts, &out, reports)
              : ita_baseline (x.data, x.rows, x.cols, axis.data, &opts, &out, reports);
  Py_END_ALLOW_THREADS PyObject *result =
      signal_reported_result (module, status, out, reports, x.rows);
  free (reports);
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return result;
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return NULL;
}

/* Return estimated baselines rather than corrected signals. */
static PyObject *
py_baseline (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return baseline_call (module, args, kwargs, 0);
}

/* Subtract without clipping or shifting signed residuals. */
static PyObject *
py_baseline_correct (PyObject *module, PyObject *args, PyObject *kwargs)
{
  return baseline_call (module, args, kwargs, 1);
}

/* Despiking returns both a repaired matrix and an independently owned 0/1 mask. */
static PyObject *
py_despike (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object = Py_None;
  Py_ssize_t window = 5, max_width = 1;
  double threshold = 6;
  static char *keywords[] = {"x", "axis", "window", "max_width", "threshold", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|Onnd:despike", keywords, &object, &axis_object,
                                    &window, &max_width, &threshold))
    return NULL;
  if (window < 0 || max_width < 0) {
    PyErr_SetString (PyExc_ValueError, "window and max_width must be nonnegative");
    return NULL;
  }
  itapy_input x = {0}, axis = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis))
    goto fail;
  ita_matrix *out = NULL;
  unsigned char *mask = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_despike (x.data, x.rows, x.cols, axis.data, (size_t)window,
                                               (size_t)max_width, threshold, &out, &mask);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL))
  {
    ita_matrix_free (out);
    ita_free (mask);
    goto fail;
  }
  double *values = malloc (x.count * sizeof *values);
  if (!values) {
    ita_matrix_free (out);
    ita_free (mask);
    PyErr_NoMemory ();
    goto fail;
  }
  for (size_t i = 0; i < x.count; ++i)
    values[i] = mask[i];
  PyObject *result = PyDict_New ();
  if (!result) {
    ita_matrix_free (out);
  } else if (!itapy_dict_set (result, "values", itapy_matrix (module, out)) ||
             !itapy_dict_set (result, "mask", itapy_array (module, values, x.rows, x.cols))) {
    Py_CLEAR (result);
  }
  free (values);
  ita_free (mask);
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return result;
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return NULL;
}

/* Across-observation percentile subtraction preserves signed residuals. */
static PyObject *
py_subtract_percentile (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object;
  double q = 0;
  static char *keywords[] = {"x", "q", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|d:subtract_percentile", keywords, &object, &q))
    return NULL;
  itapy_input x = {0};
  if (!itapy_input_get (object, &x, "x"))
    return NULL;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_subtract_percentile (x.data, x.rows, x.cols, q, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  return signal_result (module, status, out);
}

/* EMSC validates both optional vectors before the C API can read their storage. */
static PyObject *
py_emsc (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object = Py_None, *reference_object = Py_None;
  Py_ssize_t order = 2;
  static char *keywords[] = {"x", "axis", "reference", "order", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|OOn:emsc", keywords, &object, &axis_object,
                                    &reference_object, &order))
    return NULL;
  if (order < 0) {
    PyErr_SetString (PyExc_ValueError, "order must be nonnegative");
    return NULL;
  }
  itapy_input x = {0}, axis = {0}, reference = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis) ||
      !signal_axis (reference_object, x.cols, &reference))
    goto fail;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_emsc (x.data, x.rows, x.cols, axis.data, reference.data, (size_t)order, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&reference);
  return signal_result (module, status, out);
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&reference);
  return NULL;
}

/* Median polish exposes both effects and the residual, ensuring reconstruction. */
static PyObject *
py_median_polish (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *options = Py_None;
  static char *keywords[] = {"x", "options", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O|O:median_polish", keywords, &object, &options))
    return NULL;
  ita_control control = ita_control_default ();
  if (!itapy_check_keys (options, "control max_iter abs_tol rel_tol") ||
      !signal_control (options, &control))
    return NULL;
  itapy_input x = {0};
  if (!itapy_input_get (object, &x, "x"))
    return NULL;
  ita_polish *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_median_polish (x.data, x.rows, x.cols, &control, &out);
  Py_END_ALLOW_THREADS PyObject *result = NULL, *report = NULL;
  if (!out) {
    itapy_status (module, status, NULL, NULL);
    goto done;
  }
  result = PyDict_New ();
  report = itapy_report (&out->report);
  if (!result || !report ||
      !itapy_dict_set (result, "residual",
                       itapy_array (module, out->residual->data, x.rows, x.cols)) ||
      !itapy_dict_set (result, "row_effects", itapy_array (module, out->row_effects, x.rows, 1)) ||
      !itapy_dict_set (result, "column_effects",
                       itapy_array (module, out->column_effects, 1, x.cols)) ||
      PyDict_SetItemString (result, "report", report) < 0 ||
      !itapy_status (module, status, result, report))
    Py_CLEAR (result);
done:
  Py_XDECREF (report);
  ita_polish_free (out);
  itapy_input_clear (&x);
  return result;
}

/* Neighbour indices must be exactly represented integers before conversion. */
static int
signal_indices (const itapy_input *input, size_t rows, size_t bound, size_t **indices)
{
  if (input->rows != rows) {
    PyErr_SetString (PyExc_ValueError, "neighbours must have one row per observation");
    return 0;
  }
  *indices = malloc (input->count * sizeof **indices);
  if (!*indices) {
    PyErr_NoMemory ();
    return 0;
  }
  for (size_t i = 0; i < input->count; ++i) {
    double value = input->data[i];
    if (!isfinite (value) || value < 0 || value >= (double)bound || floor (value) != value) {
      free (*indices);
      *indices = NULL;
      PyErr_SetString (PyExc_ValueError, "neighbour indices must be in-range integers");
      return 0;
    }
    (*indices)[i] = (size_t)value;
  }
  return 1;
}

/* General neighbour-based subtraction has no image or coordinate assumptions. */
static PyObject *
py_local_background (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *neighbour_object, *weight_object = Py_None;
  double strength = 1;
  static char *keywords[] = {"x", "neighbours", "weights", "strength", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|Od:local_background", keywords, &object,
                                    &neighbour_object, &weight_object, &strength))
    return NULL;
  itapy_input x = {0}, neighbours = {0}, weights = {0};
  size_t *indices = NULL;
  if (!itapy_input_get (object, &x, "x") ||
      !itapy_input_get (neighbour_object, &neighbours, "neighbours") ||
      !itapy_optional_input (weight_object, &weights, "weights") ||
      !signal_indices (&neighbours, x.rows, x.rows, &indices))
    goto fail;
  if (weights.data && (weights.rows != neighbours.rows || weights.cols != neighbours.cols)) {
    PyErr_SetString (PyExc_ValueError, "weights must have the same shape as neighbours");
    goto fail;
  }
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_local_background (
      x.data, x.rows, x.cols, indices, weights.data, neighbours.cols, strength, &out);
  Py_END_ALLOW_THREADS free (indices);
  itapy_input_clear (&x);
  itapy_input_clear (&neighbours);
  itapy_input_clear (&weights);
  return signal_result (module, status, out);
fail:
  free (indices);
  itapy_input_clear (&x);
  itapy_input_clear (&neighbours);
  itapy_input_clear (&weights);
  return NULL;
}

/* Coordinate search permits arbitrary dimension, including a single time axis. */
static PyObject *
py_local_background_coords (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *coordinate_object, *background_object;
  Py_ssize_t k = 1;
  int weighted = 1;
  double strength = 1;
  static char *keywords[] = {"x", "coordinates", "background", "k", "weighted", "strength", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OOO|npd:local_background_coords", keywords,
                                    &object, &coordinate_object, &background_object, &k, &weighted,
                                    &strength))
    return NULL;
  if (k < 1) {
    PyErr_SetString (PyExc_ValueError, "k must be positive");
    return NULL;
  }
  itapy_input x = {0}, coordinates = {0}, background = {0};
  unsigned char *mask = NULL;
  if (!itapy_input_get (object, &x, "x") ||
      !itapy_input_get (coordinate_object, &coordinates, "coordinates") ||
      !itapy_input_get (background_object, &background, "background"))
    goto fail;
  if (coordinates.rows == 1 && coordinates.count == x.rows) {
    coordinates.rows = x.rows;
    coordinates.cols = 1;
  }
  if (coordinates.rows != x.rows || background.count != x.rows) {
    PyErr_SetString (PyExc_ValueError, "coordinates and background must match observation rows");
    goto fail;
  }
  mask = malloc (x.rows);
  if (!mask) {
    PyErr_NoMemory ();
    goto fail;
  }
  for (size_t i = 0; i < x.rows; ++i) {
    if (!isfinite (background.data[i])) {
      PyErr_SetString (PyExc_ValueError, "background mask must be finite");
      goto fail;
    }
    mask[i] = background.data[i] != 0;
  }
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_local_background_coords (x.data, x.rows, x.cols, coordinates.data, coordinates.cols, mask,
                                   (size_t)k, weighted, strength, &out);
  Py_END_ALLOW_THREADS free (mask);
  itapy_input_clear (&x);
  itapy_input_clear (&coordinates);
  itapy_input_clear (&background);
  return signal_result (module, status, out);
fail:
  free (mask);
  itapy_input_clear (&x);
  itapy_input_clear (&coordinates);
  itapy_input_clear (&background);
  return NULL;
}

/* LOWESS returns one stopping report for every independently smoothed row. */
static PyObject *
py_lowess (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object, *options = Py_None;
  static char *keywords[] = {"x", "axis", "options", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|O:lowess", keywords, &object, &axis_object,
                                    &options))
    return NULL;
  ita_lowess_options opts = ita_lowess_default ();
  if (!itapy_check_keys (options, "neighbours robust control max_iter abs_tol rel_tol") ||
      !itapy_size (options, "neighbours", &opts.neighbours) ||
      !itapy_bool (options, "robust", &opts.robust) || !signal_control (options, &opts.control))
    return NULL;
  itapy_input x = {0}, axis = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis))
    goto fail;
  ita_report *reports = calloc (x.rows, sizeof *reports);
  if (!reports) {
    PyErr_NoMemory ();
    goto fail;
  }
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_lowess (x.data, x.rows, x.cols, axis.data, &opts, &out, reports);
  Py_END_ALLOW_THREADS PyObject *result =
      signal_reported_result (module, status, out, reports, x.rows);
  free (reports);
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return result;
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  return NULL;
}

/* A private capsule owns each reusable spline; destruction needs no Python state. */
static void
spline_destroy (PyObject *capsule)
{
  ita_spline *spline = PyCapsule_GetPointer (capsule, "itauba.spline");
  if (spline)
    ita_spline_free (spline);
  else
    PyErr_Clear ();
}

/* Fit a reusable model and return its owned capsule plus inspectable copied arrays. */
static PyObject *
py_spline_fit (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *object, *axis_object, *weight_object = Py_None;
  double lambda = 1;
  static char *keywords[] = {"x", "axis", "weights", "lambda_", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|Od:spline_fit", keywords, &object,
                                    &axis_object, &weight_object, &lambda))
    return NULL;
  itapy_input x = {0}, axis = {0}, weights = {0};
  if (!itapy_input_get (object, &x, "x") || !signal_axis (axis_object, x.cols, &axis) ||
      !signal_axis (weight_object, x.cols, &weights))
    goto fail;
  ita_spline *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_spline_fit (x.data, x.rows, x.cols, axis.data, weights.data, lambda, &out);
  Py_END_ALLOW_THREADS if (!itapy_status (module, status, NULL, NULL))
  {
    ita_spline_free (out);
    goto fail;
  }
  PyObject *result = PyDict_New ();
  PyObject *capsule = PyCapsule_New (out, "itauba.spline", spline_destroy);
  if (!capsule)
    ita_spline_free (out);
  if (!result || !capsule) {
    Py_XDECREF (result);
    Py_XDECREF (capsule);
    goto fail;
  }
  if (!itapy_dict_set (result, "fitted", itapy_array (module, out->fitted, x.rows, x.cols)) ||
      !itapy_dict_set (result, "axis", itapy_array (module, out->axis, 1, x.cols)) ||
      !itapy_dict_set (result, "second_derivatives",
                       itapy_array (module, out->second_derivatives, x.rows, x.cols)) ||
      !itapy_dict_set (result, "objective", itapy_array (module, out->objective, x.rows, 1)) ||
      PyDict_SetItemString (result, "model", capsule) < 0)
    Py_CLEAR (result);
  Py_DECREF (capsule);
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&weights);
  return result;
fail:
  itapy_input_clear (&x);
  itapy_input_clear (&axis);
  itapy_input_clear (&weights);
  return NULL;
}

/* Evaluation borrows the capsule through the argument reference across GIL release. */
static PyObject *
py_spline_evaluate (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *model, *new_object;
  Py_ssize_t derivative = 0;
  static char *keywords[] = {"spline", "new_axis", "derivative", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO|n:spline_evaluate", keywords, &model,
                                    &new_object, &derivative))
    return NULL;
  if (derivative < 0) {
    PyErr_SetString (PyExc_ValueError, "derivative must be nonnegative");
    return NULL;
  }
  PyObject *capsule = PyDict_Check (model) ? PyDict_GetItemString (model, "model") : model;
  if (!capsule) {
    PyErr_SetString (PyExc_ValueError, "spline dictionary has no model");
    return NULL;
  }
  ita_spline *spline = PyCapsule_GetPointer (capsule, "itauba.spline");
  if (!spline)
    return NULL;
  Py_INCREF (capsule); /* A concurrently edited dict must not destroy the model. */
  itapy_input axis = {0};
  if (!itapy_input_get (new_object, &axis, "new_axis")) {
    Py_DECREF (capsule);
    return NULL;
  }
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status =
      ita_spline_evaluate (spline, axis.data, axis.count, (size_t)derivative, &out);
  Py_END_ALLOW_THREADS Py_DECREF (capsule);
  itapy_input_clear (&axis);
  return signal_result (module, status, out);
}

/* Convenience smoothing discards the reusable model after copying fitted values. */
static PyObject *
py_spline_smooth (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *result = py_spline_fit (module, args, kwargs);
  if (!result)
    return NULL;
  PyObject *fitted = PyDict_GetItemString (result, "fitted");
  Py_XINCREF (fitted);
  Py_DECREF (result);
  return fitted;
}

/* Dense roughness is useful to applications constructing explicit smooth priors. */
static PyObject *
py_spline_penalty (PyObject *module, PyObject *object)
{
  itapy_input axis = {0};
  if (!itapy_input_get (object, &axis, "axis"))
    return NULL;
  ita_matrix *out = NULL;
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_spline_penalty (axis.data, axis.count, &out);
  Py_END_ALLOW_THREADS itapy_input_clear (&axis);
  return signal_result (module, status, out);
}

/* General pivoted QR exposes the same full-column-rank solve as the C interface. */
static PyObject *
py_lstsq (PyObject *module, PyObject *args, PyObject *kwargs)
{
  PyObject *design_object, *response_object;
  static char *keywords[] = {"a", "y", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "OO:lstsq", keywords, &design_object,
                                    &response_object))
    return NULL;
  itapy_input a = {0}, y = {0};
  if (!itapy_input_get (design_object, &a, "a") || !itapy_input_get (response_object, &y, "y"))
    goto fail;
  if (y.count != a.rows) {
    PyErr_SetString (PyExc_ValueError, "response length must equal design rows");
    goto fail;
  }
  double *coefficients = calloc (a.cols, sizeof *coefficients);
  if (!coefficients) {
    PyErr_NoMemory ();
    goto fail;
  }
  ita_status status;
  Py_BEGIN_ALLOW_THREADS status = ita_lstsq (a.data, a.rows, a.cols, y.data, coefficients);
  Py_END_ALLOW_THREADS PyObject *result = itapy_status (module, status, NULL, NULL)
                                              ? itapy_array (module, coefficients, 1, a.cols)
                                              : NULL;
  free (coefficients);
  itapy_input_clear (&a);
  itapy_input_clear (&y);
  return result;
fail:
  itapy_input_clear (&a);
  itapy_input_clear (&y);
  return NULL;
}

/* Reproducible local draws do not alter Python's or NumPy's random state. */
static PyObject *
py_random (PyObject *module, PyObject *args, PyObject *kwargs)
{
  unsigned long long seed = 0;
  PyObject *seed_object = NULL;
  Py_ssize_t count = 1;
  const char *distribution = "uniform";
  static char *keywords[] = {"seed", "count", "distribution", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "|Ons:random", keywords, &seed_object, &count,
                                    &distribution))
    return NULL;
  if (seed_object) {
    seed = PyLong_AsUnsignedLongLong (seed_object);
    if (PyErr_Occurred ())
      return NULL;
  }
  if (count <= 0 || count > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof (double)) {
    PyErr_SetString (PyExc_ValueError, "count must be positive and fit memory");
    return NULL;
  }
  int normal = !strcmp (distribution, "normal");
  if (!normal && strcmp (distribution, "uniform")) {
    PyErr_SetString (PyExc_ValueError, "distribution must be uniform or normal");
    return NULL;
  }
  double *data = malloc ((size_t)count * sizeof *data);
  if (!data)
    return PyErr_NoMemory ();
  ita_rng state;
  Py_BEGIN_ALLOW_THREADS ita_rng_seed (&state, (uint64_t)seed);
  for (Py_ssize_t i = 0; i < count; ++i)
    data[i] = normal ? ita_rng_normal (&state) : ita_rng_uniform (&state);
  Py_END_ALLOW_THREADS size_t shape[] = {(size_t)count};
  PyObject *result = itapy_tensor (module, data, 1, shape);
  free (data);
  return result;
}

/* Method documentation identifies signatures, result ownership and coordinate rules. */
PyMethodDef itapy_signal_methods[] = {
    {"normalise", (PyCFunction)(void (*) (void))py_normalise, METH_VARARGS | METH_KEYWORDS,
     "normalise(x, method='vector', axis=None) -> Array\n\nPer-row "
     "area/sum/mean/vector/range/zero/zscore transformation. Area requires physical axis; "
     "constant/divisor handling follows C. Inputs are copied; result owns read-only storage."},
    {"difference", py_difference, METH_O,
     "difference(x) -> Array\n\nAdjacent unscaled differences, rows by cols-1. These preserve "
     "amplitude units and are not derivatives."},
    {"resample", (PyCFunction)(void (*) (void))py_resample, METH_VARARGS | METH_KEYWORDS,
     "resample(x, axis, new_axis) -> Array\n\nLinear interpolation on increasing physical "
     "coordinates, without extrapolation."},
    {"savgol", (PyCFunction)(void (*) (void))py_savgol, METH_VARARGS | METH_KEYWORDS,
     "savgol(x, axis, window=5, order=2, derivative=0) -> Array\n\nLocal polynomial "
     "smoothing/derivatives on a uniform physical axis. Output units are "
     "amplitude/axis**derivative; boundary windows interpolate."},
    {"baseline", (PyCFunction)(void (*) (void))py_baseline, METH_VARARGS | METH_KEYWORDS,
     "baseline(x, axis=None, options=None) -> dict\n\nReturn values and per-row reports. Options: "
     "method (asls/polynomial/rubberband/opening), lambda, asymmetry, order, window, control. AsLS "
     "uses index curvature. Limits raise ConvergenceError retaining result."},
    {"baseline_correct", (PyCFunction)(void (*) (void))py_baseline_correct,
     METH_VARARGS | METH_KEYWORDS,
     "baseline_correct(x, axis=None, options=None) -> dict\n\nSubtract baseline, preserving signed "
     "residuals. See baseline for options, values and per-row stopping reports."},
    {"despike", (PyCFunction)(void (*) (void))py_despike, METH_VARARGS | METH_KEYWORDS,
     "despike(x, axis=None, window=5, max_width=1, threshold=6) -> dict\n\nReturn repaired values "
     "and a same-shape 0/1 mask. Detect narrow positive interior spikes; coordinates are indices "
     "when omitted."},
    {"subtract_percentile", (PyCFunction)(void (*) (void))py_subtract_percentile,
     METH_VARARGS | METH_KEYWORDS,
     "subtract_percentile(x, q=0) -> Array\n\nSubtract each column's across-observation quantile q "
     "in [0,1]. q=0 subtracts minima. Residuals remain signed."},
    {"emsc", (PyCFunction)(void (*) (void))py_emsc, METH_VARARGS | METH_KEYWORDS,
     "emsc(x, axis=None, reference=None, order=2) -> Array\n\nStable polynomial/reference "
     "correction. Default reference is the row mean; rank deficiency and zero reference amplitudes "
     "raise Error."},
    {"median_polish", (PyCFunction)(void (*) (void))py_median_polish, METH_VARARGS | METH_KEYWORDS,
     "median_polish(x, options=None) -> dict\n\nReturn residual, row_effects, column_effects and "
     "report. They reconstruct x by addition. Options: max_iter, abs_tol, rel_tol (or nested "
     "control)."},
    {"local_background", (PyCFunction)(void (*) (void))py_local_background,
     METH_VARARGS | METH_KEYWORDS,
     "local_background(x, neighbours, weights=None, strength=1) -> Array\n\nSubtract weighted "
     "neighbouring rows. neighbours is observations by k integer indices; weights has the same "
     "shape or defaults to equal."},
    {"local_background_coords", (PyCFunction)(void (*) (void))py_local_background_coords,
     METH_VARARGS | METH_KEYWORDS,
     "local_background_coords(x, coordinates, background, k=1, weighted=True, strength=1) -> "
     "Array\n\nFind neighbours among rows marked by background. Coordinates are observations by "
     "dimensions; a vector represents one coordinate. No image assumptions."},
    {"lowess", (PyCFunction)(void (*) (void))py_lowess, METH_VARARGS | METH_KEYWORDS,
     "lowess(x, axis, options=None) -> dict\n\nPhysical-axis local-linear smoothing. Return "
     "values/reports; options neighbours, robust, control. A reweighting limit retains result in "
     "ConvergenceError."},
    {"spline_fit", (PyCFunction)(void (*) (void))py_spline_fit, METH_VARARGS | METH_KEYWORDS,
     "spline_fit(x, axis, weights=None, lambda_=1) -> dict\n\nFit natural cubic smoothing splines. "
     "Return reusable model plus fitted, axis, second_derivatives, objective arrays. lambda_ "
     "multiplies integrated squared physical curvature; weights are per-column positive "
     "precisions."},
    {"spline_evaluate", (PyCFunction)(void (*) (void))py_spline_evaluate,
     METH_VARARGS | METH_KEYWORDS,
     "spline_evaluate(spline, new_axis, derivative=0) -> Array\n\nEvaluate spline_fit dictionary "
     "or its model capsule inside the fitted domain; derivative is 0..3 in physical coordinate "
     "units."},
    {"spline_smooth", (PyCFunction)(void (*) (void))py_spline_smooth, METH_VARARGS | METH_KEYWORDS,
     "spline_smooth(x, axis, weights=None, lambda_=1) -> Array\n\nConvenience spline_fit returning "
     "only fitted values. Keep spline_fit model for repeated evaluations."},
    {"spline_penalty", py_spline_penalty, METH_O,
     "spline_penalty(axis) -> Array\n\nDense exact natural-spline roughness matrix. Constant and "
     "linear functions form its null space; this matrix alone is not a proper prior."},
    {"lstsq", (PyCFunction)(void (*) (void))py_lstsq, METH_VARARGS | METH_KEYWORDS,
     "lstsq(a, y) -> Array\n\nSolve a full-column-rank least-squares design (observations by "
     "predictors) by pivoted QR; return one row of coefficients. Rank deficiency raises Error."},
    {"random", (PyCFunction)(void (*) (void))py_random, METH_VARARGS | METH_KEYWORDS,
     "random(seed=0, count=1, distribution='uniform') -> Array\n\nReturn a vector of reproducible "
     "local uniform (strictly 0..1) or standard normal draws. Every call starts from its explicit "
     "seed; no global state is changed."},
    {NULL, NULL, 0, NULL}};
