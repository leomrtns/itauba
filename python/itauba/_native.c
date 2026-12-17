/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file _native.c
   \brief Native CPython ownership, buffer conversion and exception machinery.

   Array owns a read-only buffer. The module keeps its types and exceptions per interpreter. */
#include "native.h"
#include <stdint.h>
#include <limits.h>

#define ITAPY_MAX_NDIM 8
typedef struct {
  PyObject_HEAD double *data;
  Py_ssize_t ndim, shape[ITAPY_MAX_NDIM], strides[ITAPY_MAX_NDIM], count;
} itapy_array_object;
typedef struct {
  PyObject *array_type, *error, *convergence;
} itapy_module_state;

/* Convert one copied buffer element to double without alignment assumptions. */
static int
buffer_number (const char *pointer, const char *format, Py_ssize_t bytes, double *out)
{
  if (!format) return 0;
  if (*format == '@' || *format == '=') ++format;
  if (format[0] == 0 || format[1] != 0) return 0;
#define ITAPY_NUMBER(code, type)                                                                                       \
  case code: {                                                                                                         \
    type value;                                                                                                        \
    if (bytes != sizeof value) return 0;                                                                               \
    memcpy (&value, pointer, sizeof value);                                                                            \
    *out = (double)value;                                                                                              \
    return 1;                                                                                                          \
  }
  switch (*format) {
    ITAPY_NUMBER ('d', double)
    ITAPY_NUMBER ('f', float)
    ITAPY_NUMBER ('b', signed char)
    ITAPY_NUMBER ('B', unsigned char)
    ITAPY_NUMBER ('h', short)
    ITAPY_NUMBER ('H', unsigned short)
    ITAPY_NUMBER ('i', int)
    ITAPY_NUMBER ('I', unsigned int)
    ITAPY_NUMBER ('l', long)
    ITAPY_NUMBER ('L', unsigned long)
    ITAPY_NUMBER ('q', long long)
    ITAPY_NUMBER ('Q', unsigned long long)
    ITAPY_NUMBER ('?', _Bool)
  default:
    return 0;
  }
#undef ITAPY_NUMBER
}

/* First try a strided native numerical buffer, always copying before release. */
static int
copy_buffer (PyObject *object, double **data, size_t *ndim, size_t *shape, size_t *count)
{
  if (!PyObject_CheckBuffer (object)) return 0;
  Py_buffer view;
  if (PyObject_GetBuffer (object, &view, PyBUF_FULL_RO) < 0) return -1;
  if (view.ndim < 1 || view.ndim > ITAPY_MAX_NDIM) { PyBuffer_Release (&view); return 0; }
  size_t total = 1;
  for (int d = 0; d < view.ndim; ++d) {
    if (view.shape[d] <= 0 || (size_t)view.shape[d] > PY_SSIZE_T_MAX / sizeof (double) / total) {
      PyBuffer_Release (&view);
      PyErr_SetString (PyExc_ValueError, "array dimensions must be positive and fit memory");
      return -1;
    }
    shape[d] = (size_t)view.shape[d];
    total *= shape[d];
  }
  double first;
  Py_ssize_t indices[ITAPY_MAX_NDIM] = {0};
  if (!buffer_number (PyBuffer_GetPointer (&view, indices), view.format, view.itemsize, &first)) {
    PyBuffer_Release (&view);
    return 0; /* Non-native formats can still be converted as Python sequences. */
  }
  double *copy = malloc (total * sizeof (double));
  if (!copy) { PyBuffer_Release (&view); PyErr_NoMemory (); return -1; }
  for (size_t i = 0; i < total; ++i) {
    buffer_number (PyBuffer_GetPointer (&view, indices), view.format, view.itemsize, copy + i);
    for (int d = view.ndim - 1; d >= 0; --d) {
      if (++indices[d] < view.shape[d]) break;
      indices[d] = 0;
    }
  }
  *data = copy;
  *ndim = (size_t)view.ndim;
  *count = total;
  PyBuffer_Release (&view);
  return 1;
}

typedef struct {
  double *data;
  size_t count, capacity, ndim, shape[ITAPY_MAX_NDIM];
  int leaf_depth;
} itapy_builder;

/* Infer a rectangular nested sequence; kernels apply their own finite-value requirements, including Kalman's explicitly masked missing
   observations. */
static int
copy_sequence (PyObject *object, size_t depth, itapy_builder *builder)
{
  if (PyUnicode_Check (object) || PyBytes_Check (object)) {
    PyErr_SetString (PyExc_TypeError, "expected numerical arrays, not strings");
    return 0;
  }
  if (!PySequence_Check (object)) {
    if (builder->leaf_depth >= 0 && depth != (size_t)builder->leaf_depth) {
      PyErr_SetString (PyExc_ValueError, "array must be rectangular");
      return 0;
    }
    builder->leaf_depth = (int)depth;
    double value = PyFloat_AsDouble (object);
    if (PyErr_Occurred ()) return 0;
    if (builder->count == builder->capacity) {
      size_t capacity = builder->capacity ? builder->capacity * 2 : 32;
      if (capacity < builder->capacity || capacity > PY_SSIZE_T_MAX / sizeof (double)) { PyErr_NoMemory (); return 0; }
      double *copy = realloc (builder->data, capacity * sizeof (double));
      if (!copy) { PyErr_NoMemory (); return 0; }
      builder->data = copy;
      builder->capacity = capacity;
    }
    builder->data[builder->count++] = value;
    return 1;
  }
  if (depth >= ITAPY_MAX_NDIM) {
    PyErr_SetString (PyExc_ValueError, "at most eight array dimensions are supported");
    return 0;
  }
  /* Snapshot references before conversion: __float__ on an element may mutate the original list, including shrinking it while this loop is
     running. */
  PyObject *sequence = PySequence_Tuple (object);
  if (!sequence) return 0;
  Py_ssize_t length = PyTuple_GET_SIZE (sequence);
  if (length <= 0 || (builder->shape[depth] && builder->shape[depth] != (size_t)length)) {
    Py_DECREF (sequence);
    PyErr_SetString (PyExc_ValueError, "array must be nonempty and rectangular");
    return 0;
  }
  builder->shape[depth] = (size_t)length;
  if (builder->ndim < depth + 1) builder->ndim = depth + 1;
  for (Py_ssize_t i = 0; i < length; ++i)
    if (!copy_sequence (PyTuple_GET_ITEM (sequence, i), depth + 1, builder)) { Py_DECREF (sequence); return 0; }
  Py_DECREF (sequence);
  return 1;
}

/* Common input conversion; ownership is transferred only after validation. */
static int
copy_array (PyObject *object, double **data, size_t *ndim, size_t *shape, size_t *count)
{
  *data = NULL;
  int buffered = copy_buffer (object, data, ndim, shape, count);
  if (buffered != 0) return buffered > 0;
  itapy_builder builder = {0};
  builder.leaf_depth = -1;
  if (!copy_sequence (object, 0, &builder)) { free (builder.data); return 0; }
  if (builder.ndim == 0 || builder.leaf_depth != (int)builder.ndim) {
    free (builder.data);
    PyErr_SetString (PyExc_ValueError, "expected a rectangular numerical array");
    return 0;
  }
  *data = builder.data;
  *ndim = builder.ndim;
  *count = builder.count;
  memcpy (shape, builder.shape, builder.ndim * sizeof (size_t));
  return 1;
}

/* Public private-helper: vectors retain the library's one-row convention. */
int
itapy_input_get (PyObject *object, itapy_input *out, const char *name)
{
  size_t ndim, shape[ITAPY_MAX_NDIM];
  memset (out, 0, sizeof *out);
  if (!copy_array (object, &out->data, &ndim, shape, &out->count)) return 0;
  if (ndim > 2) {
    itapy_input_clear (out);
    PyErr_Format (PyExc_ValueError, "%s must be a vector or matrix", name);
    return 0;
  }
  out->rows = ndim == 1 ? 1 : shape[0];
  out->cols = ndim == 1 ? shape[0] : shape[1];
  return 1;
}

/* Optional arrays are represented by an empty descriptor for None. */
int
itapy_optional_input (PyObject *object, itapy_input *out, const char *name)
{
  memset (out, 0, sizeof *out);
  return !object || object == Py_None || itapy_input_get (object, out, name);
}

/* Release copied storage; clearing twice is harmless. */
void
itapy_input_clear (itapy_input *input)
{
  free (input->data);
  memset (input, 0, sizeof *input);
}

/* Copy a numerical mask into the byte representation used by the C models. */
int
itapy_mask (const itapy_input *input, unsigned char **out, const char *name)
{
  *out = NULL;
  if (!input->data) return 1;
  unsigned char *mask = malloc (input->count);
  if (!mask) { PyErr_NoMemory (); return 0; }
  for (size_t i = 0; i < input->count; ++i) {
    double value = input->data[i];
    if (value != 0 && value != 1) {
      PyErr_Format (PyExc_ValueError, "%s entries must be zero or one", name);
      free (mask);
      return 0;
    }
    mask[i] = (unsigned char)value;
  }
  *out = mask;
  return 1;
}

/* Flatten rank <=8 tensors while preserving their row-major iteration order. */
int
itapy_flat_get (PyObject *object, double **out, size_t *count, const char *name)
{
  size_t ndim, shape[ITAPY_MAX_NDIM];
  (void)name;
  return copy_array (object, out, &ndim, shape, count);
}

/* Build nested lists recursively without exposing storage owned by the Array. */
static PyObject *
array_list (const itapy_array_object *self, Py_ssize_t dimension, Py_ssize_t offset)
{
  if (dimension == self->ndim) return PyFloat_FromDouble (self->data[offset]);
  PyObject *list = PyList_New (self->shape[dimension]);
  if (!list) return NULL;
  Py_ssize_t stride = self->strides[dimension] / (Py_ssize_t)sizeof (double);
  for (Py_ssize_t i = 0; i < self->shape[dimension]; ++i) {
    PyObject *item = array_list (self, dimension + 1, offset + i * stride);
    if (!item) { Py_DECREF (list); return NULL; }
    PyList_SET_ITEM (list, i, item);
  }
  return list;
}

/* Array owns its data; outstanding buffers retain self through Py_buffer.obj. */
static void
array_dealloc (itapy_array_object *self)
{
  free (self->data);
  PyTypeObject *type = Py_TYPE (self);
  type->tp_free ((PyObject *)self);
  Py_DECREF (type);
}

/* Export an immutable strided C-double buffer, including shape and byte strides. */
static int
array_buffer (itapy_array_object *self, Py_buffer *view, int flags)
{
  if (flags & PyBUF_WRITABLE) { PyErr_SetString (PyExc_BufferError, "Itauba result arrays are read-only"); return -1; }
  if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS) {
    int nontrivial = 0;
    for (Py_ssize_t d = 0; d < self->ndim; ++d) nontrivial += self->shape[d] > 1;
    if (nontrivial > 1) {
      PyErr_SetString (PyExc_BufferError, "Itauba result is C-contiguous, not Fortran-contiguous");
      return -1;
    }
  }
  if (PyBuffer_FillInfo (view, (PyObject *)self, self->data, self->count * (Py_ssize_t)sizeof (double), 1, flags) < 0)
    return -1;
  view->itemsize = flags == PyBUF_SIMPLE ? 1 : sizeof (double);
  view->format = flags & PyBUF_FORMAT ? "d" : NULL;
  view->ndim = flags & PyBUF_ND ? self->ndim : 1;
  view->shape = flags & PyBUF_ND ? self->shape : NULL;
  view->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? self->strides : NULL;
  return 0;
}

/* Allocate a shape-bearing Array and either copy or take a double buffer. */
static PyObject *
array_allocate (PyTypeObject *type, double *data, size_t ndim, const size_t *shape, int take)
{
  size_t count = 1;
  if (!ndim || ndim > ITAPY_MAX_NDIM) {
    if (take) free (data);
    PyErr_SetString (PyExc_ValueError, "result rank must be between one and eight");
    return NULL;
  }
  for (size_t d = 0; d < ndim; ++d) {
    if (!shape[d] || shape[d] > PY_SSIZE_T_MAX / sizeof (double) / count) {
      if (take) free (data);
      PyErr_SetString (PyExc_OverflowError, "result shape does not fit memory");
      return NULL;
    }
    count *= shape[d];
  }
  itapy_array_object *self = (itapy_array_object *)type->tp_alloc (type, 0);
  if (!self) {
    if (take) free (data);
    return NULL;
  }
  self->ndim = (Py_ssize_t)ndim;
  self->count = (Py_ssize_t)count;
  Py_ssize_t stride = sizeof (double);
  for (size_t d = ndim; d-- > 0;) {
    self->shape[d] = (Py_ssize_t)shape[d];
    self->strides[d] = stride;
    stride *= self->shape[d];
  }
  self->data = take ? data : malloc (count * sizeof (double));
  if (!self->data) { Py_DECREF (self); return PyErr_NoMemory (); }
  if (!take) memcpy (self->data, data, count * sizeof (double));
  return (PyObject *)self;
}

/* Construct an immutable copied Array from Python numerical input. */
static PyObject *
array_new (PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
  PyObject *object;
  static char *keywords[] = {"values", NULL};
  if (!PyArg_ParseTupleAndKeywords (args, kwargs, "O:Array", keywords, &object)) return NULL;
  double *data = NULL;
  size_t ndim, shape[ITAPY_MAX_NDIM], count;
  if (!copy_array (object, &data, &ndim, shape, &count)) return NULL;
  return array_allocate (type, data, ndim, shape, 1);
}

/* Shape is immutable and expressed in logical elements, not bytes. */
static PyObject *
array_shape (itapy_array_object *self, void *closure)
{
  (void)closure;
  PyObject *tuple = PyTuple_New (self->ndim);
  if (!tuple) return NULL;
  for (Py_ssize_t d = 0; d < self->ndim; ++d) {
    PyObject *size = PyLong_FromSsize_t (self->shape[d]);
    if (!size) { Py_DECREF (tuple); return NULL; }
    PyTuple_SET_ITEM (tuple, d, size);
  }
  return tuple;
}

/* Array length follows Python's leading-axis convention. */
static Py_ssize_t
array_length (itapy_array_object *self)
{
  return self->shape[0];
}

/* Sequence iteration returns independent leading-axis lists, never borrowed views. */
static PyObject *
array_item (itapy_array_object *self, Py_ssize_t index)
{
  if (index < 0 || index >= self->shape[0]) {
    PyErr_SetString (PyExc_IndexError, "array index out of range");
    return NULL;
  }
  return array_list (self, 1, index * self->strides[0] / (Py_ssize_t)sizeof (double));
}

/* Full tuple indices select scalars; other indexing uses a copied nested list. */
static PyObject *
array_subscript (itapy_array_object *self, PyObject *key)
{
  if (PyTuple_Check (key)) {
    Py_ssize_t dimensions = PyTuple_GET_SIZE (key), offset = 0;
    if (dimensions > self->ndim) { PyErr_SetString (PyExc_IndexError, "too many array indices"); return NULL; }
    for (Py_ssize_t d = 0; d < dimensions; ++d) {
      Py_ssize_t index = PyNumber_AsSsize_t (PyTuple_GET_ITEM (key, d), PyExc_IndexError);
      if (PyErr_Occurred ()) return NULL;
      if (index < 0) index += self->shape[d];
      if (index < 0 || index >= self->shape[d]) {
        PyErr_SetString (PyExc_IndexError, "array index out of range");
        return NULL;
      }
      offset += index * self->strides[d] / (Py_ssize_t)sizeof (double);
    }
    return array_list (self, dimensions, offset);
  }
  PyObject *list = array_list (self, 0, 0);
  if (!list) return NULL;
  PyObject *item = PyObject_GetItem (list, key);
  Py_DECREF (list);
  return item;
}

/* Produce ordinary Python lists for callers without a buffer consumer. */
static PyObject *
array_tolist (itapy_array_object *self, PyObject *unused)
{
  (void)unused;
  return array_list (self, 0, 0);
}

/* A concise representation deliberately avoids copying large numerical arrays. */
static PyObject *
array_repr (itapy_array_object *self)
{
  PyObject *shape = array_shape (self, NULL);
  if (!shape) return NULL;
  PyObject *result = PyUnicode_FromFormat ("itauba.Array(shape=%R, dtype='float64', readonly=True)", shape);
  Py_DECREF (shape);
  return result;
}

static PyMethodDef array_methods[] = {
    {"tolist", (PyCFunction)array_tolist, METH_NOARGS, "Return an independent nested Python list."},
    {NULL, NULL, 0, NULL}};
static PyGetSetDef array_getset[] = {{"shape", (getter)array_shape, NULL, "Tuple of logical dimensions.", NULL},
                                     {NULL, NULL, NULL, NULL, NULL}};
static PyType_Slot array_slots[] = {{Py_tp_new, array_new},       {Py_tp_dealloc, array_dealloc},
                                    {Py_tp_repr, array_repr},     {Py_tp_methods, array_methods},
                                    {Py_tp_getset, array_getset}, {Py_bf_getbuffer, array_buffer},
                                    {Py_mp_length, array_length}, {Py_mp_subscript, array_subscript},
                                    {Py_sq_item, array_item},     {0, NULL}};
static PyType_Spec array_spec = {"itauba.Array", sizeof (itapy_array_object), 0, Py_TPFLAGS_DEFAULT, array_slots};

/* Tensor results are immutable, own a copy and can outlive every input object. */
PyObject *
itapy_tensor (PyObject *module, const double *data, size_t ndim, const size_t *shape)
{
  itapy_module_state *state = PyModule_GetState (module);
  return array_allocate ((PyTypeObject *)state->array_type, (double *)data, ndim, shape, 0);
}

/* Common matrix form of the general tensor constructor. */
PyObject *
itapy_array (PyObject *module, const double *data, size_t rows, size_t cols)
{
  size_t shape[] = {rows, cols};
  return itapy_tensor (module, data, 2, shape);
}

/* Return a read-only numerical Array for a native byte mask. */
PyObject *
itapy_mask_array (PyObject *module, const unsigned char *mask, size_t rows, size_t cols)
{
  ita_matrix *matrix = NULL;
  if (!itapy_status (module, ita_matrix_new (rows, cols, &matrix), NULL, NULL)) return NULL;
  for (size_t i = 0; i < rows * cols; ++i) matrix->data[i] = mask[i];
  return itapy_matrix (module, matrix);
}

/* Transfer Itauba matrix data into a Python owner without an additional copy. */
PyObject *
itapy_matrix (PyObject *module, ita_matrix *matrix)
{
  if (!matrix) { PyErr_SetString (PyExc_RuntimeError, "missing numerical result"); return NULL; }
  itapy_module_state *state = PyModule_GetState (module);
  size_t shape[] = {matrix->rows, matrix->cols};
  double *data = matrix->data;
  matrix->data = NULL;
  ita_matrix_free (matrix);
  return array_allocate ((PyTypeObject *)state->array_type, data, 2, shape, 1);
}

/* Consume a plain matrix result or free it and raise for a failed call. */
PyObject *
itapy_matrix_result (PyObject *module, ita_status status, ita_matrix *matrix)
{
  if (itapy_status (module, status, NULL, NULL)) return itapy_matrix (module, matrix);
  ita_matrix_free (matrix);
  return NULL;
}

/* Reports retain the algorithm's exact units and stopping reason as enum values. */
PyObject *
itapy_report (const ita_report *report)
{
  if (!report) return Py_NewRef (Py_None);
  return Py_BuildValue ("{s:i,s:K,s:d}", "reason", (int)report->reason, "iterations",
                        (unsigned long long)report->iterations, "objective", report->objective);
}

/* Return one independent report dictionary per fitted row. */
PyObject *
itapy_reports (const ita_report *reports, size_t count)
{
  PyObject *list = PyList_New ((Py_ssize_t)count);
  if (!list) return NULL;
  for (size_t i = 0; i < count; ++i) {
    PyObject *item = itapy_report (reports + i);
    if (!item) { Py_DECREF (list); return NULL; }
    PyList_SET_ITEM (list, i, item);
  }
  return list;
}

/* Raise recoverable C failures with inspectable status, report and retained result. */
int
itapy_status (PyObject *module, ita_status status, PyObject *result, PyObject *report)
{
  if (status == ITA_OK) return 1;
  if (PyErr_Occurred ()) return 0;
  itapy_module_state *state = PyModule_GetState (module);
  PyObject *type = status == ITA_ALLOC                                   ? PyExc_MemoryError
                   : status == ITA_CONVERGENCE || status == ITA_INCREASE ? state->convergence
                                                                         : state->error;
  PyObject *exception = PyObject_CallFunction (type, "s", ita_status_string (status));
  if (!exception) return 0;
  PyObject *number = PyLong_FromLong (status);
  if (!number || PyObject_SetAttrString (exception, "status", number) < 0 ||
      PyObject_SetAttrString (exception, "result", result ? result : Py_None) < 0 ||
      PyObject_SetAttrString (exception, "report", report ? report : Py_None) < 0) {
    Py_XDECREF (number);
    Py_DECREF (exception);
    return 0;
  }
  Py_DECREF (number);
  PyErr_SetObject (type, exception);
  Py_DECREF (exception);
  return 0;
}

/* Options are mappings with string keys; each wrapper interprets its own fields. */
int
itapy_options (PyObject *options)
{
  if (!options || options == Py_None || PyDict_Check (options)) return 1;
  PyErr_SetString (PyExc_TypeError, "options must be a dict or None");
  return 0;
}

/* Reject misspelt option names instead of silently retaining a numerical default. */
int
itapy_check_keys (PyObject *options, const char *allowed)
{
  if (!itapy_options (options)) return 0;
  if (!options || options == Py_None) return 1;
  Py_ssize_t position = 0;
  PyObject *key, *value;
  while (PyDict_Next (options, &position, &key, &value)) {
    const char *text = PyUnicode_AsUTF8 (key);
    if (!text) return 0;
    size_t length = strlen (text);
    const char *candidate = allowed;
    int found = 0;
    while (*candidate) {
      while (*candidate == ' ') ++candidate;
      const char *end = strchr (candidate, ' ');
      size_t span = end ? (size_t)(end - candidate) : strlen (candidate);
      if (span == length && !strncmp (candidate, text, length)) { found = 1; break; }
      candidate += span;
    }
    if (!found) { PyErr_Format (PyExc_TypeError, "unknown option: %s", text); return 0; }
  }
  return 1;
}

/* Read a nonnegative size without accepting float truncation or unsigned wrapping. */
int
itapy_size (PyObject *options, const char *key, size_t *value)
{
  if (!itapy_options (options)) return 0;
  if (!options || options == Py_None) return 1;
  PyObject *item = PyDict_GetItemString (options, key);
  if (!item) return 1;
  Py_INCREF (item);
  PyObject *integer = PyNumber_Index (item);
  Py_DECREF (item);
  if (!integer) return 0;
  *value = PyLong_AsSize_t (integer);
  Py_DECREF (integer);
  return !PyErr_Occurred ();
}

/* Read a finite floating-point option, leaving the supplied default when absent. */
int
itapy_double (PyObject *options, const char *key, double *value)
{
  if (!itapy_options (options)) return 0;
  if (!options || options == Py_None) return 1;
  PyObject *item = PyDict_GetItemString (options, key);
  if (!item) return 1;
  Py_INCREF (item);
  *value = PyFloat_AsDouble (item);
  Py_DECREF (item);
  if (PyErr_Occurred ()) return 0;
  if (!isfinite (*value)) { PyErr_Format (PyExc_ValueError, "%s must be finite", key); return 0; }
  return 1;
}

/* Read a Python truth value rather than an unvalidated C integer. */
int
itapy_bool (PyObject *options, const char *key, int *value)
{
  if (!itapy_options (options)) return 0;
  if (!options || options == Py_None) return 1;
  PyObject *item = PyDict_GetItemString (options, key);
  if (!item) return 1;
  Py_INCREF (item);
  int truth = PyObject_IsTrue (item);
  Py_DECREF (item);
  if (truth < 0) return 0;
  *value = truth;
  return 1;
}

/* Controls accept max_iter/abs_tol/rel_tol, with optional nested control dict. */
int
itapy_control (PyObject *options, ita_control *control)
{
  if (!itapy_options (options)) return 0;
  PyObject *nested = options && options != Py_None ? PyDict_GetItemString (options, "control") : NULL;
  if (nested) { options = nested; }
  Py_XINCREF (options);
  int valid =
      itapy_check_keys (options, "max_iter abs_tol rel_tol") && itapy_size (options, "max_iter", &control->max_iter) &&
      itapy_double (options, "abs_tol", &control->abs_tol) && itapy_double (options, "rel_tol", &control->rel_tol);
  Py_XDECREF (options);
  return valid;
}

/* Dictionary builders consume their temporary value even if insertion fails. */
int
itapy_dict_set (PyObject *dict, const char *key, PyObject *value)
{
  if (!value) return 0;
  int status = PyDict_SetItemString (dict, key, value);
  Py_DECREF (value);
  return status == 0;
}

/* Module state traversal keeps Python references visible to cyclic GC. */
static int
module_traverse (PyObject *module, visitproc visit, void *arg)
{
  itapy_module_state *state = PyModule_GetState (module);
  Py_VISIT (state->array_type);
  Py_VISIT (state->error);
  Py_VISIT (state->convergence);
  return 0;
}

/* Clear references during interpreter/module teardown without touching C kernels. */
static int
module_clear (PyObject *module)
{
  itapy_module_state *state = PyModule_GetState (module);
  Py_CLEAR (state->array_type);
  Py_CLEAR (state->error);
  Py_CLEAR (state->convergence);
  return 0;
}

/* Initialise only interpreter-local objects and register separately owned methods. */
static int
module_execute (PyObject *module)
{
  itapy_module_state *state = PyModule_GetState (module);
  state->array_type = PyType_FromModuleAndSpec (module, &array_spec, NULL);
  state->error = PyErr_NewException ("itauba.Error", PyExc_RuntimeError, NULL);
  state->convergence = state->error ? PyErr_NewException ("itauba.ConvergenceError", state->error, NULL) : NULL;
  if (!state->array_type || !state->error || !state->convergence) return -1;
  if (PyModule_AddObjectRef (module, "Array", state->array_type) < 0 ||
      PyModule_AddObjectRef (module, "Matrix", state->array_type) < 0 ||
      PyModule_AddObjectRef (module, "Error", state->error) < 0 ||
      PyModule_AddObjectRef (module, "ConvergenceError", state->convergence) < 0 ||
      PyModule_AddFunctions (module, itapy_signal_methods) < 0 ||
      PyModule_AddFunctions (module, itapy_analysis_methods) < 0 ||
      PyModule_AddFunctions (module, itapy_model_methods) < 0)
    return -1;
  if (PyModule_AddIntConstant (module, "WITH_BAYES", ITAUBA_WITH_BAYES) < 0) return -1;
  return 0;
}

static PyModuleDef_Slot module_slots[] = {{Py_mod_exec, module_execute}, {0, NULL}};
static struct PyModuleDef module_definition = {PyModuleDef_HEAD_INIT,
                                               "_native",
                                               "Itauba's native CPython numerical bindings.",
                                               sizeof (itapy_module_state),
                                               NULL,
                                               module_slots,
                                               module_traverse,
                                               module_clear,
                                               NULL};

/* CPython's sole exported loader; the C library itself has no Python dependency. */
PyMODINIT_FUNC
PyInit__native (void)
{
  return PyModuleDef_Init (&module_definition);
}
