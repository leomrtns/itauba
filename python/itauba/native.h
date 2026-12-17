/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file native.h
   \brief Private CPython helpers. Call these with the GIL held.
   Copy inputs before releasing the GIL for a numerical call. Release input copies with itapy_input_clear. */
#ifndef ITAUBA_PY_NATIVE_H
#define ITAUBA_PY_NATIVE_H
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "itauba.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
  double *data;             /* malloc-owned copy; release with itapy_input_clear. */
  size_t rows, cols, count; /* Vectors have rows=1, cols=length. */
} itapy_input;

/* Copy a numerical vector or matrix. itapy_optional_input also accepts None (empty output). */
int itapy_input_get (PyObject *object, itapy_input *out, const char *name);
int itapy_optional_input (PyObject *object, itapy_input *out, const char *name);
void itapy_input_clear (itapy_input *input);
/* Convert an already shape-checked numerical 0/1 mask. The caller frees *out. */
int itapy_mask (const itapy_input *input, unsigned char **out, const char *name);
/* Copy nested numerical data of any rank <=8 into a flat buffer. */
int itapy_flat_get (PyObject *object, double **out, size_t *count, const char *name);
/* Array and tensor wrappers copy the input. Matrix wrappers consume matrix, including on failure. */
PyObject *itapy_array (PyObject *module, const double *data, size_t rows, size_t cols);
PyObject *itapy_mask_array (PyObject *module, const unsigned char *mask, size_t rows, size_t cols);
PyObject *itapy_tensor (PyObject *module, const double *data, size_t ndim, const size_t *shape);
PyObject *itapy_matrix (PyObject *module, ita_matrix *matrix);
PyObject *itapy_matrix_result (PyObject *module, ita_status status, ita_matrix *matrix);
PyObject *itapy_report (const ita_report *report);
PyObject *itapy_reports (const ita_report *reports, size_t count);
/* Raise for non-OK status, with optional borrowed result and report. Return 1 on success. */
int itapy_status (PyObject *module, ita_status status, PyObject *result, PyObject *report);
/* Absent keys leave defaults unchanged. Each wrapper declares its allowed keys. */
int itapy_options (PyObject *options);
int itapy_check_keys (PyObject *options, const char *allowed); /* space-separated */
int itapy_size (PyObject *options, const char *key, size_t *value);
int itapy_double (PyObject *options, const char *key, double *value);
int itapy_bool (PyObject *options, const char *key, int *value);
int itapy_control (PyObject *options, ita_control *control);
int itapy_dict_set (PyObject *dict, const char *key, PyObject *value); /* steals value */

extern PyMethodDef itapy_signal_methods[];
extern PyMethodDef itapy_analysis_methods[];
extern PyMethodDef itapy_model_methods[];
#endif
