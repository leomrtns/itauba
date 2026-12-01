/* Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT */
/*! \file native.h
    \brief Private CPython binding helpers; not part of the numerical C ABI.
    Inputs are copied while the GIL is held, so numerical work can safely release
    it. Outputs own their storage independently. Every helper requires the GIL. */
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

/* Accept a numerical vector or rectangular matrix, including compatible buffers.
   Kernels validate finiteness; Kalman permits explicitly masked missing values.
   None is accepted only by itapy_optional_input (empty output). */
int itapy_input_get (PyObject *object, itapy_input *out, const char *name);
int itapy_optional_input (PyObject *object, itapy_input *out, const char *name);
void itapy_input_clear (itapy_input *input);
/* Copy nested numerical data of any rank <=8 into a flat buffer. */
int itapy_flat_get (PyObject *object, double **out, size_t *count, const char *name);
/* Array results copy their input. Matrix results steal the ita_matrix, including
   on Python allocation failure. Tensor shape/count products must be valid. */
PyObject *itapy_array (PyObject *module, const double *data, size_t rows, size_t cols);
PyObject *itapy_tensor (PyObject *module, const double *data, size_t ndim, const size_t *shape);
PyObject *itapy_matrix (PyObject *module, ita_matrix *matrix);
PyObject *itapy_report (const ita_report *report);
PyObject *itapy_reports (const ita_report *reports, size_t count);
/* Set an exception and return 0 for non-OK. If result/report exist, attach them
   as exception.result/.report. Borrowed inputs; caller still decrefs result. */
int itapy_status (PyObject *module, ita_status status, PyObject *result, PyObject *report);
/* Option dictionaries are optional (None). Unknown keys checked by wrapper.
   Helpers retain existing default when a key is absent. */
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
