#!/usr/bin/env python3
"""Call the shared C library directly with ctypes.

Run python3 examples/python_api.py build/libitauba.so after make.
Declare the C argument and result types before calling each function.
"""
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
import ctypes as C
from pathlib import Path
import sys


class Matrix(C.Structure):
    _fields_ = [("rows", C.c_size_t), ("cols", C.c_size_t),
                ("data", C.POINTER(C.c_double))]


def main():
    library = C.CDLL(str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/libitauba.so").resolve()))
    library.ita_matrix_copy.argtypes = [C.POINTER(C.c_double), C.c_size_t,
                                        C.c_size_t, C.POINTER(C.POINTER(Matrix))]
    library.ita_matrix_copy.restype = C.c_int
    library.ita_matrix_free.argtypes = [C.POINTER(Matrix)]
    library.ita_matrix_free.restype = None
    library.ita_lstsq.argtypes = [C.POINTER(C.c_double), C.c_size_t,
                                 C.c_size_t, C.POINTER(C.c_double), C.POINTER(C.c_double)]
    library.ita_lstsq.restype = C.c_int
    design = (C.c_double * 6)(1, 0, 1, 1, 1, 2)
    observed = (C.c_double * 3)(2, 5, 8)
    coefficients = (C.c_double * 2)()
    status = library.ita_lstsq(design, 3, 2, observed, coefficients)
    if status:
        raise RuntimeError(f"least squares failed with status {status}")
    print("intercept, slope:", list(coefficients))
    result = C.POINTER(Matrix)()
    status = library.ita_matrix_copy(observed, 1, 3, C.byref(result))
    if status:
        raise RuntimeError(f"matrix copy failed with status {status}")
    try:
        # Copy the values before freeing the C allocation.
        values = [result.contents.data[j] for j in range(result.contents.cols)]
        print("owned C matrix copied into Python:", values)
    finally:
        library.ita_matrix_free(result)


if __name__ == "__main__":
    main()
