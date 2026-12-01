/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#ifndef ITAUBA_CORE_H
#define ITAUBA_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { ITA_OK=0, ITA_INVALID, ITA_ALLOC, ITA_OVERFLOW, ITA_RANK,
               ITA_NUMERIC, ITA_CONVERGENCE, ITA_INCREASE } ita_status;
typedef enum { ITA_STOP_NONE=0, ITA_STOP_ABSOLUTE, ITA_STOP_RELATIVE,
               ITA_STOP_LIMIT, ITA_STOP_NUMERIC, ITA_STOP_INCREASE,
               ITA_STOP_DIRECT } ita_stop_reason;
typedef struct { size_t max_iter; double abs_tol, rel_tol; } ita_control;
typedef struct { ita_stop_reason reason; size_t iterations; double objective; } ita_report;
typedef struct { size_t rows, cols; double *data; } ita_matrix;
typedef struct { uint64_t state; } ita_rng;
const char *ita_status_string(ita_status status);
ita_control ita_control_default(void);
ita_status ita_matrix_new(size_t rows, size_t cols, ita_matrix **out);
ita_status ita_matrix_copy(const double *x, size_t rows, size_t cols, ita_matrix **out);
void ita_matrix_free(ita_matrix *matrix);
void ita_free(void *pointer);
void ita_rng_seed(ita_rng *rng, uint64_t seed);
double ita_rng_uniform(ita_rng *rng);
double ita_rng_normal(ita_rng *rng);
/* A is m*n row-major, y m. Full-column-rank Householder QR with pivoting.
   Outputs x n, no overlap with inputs. m>=n. */
ita_status ita_lstsq(const double *a, size_t m, size_t n, const double *y, double *x);
#ifdef __cplusplus
}
#endif
#endif
