/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
/*! \file core.h
    \brief Storage, recoverable status, solver controls and local numerical primitives.

    Every task header includes this foundation. Include it alone for matrices, QR or RNG.
    Matrices are contiguous observation-by-variable arrays: x[i*cols+j]. Inputs
    are borrowed and read-only. Unless explicitly documented otherwise, dimensions
    must be positive, arrays finite, output pointers required, and allocated
    outputs independent. Failure initialises *out=NULL except documented retained
    optimisation iterates. Destroy every non-NULL result with its named destructor.
    Public result fields may be inspected, but preserve metadata/pointer invariants
    before passing a result back into the library. See docs/api.md.
 */
#ifndef ITAUBA_CORE_H
#define ITAUBA_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
  ITA_OK = 0,   /**< Calculation/sampling schedule completed; not a scientific adequacy claim. */
  ITA_INVALID,  /**< Invalid dimensions, pointers, finite-value domain or model parameters. */
  ITA_ALLOC,    /**< Allocation failed; owned partial results are cleaned up. */
  ITA_OVERFLOW, /**< An explicitly checked allocation-size product cannot be represented. */
  ITA_RANK,     /**< Required numerical linear/affine rank is absent. */
  ITA_NUMERIC,  /**< Unrepresentable arithmetic, unusable factorisation or random-draw failure. */
  ITA_CONVERGENCE, /**< Finite iteration bound exhausted; consult the function's retention rule. */
  ITA_INCREASE     /**< An optimisation objective increased beyond its round-off allowance. */
} ita_status;
typedef enum {
  ITA_STOP_NONE = 0,
  ITA_STOP_ABSOLUTE,
  ITA_STOP_RELATIVE,
  ITA_STOP_LIMIT,
  ITA_STOP_NUMERIC,
  ITA_STOP_INCREASE,
  ITA_STOP_DIRECT
} ita_stop_reason;
typedef struct {
  size_t max_iter; /**< Positive finite bound, with algorithm-specific iteration units. */
  double abs_tol;  /**< Nonnegative finite absolute threshold; zero disables this optional test. */
  double rel_tol;  /**< Nonnegative finite relative threshold; zero disables this optional test. */
} ita_control;
typedef struct {
  ita_stop_reason reason; /**< Why the calculation stopped; NONE until a reason is available. */
  size_t iterations; /**< Completed iterations/sweeps; nested controls can have separate reports. */
  double objective;  /**< Algorithm-defined quantity/units, not necessarily RSS; may start at
                        infinity. */
} ita_report;
typedef struct {
  size_t rows, cols; /**< Positive shape of independently owned contiguous storage. */
  double *data;      /**< rows*cols entries, element (i,j) at data[i*cols+j]. */
} ita_matrix;
typedef struct {
  uint64_t state; /**< Local generator state; initialise with ita_rng_seed rather than interpreting
                     it. */
} ita_rng;

/*! \brief Describe a recoverable library status.
    status may be any integer enum value; unknown values return "unknown status". The returned
   static string is borrowed, immutable and must not be freed.
 */
const char *ita_status_string (ita_status status);

/*! \brief Construct general iterative stopping controls.
    Returns max_iter=1000, abs_tol=0 and rel_tol=1e-8 by value. Zero tolerances disable optional
   tests; each algorithm defines their quantities and units. SVD and model-specific defaults can
   differ.
 */
ita_control ita_control_default (void);

/*! \brief Allocate an independent zero-filled row-major matrix.
    rows and cols must be positive; out is required. On success *out owns rows*cols doubles. Returns
   ITA_INVALID, ITA_OVERFLOW or ITA_ALLOC with *out=NULL on failure; destroy with ita_matrix_free.
 */
ita_status ita_matrix_new (size_t rows, size_t cols, ita_matrix **out);

/*! \brief Copy a finite array into an owned matrix.
    x supplies rows*cols readable doubles and is never modified. Positive dimensions and out are
   required. Returns ITA_INVALID for invalid/non-finite input and ITA_ALLOC on allocation failure;
   *out=NULL on error. Destroy success with ita_matrix_free.
 */
ita_status ita_matrix_copy (const double *x, size_t rows, size_t cols, ita_matrix **out);

/*! \brief Destroy a library-created matrix and its data.
    matrix may be NULL. Pass an object returned by an Itauba matrix operation, not a stack
   descriptor or a borrowed view. All pointers to its data become invalid; do not free the data
   separately.
 */
void ita_matrix_free (ita_matrix *matrix);

/*! \brief Release a standalone buffer allocated by Itauba.
    pointer may be NULL. Use for the standalone despike mask, not nested fields of compound results;
   those require their own destructor. Do not pass caller-owned or already freed storage.
 */
void ita_free (void *pointer);

/*! \brief Initialise caller-owned reproducible random state.
    rng points to writable state; NULL is a no-op. Every uint64_t seed, including zero, is valid. A
   stream is local to this object; serialise concurrent changes to the same state.
 */
void ita_rng_seed (ita_rng *rng, uint64_t seed);

/*! \brief Draw an open-interval uniform variate and advance local state.
    Seed rng first with ita_rng_seed. Returns a value strictly between zero and one, or NaN for
   NULL. No process-global random state is used.
 */
double ita_rng_uniform (ita_rng *rng);

/*! \brief Draw a standard normal variate and advance local state.
    rng must have been seeded; NULL returns NaN. The Box-Muller transform consumes fresh uniforms
   without a hidden cached value. Output is dimensionless with mean zero and variance one.
 */
double ita_rng_normal (ita_rng *rng);

/*! \brief Solve a full-column-rank least-squares problem by pivoted QR.
    a is m*n row-major, y has m entries, and caller-owned x has n entries. Require m>=n>0, finite
   inputs and disjoint output. Returns ITA_RANK for a numerically dependent design,
   ITA_ALLOC/ITA_NUMERIC on failure; x is valid only on ITA_OK. Allocates local work; it does not
   form normal equations.
 */
ita_status ita_lstsq (const double *a, size_t m, size_t n, const double *y, double *x);
#ifdef __cplusplus
}
#endif
#endif
