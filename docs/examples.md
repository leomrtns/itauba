# Examples and the headers they use

All programs build with `make` or the CMake examples option. The numerical API
has no file-format dependency. The private `text_matrix.h/.c` helper is used
only by the file-based programs; downstream code with arrays does not need it.

| Program | Headers used | Meaning of rows and columns |
| --- | --- | --- |
| `itauba-workflow` | `signal.h`, `analysis.h`, `unmix.h` | Four embedded observation rows, seven ordered channels; correction → selection → fitting |
| `itauba-baseline` | `signal.h` | Independent row signals, columns are channels/sample indices |
| `itauba-mcr` | `unmix.h` | Observations by measured variables, fitted as A*S |
| `itauba-kalman` | `kalman.h` | Ordered time rows, simultaneous variables in columns |
| `itauba-bayes_uncertainty` | `bayes.h`, `uncertainty.h`, `unmix.h` | Two embedded signals; joint posterior plus a separate conditional NNLS sensitivity calculation |

Every example starts with a file introduction describing the data, invocation,
assumptions and include choice. Read [`workflow.c`](../examples/workflow.c)
first when learning the C call sequence. Its three numerical stages each need
one task header, return independent output and have a matching destructor.
Nothing in that workflow requires a Bayesian header or an image object.

## Array-only workflow

```sh
build/itauba-workflow
```

The synthetic input contains two reference signals with a linear baseline.
Rubberband correction recovers that specifically constructed baseline. ATGP
selects two corrected observations, then NNLS fits their contributions. The
reported A columns follow the selected row order, which need not equal the
order of the original synthetic reference array. A small RSS here verifies
the example's construction, not general purity or component identifiability.

## Text matrix correction and factorisation

Input is a finite rectangular whitespace-delimited numeric matrix, without
header, comments, missing markers or a coordinate column. Blank lines are
ignored. Output uses 17 significant digits. Named output files are replaced.

```sh
build/itauba-baseline examples/matrix.txt build/corrected.txt build/baseline.txt 100000 .01
build/itauba-mcr examples/matrix.txt 2 build/A.txt build/S.txt build/residual.txt nonnegative 42
```

The baseline example passes a NULL axis, hence channel indices; it writes both
the baseline and signed corrected input. Do not assume those corrected values
are suitable for nonnegative MCR. Use the explicit `signed` argument when that
model is intended. `closure` instead fits each contribution row on the simplex;
it is conditional on a scientifically meaningful fraction interpretation.
The factor outputs have shapes A n*k, S k*p and residual n*p. Neither example
requires an extraction header because references need not come from an extractor.

Exit status 0 means success, 1 means usage/I/O/numerical failure, and 2 means
diagnostic iterates were written after a limit or objective increase. Inspect
reports before using those iterates. All non-NULL results are destroyed,
including limited results.

## Ordered-state inference

```sh
build/itauba-kalman examples/matrix.txt build/state_mean.txt build/state_variance.txt .1 .01 smooth
```

Here rows are time steps, not independent spectra. The demonstration sets
F=H=I, R=.1I, Q=.01I, initial mean zero and initial covariance R. These are
supplied modelling assumptions; the program does not estimate them. Without
`smooth`, output is causal filtered moments. With it, RTS uses the full sequence.
Both text outputs are n*p; the variance file contains marginal diagonal entries
only. Use `ita_kalman_sample` for correlated trajectories rather than drawing
independently from these marginal variances.

## Posterior draws and conditional refitting

```sh
build/itauba-bayes_uncertainty
```

`bayes.h` supplies joint fixed-reference/baseline inference; `uncertainty.h`
summarises draws and executes a callback; that callback includes `unmix.h`
because it invokes NNLS on each corrected scenario. The joint posterior interval
and the NNLS sensitivity interval are intentionally labelled differently. The
latter is not a second estimate of the same posterior distribution. This short
example demonstrates the interface, not convergence assessment; the model and
diagnostic qualifications are in [uncertainty.md](uncertainty.md).

## Python boundary

`python3 examples/python_native.py` uses the native `itauba` package for a
self-contained correction → ATGP → NNLS workflow and supplied-draw uncertainty
propagation. Install the package first. It needs no NumPy or file input. See
[the Python guide](python.md) for owned arrays, options and recoverable errors.

`python3 examples/python_api.py build/libitauba.so` demonstrates standard-library
`ctypes` declarations, explicit pointer ownership and copying before destruction.
It remains a raw ABI example. Keeping a Python view after freeing the
C result is invalid. The same rule applies to C pointers into retained results.
