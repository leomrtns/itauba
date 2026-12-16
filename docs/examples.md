# Examples
Choose the [spectral tutorial](spectral-tutorial.md) for a complete synthetic example with a figure, or the [model catalogue](models.md#run-a-model-in-c) for a short C program that swaps between three fitting methods.

## Command-line examples
Run from the source checkout after building the examples. The paths below use the default Make output directory. For CMake, use the chosen build directory.

```sh
build/itauba-workflow
build/itauba-baseline examples/matrix.txt build/corrected.txt build/baseline.txt 100000 .01
build/itauba-mcr examples/matrix.txt 2 build/A.txt build/S.txt build/residual.txt nonnegative 42
build/itauba-kalman examples/matrix.txt build/state_mean.txt build/state_variance.txt .1 .01 smooth
build/itauba-bayes_uncertainty
```

[`itauba-workflow`](../examples/workflow.c) corrects embedded signals, selects observations with ATGP and fits their contributions with NNLS. [`itauba-baseline`](../examples/baseline.c) writes the estimated baseline and signed correction. [`itauba-mcr`](../examples/mcr.c) writes `A[n,k]`, `S[k,p]` and the signed residual. Use `signed` for an unconstrained signed fit or `closure` when contributions should be fractions.

[`itauba-kalman`](../examples/kalman.c) interprets rows as time steps. The example supplies independent random-walk dynamics with identity transition and observation matrices. The output variance file contains the marginal diagonal. `smooth` uses all observations for RTS smoothing. [`itauba-bayes_uncertainty`](../examples/bayes_uncertainty.c) compares a joint posterior interval with the sensitivity of a separate NNLS fit to baseline draws.

Text inputs are rectangular whitespace-delimited numeric matrices with finite values and optional blank lines. Named output files are replaced. The baseline and MCR examples exit with 0 on success, 1 on usage, I/O or numerical error, and 2 if they write a diagnostic iterate after a limit or an increase.

## Python
The [native example](../examples/python_native.py) needs the installed package. The [ctypes example](../examples/python_api.py) uses the standard library and takes a path to the shared library. [Python usage](python.md)
