# Python
Install from the Itauba source directory. The package requires Python 3.10 or later. A source build also needs a C17 compiler, Python development headers and Git. The build backend obtains CMake when needed. [C library installation](dynamic-library.md)

```sh
python -m pip install .
```

Wheels build and package the static Curupixa core from source. The build fetches the current upstream branch by default. To build with an existing checkout, use the standard CMake source override. The installed-core option is for [regular CMake builds](dynamic-library.md#curupixa).

```sh
python -m pip install . -Ccmake.define.FETCHCONTENT_SOURCE_DIR_CURUPIXA=/absolute/path/to/curupixa
```

Installing a built wheel needs only Python. NumPy is optional.

## Choose a model
```python
import itauba

x = [[2, 2]]
references = [[1, 0], [0, 2]]
fit = itauba.run_model("fcls", x, references=references)
print(fit["a"].tolist())  # Approximately [[0.4, 0.6]]
```

Call `itauba.model_methods()` for the names available in your build. To try NNLS on the same data, change `"fcls"` to `"nnls"`. Supply the selected method's arguments by keyword. `help(itauba.fit)` shows the fixed-reference options. Bayesian selectors are available when `itauba.WITH_BAYES` is true. [Model catalogue](models.md)

| Task | Guide |
| --- | --- |
| Correct, resample or smooth spectra | [Signal operations](python-signals.md) |
| Select components, unmix, calibrate or propagate supplied draws | [Analysis and calibration](python-analysis.md) |
| Sample a posterior or filter with a supplied state-space model | [Bayesian models and Kalman filtering](python-models.md) |

## Arrays and options
Each row is one observation and each column is one variable. A plain vector is one row. For a scalar time series, pass `[[y0], [y1], ...]` to make each step a separate observation. Functions accept rectangular sequences and numerical buffers, including strided NumPy arrays.

An `itauba.Array` owns read-only data. `Matrix` is an alias. Use `.shape`, `array[row, column]` or `.tolist()` to inspect a result. `numpy.asarray(array)` gives a read-only view. Use `.copy()` for a writable array. Input arrays are copied before numerical work releases the GIL. Keep buffers stable during the copy if other threads can modify them.

Option dictionaries reject unknown keys. Iterative solvers use `max_iter`, `abs_tol` and `rel_tol`. Zero tolerances disable their tests where the solver supports this. The selected solver defines the report objective and its units. A report contains `reason`, `iterations` and `objective`. Use `itauba.StopReason` for names.

## Handle a solver limit
Invalid arguments can raise Python exceptions such as `TypeError` or `ValueError`. Numerical failures raise `itauba.Error` with a named `itauba.Status` value in `error.status`. Allocation failure raises `MemoryError`. `ConvergenceError` is the subclass for a solver limit or an objective increase. Inspect `error.result` for a retained result and `error.report` for its stopping information.

```python
try:
    fit = itauba.run_model("nnls", x, references=references, control={"max_iter": 1})
except itauba.ConvergenceError as error:
    print(error.report)
    fit = error.result  # The feasible result at the limit.
```

## C consumers and tests
Wheels include headers and static libraries for their platform. Use `itauba.get_include()` to locate the headers, or set `CMAKE_PREFIX_PATH` from `itauba.get_cmake_prefix()` and link `itauba::itauba`. [CMake consumer example](dynamic-library.md#cmake-consumer)

To check an installed package from the source directory:

```sh
python -m unittest discover -s tests -p 'test_python*.py'
python examples/python_native.py
```
