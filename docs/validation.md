# Numerical validation
## Run the checks
These commands run the checks for a CMake build configured with testing enabled.

```sh
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
```

The GNU Make frontend also provides `make check`, `make check-install` and `make sanitize`. Header and installed-consumer tests check C and C++ builds and the exported interfaces. Minimal static consumers check that a direct call does not link unrelated solver objects. Allocation-injection tests exercise cleanup and output ownership on failure.

Run the optional independent comparisons against an ELF shared library with NumPy and SciPy installed.

```sh
python3 tests/reference_checks.py build/libitauba.so
python3 tests/extension_checks.py build/libitauba.so
```

`make check-python` runs both comparisons. See [native build and Python checks](validation-native.md) and [extension oracles](validation-extensions.md) for their scope.

## What the checks compare
- **Signals and least squares.** Normalisation and interpolation use direct NumPy calculations. Savitzky–Golay and opening use SciPy references. AsLS is checked against a sparse solve with the same reweighting schedule. QR, polynomial and EMSC tests check rank and solutions against independent least-squares calculations.
- **Mixtures and calibration.** PCA uses NumPy SVD as a reference. UCLS, NNLS and FCLS compare coefficients, feasibility and objective values with independent optimisers. Ridge MCR tests compare against solutions of the penalised subproblems. PLS1 tests include labelled mixtures and independent predictions.
- **Posterior draws.** Scalar fixed-reference and smooth-baseline examples have tractable truncated-normal and multivariate normal posteriors. A joint amplitude/baseline example also checks the cross-covariance to test uncertainty coupling.

These comparisons check the implemented calculations on defined inputs. For scientific use, examine residual structure, rank and sensitivity to starting points. Assess chains and model assumptions before interpreting posterior intervals.
