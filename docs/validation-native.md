# Shared foundation and native Python validation

## Header layout and wide-format migration

Both repositories now separate public `include/<project>/` headers from private
`src/` implementation storage. Itauba's split sources carry their owning module
prefix. Generated header/source annotations and `docs/source-map.md` are checked
by `tools/module_map.py`; `tools/format_c.py` reproduces the shared wide style.
Public include names and C signatures remain unchanged.

The migration passed 47 Curupixa and 51 Itauba CMake checks, 38 Python tests,
and 172 standalone/combined C/C++ checks of Curupixa's 83 installed headers
(including its generated configuration header). Curupixa's retained Autotools
build was also exercised: one core-only and 45 full-library tests passed.
The generated source archive contained all 167 maintained CMake source/header
paths and built the core successfully. A lexical comparison covered 303 C and
header files against the pre-migration revisions: executable/declaration tokens
were unchanged, except one test's intentionally relocated source include.

The formatter was checked for idempotence. Formatting and module navigation are
developer tools, not runtime dependencies. Hand-written source builds must use
the new paths; exported CMake targets, pkg-config and installed include paths
continue to carry their dependencies. Native Windows/macOS results still depend
on their actual CI runs.

The source-map checker serialises repository and include paths with forward
slashes on every host. Native Windows backslashes previously caused the
documentation check to fail despite passing numerical tests. A regression test
exercises both Windows and POSIX path objects on every host; the Windows CI job
also runs the actual source-map comparison. No annotation or generated table
needs platform-specific regeneration.

## Native-package implementation checks

The foundation split moves the existing numerical kernels rather than changing
the scientific models. Itauba's QR, thin SVD and SplitMix entry points delegate
to Curupixa. A dual-API C consumer checks analytic regression, matching failures
and the known seed-zero SplitMix word through both interfaces.

## Cloud checks

The Linux cloud validation for this change includes:

- Curupixa's full Release suite: 47 tests, and core-only static/shared suites:
  three tests each. Installed C and C++ consumers use only `curupixa::core`.
- Itauba's default CMake build: 50 checks, including numerical suites, C/C++
  headers/consumers, allocation failures and symbol inspection. The reduced
  Bayesian-disabled Python build has 45 CMake checks.
- Both independent NumPy/SciPy reference suites against the shared Itauba C
  library, retaining the previously documented deterministic and posterior
  oracles.
- The native Python unittest suite: 38 tests. They use standard-library
  calculations; one optional NumPy interoperability test additionally checks
  strided/Fortran input and read-only output ownership.
- AddressSanitizer and UndefinedBehaviourSanitizer on the C suites and all 1372
  allocation-failure cases. An instrumented native extension also runs the
  Python suite with Python's malloc allocator. Leak detection is disabled for
  that interpreter process; C ownership/allocation sweeps retain their leak
  accounting.
- Shared prefix installation imported without `LD_LIBRARY_PATH`; a static wheel
  installed in a clean environment; and an external CMake consumer using the
  wheel's exported C development prefix.
- Automatic source fetching, an offline source override, installed-package discovery, and a parent project adding both Curupixa and Itauba as subdirectories. The current source configuration tracks Curupixa's upstream `origin/main`. [Build options](dynamic-library.md)

The Python tests compare FCLS with an analytic constrained solution, PCA with
known scatter, interpolation and derivatives with exact polynomials, and Kalman
means and full-path covariance with a joint Gaussian calculation. Bayesian
checks cover a truncated-normal contribution posterior, a conjugate smooth
baseline, Gaussian uncertain-reference/group posteriors, fresh Student-t
predictive noise, and the ordinary split-Rhat formula. These supplement the
larger existing C and SciPy posterior checks; finite output alone is not the
acceptance criterion.

Boundary tests cover retained iteration-limit results, rank errors, malformed
shapes, unknown options, seed bounds, live memoryviews after owner-variable
deletion, callback exception propagation, and Python conversion methods that
mutate their input sequences or option dictionaries. The latter exposed a
sequence-conversion memory error during review; immutable tuple snapshots now
protect traversal.

The subsequent Windows link fix replaces the foundation's POSIX `lgamma_r`
dependency with standard C gamma/recurrence/Stirling/reflection calculations
and a locally computed sign. Itauba pins that fixed revision and uses the same
routine for N-FINDR's log-factorial volume term. Foundation tests cover poles,
subnormals and near-overflow log-gamma, with independent SciPy/mpmath checks.
Unix CI also inspects undefined symbols to prevent reintroducing `lgamma_r`,
`lgamma` or shared `signgam` into the portable core. Native Windows results
still need the actual Windows CI run; Linux checks alone do not establish them.

## Repeating the Python checks

```sh
python -m pip install .
python -m unittest discover -s tests -p 'test_python*.py'
python examples/python_native.py
```

Use a clean virtual environment to verify that NumPy is optional. Tests for
deliberately omitted Bayesian functions are skipped in a reduced build, rather
than testing a different implementation. The [Python guide](python.md) gives
the installation switches. Normal C and optional independent reference checks
remain documented in [validation](validation.md) and
[extension validation](validation-extensions.md).

## Limits of this validation

Linux cloud execution does not establish Windows/macOS success. CI includes
native Python 3.10/3.13 jobs on those platforms and portable Curupixa-core jobs;
consult their actual results. Curupixa's retained Autotools source lists were
updated, but the local cloud image lacks its generator tools; CI runs that
build separately. No wheel is published to PyPI by these changes.

The tests do not establish general performance superiority, MCMC convergence for
an arbitrary dataset, physical component purity or prior-insensitive intervals.
The Kalman and extended-posterior Python objects currently retain native results
plus public array copies for follow-up operations, approximately doubling their
array payload. This memory cost is documented rather than hidden behind a
zero-copy claim.
