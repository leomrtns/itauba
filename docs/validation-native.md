# Native build and Python checks
Run the binding tests against an installed package in a clean environment.

```sh
python -m pip install .
python -m unittest discover -s tests -p 'test_python*.py'
python examples/python_native.py
```

The suite checks analytic fits and state and posterior moments. Binding tests also cover invalid inputs, retained iterates, read-only array views, mutable input conversion and errors raised by callbacks. The NumPy interoperability test is optional. For shared-library and reduced-build commands, see [installation](dynamic-library.md) and [Python usage](python.md).

## Foundation and packaging
The Linux migration checks exercised static and shared Curupixa core builds, installed C and C++ consumers, a shared Itauba installation and an isolated Python wheel. An external CMake consumer linked against the wheel's exported development files. A dual-API test compares regression, failures and a seeded random value through the Itauba and Curupixa interfaces.

Dependency checks include the upstream source build, an explicit checkout, an installed package and a parent project using both repositories as subdirectories. The current configuration tracks Curupixa's `origin/main`. Shared libraries and wheels can therefore reflect different upstream commits when built at different times.

The source-map test uses both Windows and POSIX path formats. CI runs platform-specific C and Python build jobs. See their results for Windows and macOS validation. [CI workflow](../.github/workflows/ci.yml)
