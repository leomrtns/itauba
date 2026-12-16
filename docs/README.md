# Itauba documentation
Itauba corrects signals, fits mixtures and calibrates spectra from dense arrays. Put observations in rows and variables in columns. The C and Python APIs use the same numerical solvers.

- [Set up](dynamic-library.md) builds the C library and links a program. See [Python usage](python.md) for the native package.
- [Choose a model](models.md) compares inputs, options and outputs and shows how to change methods in one call.
- [Work through a spectrum](spectral-tutorial.md) estimates a baseline, fits a mixture and predicts concentration from labelled spectra.

For an exact C function contract, use the [public function index](api-index.md). The [C API guide](api.md) covers arrays, errors and ownership. See [architecture](architecture.md) for dependency and header choices, and [references](provenance.md) for the scientific sources.
