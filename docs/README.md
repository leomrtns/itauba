# Itauba documentation
Itauba works with row-major matrices of observations by variables. A row can contain a spectrum, a time point with simultaneous measurements, or any other signal whose variables are ordered as the selected method requires. The C library and native Python package share the same numerical implementation.

Start with the [model catalogue](models.md) to compare inputs, controls and outputs. The [shared-library guide](dynamic-library.md) builds and links a small C program. The [spectral tutorial](spectral-tutorial.md) shows how to estimate a baseline, fit mixtures and predict a concentration from calibration data.

Use the [public function index](api-index.md) for exact C contracts and the [Python guide](python.md) for Python shapes, options and errors. The [references and provenance](provenance.md) page records the scientific sources and links to the method guides.
