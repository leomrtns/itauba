<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo.itauba-vector-dark.svg">
  <img src="assets/logo.itauba-vector.svg" height="170" align="right" alt="Itauba sailing ship logo">
</picture>

# Itauba
Itauba is a C library and native Python package for signal correction, spectral unmixing and calibration. It also provides component extraction, Kalman inference and Bayesian models. Inputs are dense arrays with observations in rows and variables in columns.

- [Model catalogue](docs/models.md) lists every selector, its options and result. Compare methods with `ita_model_run` in C or `itauba.run_model` in Python.
- [Spectral tutorial](docs/spectral-tutorial.md) works through baseline correction, mixture fitting and calibration with a reproducible figure.
- [Shared-library guide](docs/dynamic-library.md) builds and links Itauba from C or C++. [Python guide](docs/python.md) covers installation and calling conventions.

## Get started
Install the Python package into your environment from the source checkout.

```sh
python -m pip install .
```

```python
import itauba

fit = itauba.run_model("fcls", [[2, 2]], references=[[1, 0], [0, 2]])
print(fit["a"].tolist())  # Approximately [[0.4, 0.6]].
```

Source builds require CMake 3.21 or newer and a C17 compiler. The public C headers support C99. CMake fetches Curupixa's current `origin/main` during configuration. A checkout made with `git clone --recursive https://github.com/leomrtns/itauba.git` uses the same build commands. See [build options](docs/dynamic-library.md) for C-only, shared-library and offline builds.

## Documentation
Start with the [documentation index](docs/README.md). To browse it locally with Docsify, run `python3 -m http.server --directory docs 8000` and open `http://localhost:8000/`. The Markdown pages also work on GitHub.

[MIT licence](LICENSE) · [References and provenance](docs/provenance.md)

## Logo
The official logo is the vector sailing ship in `assets/logo.itauba-vector.svg`, with a dark-background variant. The CC0 artwork was inspired by a public-domain illustration from *Album du Jeune Voyageur … Illustré par L. Lassalle* (Paris, 1853), digitised by the British Library, scanned page 18. [Source image](https://www.flickr.com/photos/britishlibrary/11233517033/in/album-72157639804990613) · [Provenance](docs/provenance.md#logo)
