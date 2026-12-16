# Maintaining Itauba
## Add or change a model
Use the existing task header when the model shares its inputs, result lifetime and error conventions. Keep the numerical implementation in its task source file. Expose the model through `ita_model_run` and the Python selector, and update the [model catalogue](models.md) with the options and result. Use a method guide for equations, scientific references and interpretation.

For each public function, keep the adjacent `\brief` contract complete enough to call it. Describe dimensions, accepted nulls, units, ownership, stopping and failure results. Use implementation comments for decisions such as scaling, pivoting and rollback. See the [C layout](c-style.md).

```sh
python3 tests/check_api_docs.py --write-index
python3 tools/module_map.py --write
python3 tools/format_c.py --check
```

The first two commands regenerate the [public function index](api-index.md) and the [source map](source-map.md). Run them without `--write-index` or `--write` to check the files. The [validation guide](validation.md) gives the numerical, allocation and installed-consumer test commands.

## Shared code and Python
Maintain QR, SVD and random primitives in Curupixa. Test both libraries when changing their shared contract. Keep status translations explicit.

Under `python/itauba/`, `_native.c` handles array conversion and buffer ownership, and `_signal.c`, `_analysis.c` and `_models.c` call the C public API. Copy inputs before releasing the GIL. Snapshot mutable sequences before invoking Python conversions and retain owners of capsules during native work. Keep Python docstrings, C contracts and [Python usage](python.md) in agreement. Verify both the installed wheel and an external consumer of its CMake prefix.
