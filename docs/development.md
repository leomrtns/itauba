# Maintaining the C interface

Both projects use the [shared C layout](c-style.md): 120 columns for code,
140 for block prose, compact short control flow, and comment closing delimiters
on the final content line. Run `tools/format_c.py` for the complete style;
clang-format alone does not preserve all compact forms. The return type remains
above function definitions.

The public interface has seven task headers; [architecture.md](architecture.md)
is the task-to-header map. Add an algorithm to its existing domain unless its
data/ownership contract actually introduces another domain. The four historical
extension includes are compatibility wrappers, not examples for more headers.

Each primary header begins with a Curupixa-style `\file`/`\brief` introduction
stating when to include it, what is already included, row/column meaning and the
related guide. Every public function has an adjacent `\brief` contract covering
dimensions, accepted nulls, coordinates/units, output ownership/destructor,
stopping/report semantics and failure retention. Option/result fields document
their shapes and interpretation. Put equations and scientific caveats in the
module guide, keeping the call contract understandable in the header itself.

C definitions also carry purpose/implementation comments. Private helpers state
their numerical role; complex kernels comment the reason for scaling, pivoting,
constraints, triangular sampling and rollback. Avoid comments that merely
translate an assignment into English. Use two-space indentation and visible
function boundaries; `.clang-format` and `tools/format_c.py` record this layout.

Keep source dependencies explicit through `internal.h`, never through a public
umbrella. Related APIs may share a task header yet live in separate objects to
avoid pulling unused decomposition or inference code into downstream static
programs. The library runtime must not depend on developer formatting, Python
validation or documentation tools.

`python3 tests/check_api_docs.py` checks that public prototypes have an adjacent
contract and every C function definition has a preceding explanatory comment.
It is a documentation-regression check, not a judgement that prose is correct;
review every contract against actual validation, failure and allocation paths.
Compile headers alone in C/C++, retain compatibility tests, run independent
numerical oracles and check object-level dependency tests after reorganising.

Run the documented numerical tests, installed consumers and sanitizers before
publishing changes. Do not convert an iteration limit to success, discard bad
draws to make a summary pass, or describe source rearrangement as an algorithmic
speed improvement. Record known limitations in the module guide and coverage.

## Shared kernels and Python bindings

Maintain general QR/SVD/random arithmetic in Curupixa's foundation, not in an
Itauba fallback copy. Keep the adapters' enum translation explicit and run both
projects' numerical tests when changing a shared kernel. Preserve the local RNG
state contract and document any intentional sequence change.

The CPython sources live in `python/itauba/`: `_native.c` owns conversion,
read-only buffers and interpreter-local state; `_signal.c`, `_analysis.c` and
`_models.c` adapt the existing C API. Each function needs an implementation
comment and each public Python method needs a docstring explaining dimensions,
options, returned ownership, failure retention and relevant scientific limits.
Keep the three Python references aligned with those docstrings.

Inputs must be copied before releasing the GIL. Snapshot mutable sequences
before invoking arbitrary Python numerical conversions, retain capsule owners
across GIL release, and clean up both C and Python objects on every failure.
Do not introduce process-global Python objects or call Python without the GIL.

Run `python -m unittest discover -s tests -p 'test_python*.py'` against an
installed wheel, not only a build-tree extension. These tests include analytic
posterior checks and storage/exception contracts. Also test the wheel's CMake
prefix with an external C consumer, plus C-only builds, reduced Bayesian builds
and shared-library installation. C destructors and `_into` variants remain C
interfaces; Python exposes owned arrays and garbage-collected results.
