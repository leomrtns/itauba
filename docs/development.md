# Maintaining the C interface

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
function boundaries; the optional `.clang-format` records this layout.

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
