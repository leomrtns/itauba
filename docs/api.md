# C arrays, ownership and errors
Use the [model API](models.md) to select an algorithm at runtime. Use the [function index](api-index.md) to find a specialised declaration and its full contract.

## Dimensions and coordinates
Pass a contiguous row-major array of `double` values. In a matrix with `p` columns, element `(i,j)` is `x[i*p+j]`. Rows hold observations. Columns hold variables or ordered channels. The factorisation convention is `X = A S + R`, with `X` and residual `R` of shape `n × p`, contributions `A` of shape `n × k` and one spectrum per row of `S` of shape `k × p`.

Physical axes are separate increasing arrays. Use a null axis only when the method permits it. For example, arPLS penalises second differences in channel indices, while a Savitzky–Golay derivative uses uniformly spaced physical coordinates. Samples and parameters must be finite except where a method specifies otherwise.

## Ownership
| Storage | Lifetime |
| --- | --- |
| Input arrays and options | Borrowed for the duration of the call. The caller owns them. |
| `ita_model_result` | Call `ita_model_result_free`. This also frees its payload, mask and reports. |
| Specialised result | Use the destructor named in its header, such as `ita_matrix_free` or `ita_unmix_result_free`. A standalone mask from `ita_despike` uses `ita_free`. |
| Output of an `_into` call | Caller-owned storage. It must meet the required capacity and be disjoint from input, unless the declaration says otherwise. |

The result owns its nested buffers. Keep it alive while using pointers into it. Destroying a null result is safe. Independent calls can run concurrently with separate mutable buffers and RNG state.

## Errors and stopping
Check `ita_status` after every call. `ita_status_string` describes the status. Allocation-returning APIs clear the output on failure unless their contract retains an iterate after `ITA_CONVERGENCE` or `ITA_INCREASE`. Destroy any returned result even if the solver reports a failure to converge. An `_into` buffer may contain partial work on error.

`ita_control` sets an iteration bound and optional absolute and relative tolerances. A zero tolerance disables its optional test. The meaning of each tolerance and of `ita_report.objective` depends on the solver. Check `ita_report.reason` and completed `iterations` alongside the status. For example, PCA reports a decomposition criterion and MCR reports a fitting objective. Their tolerance scales differ.

## Random state and draws
Seeded operations use explicit or per-call random state. Posterior arrays store chain and retained sample first, then the model dimensions. For example, a Bayesian amplitude at chain `c`, retained draw `d`, observation `i` and component `r` has index `((c*samples+d)*observations+i)*components+r`. Review the [Bayesian model guide](bayesian.md) for layout and diagnostics, and [uncertainty propagation](uncertainty.md) for callback contracts and draw summaries.
