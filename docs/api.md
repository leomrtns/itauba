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

## Error diagnostics
`ita_model_run` reports its final status through Curupixa's thread-local status handler. Register a callback on each calling thread. The callback receives the mapped Curupixa status and its source location. The call still returns an `ita_status` and any result the method retains. With no handler bound, diagnostics are quiet.

This example sends the normalisation outcome to stderr and restores the previous handler after the call.

```c
#include <stdio.h>
#include <curupixa/status.h>
#include <itauba/model.h>

static void
write_diagnostic(void *data, crpx_status status, const char *file, int line, const char *function)
{
  FILE *stream = data;
  fprintf(stream, "%s:%d %s: %s\n", file, line, function, crpx_status_string(status));
}

int
main(void)
{
  const double spectrum[] = {2, 3};
  ita_model_request request = ita_model_request_default(ITA_MODEL_NORMALISE);
  request.x = spectrum;
  request.rows = 1;
  request.cols = 2;
  request.options.normalise = ITA_NORM_SUM;

  crpx_status_handler previous = crpx_status_set_handler(write_diagnostic, stderr);
  ita_model_result *result = NULL;
  ita_status status = ita_model_run(&request, &result);
  crpx_status_set_handler(previous.callback, previous.user_data);

  ita_model_result_free(result);
  return status == ITA_OK ? 0 : 1;
}
```

The handler runs synchronously on the calling thread. Keep its user data alive until its binding is restored, and synchronise shared mutable data. A handler can call Itauba with separate mutable buffers. Curupixa suppresses diagnostics from those nested calls. Return normally from the callback.

Use the returned `ita_status` to interpret the result. Curupixa kernels can emit their own diagnostics, including during calls to specialised Itauba functions. The final notification comes from `ita_model_run`. Reporting success preserves the thread's previous error. Use `crpx_status_last_error()` to read it and `crpx_status_clear_error()` to clear it.

An application already using the Curupixa runtime can bind `crpx_logger_status_callback` with a live `crpx_global_t` as user data. The logger treats success as INFO, stops before convergence or objective increases as WARN, and other failures as ERROR. Restore the previous handler before releasing the context. [Curupixa runtime guide](https://github.com/leomrtns/curupixa/blob/main/docs/runtime-and-hashing.md#recoverable-errors-and-logging) · [Linking](dynamic-library.md#posix-c-compiler-and-pkg-config)

## Random state and draws
Seeded operations use explicit or per-call random state. Posterior arrays store chain and retained sample first, then the model dimensions. For example, a Bayesian amplitude at chain `c`, retained draw `d`, observation `i` and component `r` has index `((c*samples+d)*observations+i)*components+r`. Review the [Bayesian model guide](bayesian.md) for layout and diagnostics, and [uncertainty propagation](uncertainty.md) for callback contracts and draw summaries.
