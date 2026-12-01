# Python Bayesian and state-space interfaces

These functions are native CPython bindings to the C routines in
[`bayes.h`](../include/itauba/bayes.h) and
[`kalman.h`](../include/itauba/kalman.h). The likelihoods, derivations,
numerical restrictions and scientific interpretation in the model guides apply
equally to Python. This page specifies the additional Python contracts.

All inputs are borrowed Python objects and copied before numerical work starts.
Inputs may be numerical sequences or compatible buffers; NumPy is optional.
Numerical calculations release the GIL. Each returned tensor owns a copy and
exports its complete shape through the read-only buffer protocol. For example,
`numpy.asarray(result['a'])` exposes the retained factor draws without a second
copy. Arrays returned from separate calls do not share numerical storage.

In this guide, `n` is the observation count, `p` the variable count, `k` the
component count, `c` the number of chains and `s` the retained samples per chain.
The first two axes of every posterior tensor are `[chain, retained_sample]`.
An input vector is treated as one row. Schedules complete a finite number of
sweeps; success never means that MCMC convergence was established.

Model option dictionaries reject unknown names. Nonnegative integer counts and
seeds must be actual integer values. Seeds span the `uint64_t` range, including
zero. Omitted values use the C defaults; default-generating functions return
fresh dictionaries, including fresh nested dictionaries.

## Nonnegative factors and joint baseline

```python
itauba.bayes_options_default()
itauba.bayes_fit(x, components, references=None, initial_s=None, options=None)
```

`x` has shape `[n,p]`; `components=k` is positive. `references` has shape
`[fixed_count,p]`, with `fixed_count<=k`. These rows fix the initial prefix of
component signals throughout sampling. `initial_s`, if supplied, has shape
`[k,p]` and initialises the free rows; it does not replace fixed references.

The model uses a Gaussian likelihood, exponential nonnegative factor priors,
and either inverse-gamma noise variance or a specified variance. An optional
signed baseline has proper precision `baseline_lambda*D2.T@D2 + baseline_ridge*I`.
`D2` uses variable indices, including when measurements have physical coordinates.
See [the model and Gibbs updates](bayesian.md).

| Option | Meaning and default |
|---|---|
| `warmup` | Discarded sweeps per chain, 1000; zero allowed |
| `samples` | Positive retained draws per chain, 1000 |
| `thin` | Positive post-warm-up sweeps between retained draws, 1 |
| `chains` | Positive serial independent initialisations, 4 |
| `seed` | Local master seed, 1 |
| `rate_a`, `rate_s` | Positive exponential rates, both 1 |
| `noise_shape`, `noise_scale` | Positive inverse-gamma shape and scale, 2 and 1 |
| `fixed_variance` | Positive fixes noise variance; zero samples variance, default 0 |
| `baseline_lambda` | Positive enables the baseline, default 0 |
| `baseline_ridge` | Positive precision anchoring baseline null spaces, `1e-3` |

The result dictionary contains:

| Key | Shape or value |
|---|---|
| `a` | `[c,s,n,k]` nonnegative contributions |
| `s` | `[c,s,k,p]` nonnegative signals, including fixed rows |
| `baseline` | `[c,s,n,p]` signed draws, or `None` when disabled |
| `noise_variance` | `[c,s]` |
| `sweeps` | Complete sweeps per chain |

For example, known-reference uncertainty can be retained without estimating
component signals:

```python
posterior = itauba.bayes_fit(
    [[1.2, 0.8, 0.3]], 1,
    references=[[1.0, 0.5, 0.1]],
    options={"warmup": 1000, "samples": 2000, "chains": 4, "seed": 7},
)
# posterior['a'] contains all chain/sample draws for downstream propagation.
```

Model-conditional intervals depend on the likelihood and priors. Resolve scale,
permutation and broader factorisation ambiguities before averaging free signals.
The continuous nonnegative prior does not provide a probability of exact zero.
Use a scientifically meaningful positive threshold for exceedance probabilities.

## Scalar chain diagnostics

```python
itauba.bayes_diagnose(values)
```

`values` is one scalar's retained series with shape `[c,s]`, requiring `c>=2`
and `s>=4`. Return keys are `mean`, `standard_deviation`, `split_rhat`,
`effective_sample_size`, `monte_carlo_se` and `used_samples`. Odd chain lengths
discard the middle draw when splitting. Rhat is ordinary split Rhat, without
rank normalisation or folding. ESS uses a capped positive autocorrelation
sequence and can miss slow mixing. Monte Carlo error concerns estimation of the
posterior mean; it is not posterior uncertainty.

An unusable constant or unrepresentable series raises an Itauba numerical error
with available summaries attached as `exception.result`. Invalid input has no
usable partial diagnostic. See [diagnostic limitations](bayesian.md).

## Standalone baseline posteriors

```python
itauba.bayes_smooth_default()
itauba.bayes_smooth(x, axis=None, prior_mean=None, options=None)
```

`x` has shape `[n,p]` with `p>=3`. `prior_mean` has the same shape, or defaults
to zero. `axis[p]` is required and strictly increasing for the physical
natural-cubic-spline prior. It is ignored for the index-difference prior.

Options are `penalty` (`'index_second'` or `'cubic_spline'`), `lambda` (100),
`ridge` (`1e-3`), `variance` (1), `asymmetry` (0.5), and the same schedule keys
`warmup`, `samples`, `thin`, `chains`, `seed` with the defaults above. `lambda`
is nonnegative, `ridge` and `variance` are positive, and `0<asymmetry<1`.
The baseline precision is `lambda*K+ridge*I`, independently of likelihood scale.

Return `draws[c,s,n,p]` and integer `sweeps`. At `asymmetry=0.5`, the likelihood
is Gaussian and every retained draw is an independent joint Gaussian draw. For
other values it is a proper two-piece normal likelihood, `variance` is its
scale parameter rather than its error variance, and inference uses Gibbs
sampling. See [the derivation and prior units](bayesian-smoothing.md).

## Uncertain references, acquisitions and robust errors

```python
itauba.bayes_extended_options_default()
itauba.bayes_extended_fit(
    x, reference_mean, group_ids=None, groups=1, fixed_count=0,
    fixed_a=None, options=None,
)
itauba.bayes_extended_predict(posterior, add_noise=False, seed=1)
```

`reference_mean[k,p]` is required. Here shared and group signals have **signed
Gaussian** priors; the nonnegative factor model's signal prior does not apply.
Contributions remain nonnegative. `group_ids[n]` contains integer acquisition
labels in `[0,groups)`, with every group represented. It may be omitted for one
group. `fixed_count` fixes that prefix of component signals, and `fixed_a[n,k]`
optionally fixes contributions for calibration.

Options contain `sampler` (a nested dictionary of the nonnegative sampler
controls), `reference_variance` (0.01), `group_variance` (0) and `student_df`
(0). The sampler's `rate_s` is unused. Zero reference variance fixes shared
signals, zero group variance pools groups, and positive `student_df` enables
Student-t errors. These hyperparameters are supplied, not learned.

The result contains `a[c,s,n,k]`, `group_signals[c,s,groups,k,p]`,
`global_signals[c,s,k,p]`, `baseline[c,s,n,p]` or `None`,
`noise_variance[c,s]`, `precision[c,s,n,p]` or `None`, `group_ids`,
`student_df`, `sweeps`, and a private `_native` capsule. For Student-t errors,
`noise_variance` is scale squared; the marginal variance exists only for
`student_df>2` and then equals `scale_squared*df/(df-2)`.

Prediction accepts the original result dictionary and returns `[c,s,n,p]`.
Without noise it gives `A*S_group+B`. With noise it uses fresh Gaussian or
Student-t errors, rather than reusing training precision draws. It predicts
existing fitted rows; it does not infer contributions for new observations.
See [the model derivation](bayesian-extensions.md).

The `_native` capsule independently owns the original C posterior for prediction.
Public draw buffers are immutable copies. Replacing a public dictionary entry
does **not** change later predictions. Preserve the private key when predicting, and release the result
dictionary when finished. Python's reference counting frees the native posterior
automatically; no explicit C destructor is called from Python.

## Ordered Gaussian states

```python
itauba.kalman_filter(y, model, observed=None)
itauba.kalman_smooth(filter)
itauba.kalman_sample(filter, draws, seed=1)
```

Rows of `y[T,v]` are ordered steps, rather than independent observations. The
latent state dimension `d` is inferred from `initial_mean`. A `model` dictionary
contains:

| Key | One block's shape |
|---|---|
| `initial_mean` | `[d]` |
| `initial_covariance` | `[d,d]` |
| `observation` | `[v,d]` |
| `measurement_covariance` | `[v,v]` |
| `transition` | `[d,d]`, required when `T>1` |
| `process_covariance` | `[d,d]`, required when `T>1` |

Optional `states` must equal `d`. Optional `transition_stride`,
`observation_stride`, `process_stride` and `measurement_stride` are counts of
doubles between successive blocks. Zero reuses one block. Nonzero strides must
be at least one block's size. Supply all blocks in contiguous vectors or
rectangular matrices, including any stride padding. There are `T-1` transition
and process blocks, and `T` observation and measurement blocks. Initial and
process covariance may be positive semidefinite; measurement covariance must be
positive definite. States are signed Gaussians. No parameters are estimated.

`observed[T,v]` is an optional zero/one mask. Masked-out measurements are ignored,
including NaN measurements. All model arrays must remain finite.

Filter results contain `predicted_mean[T,d]`, `predicted_covariance[T,d,d]`,
`filtered_mean[T,d]`, `filtered_covariance[T,d,d]`, `innovation[T,v]`,
`innovation_covariance[T,v,v]`, integer tuple `observed_count`, scalar
`log_likelihood`, metadata `shape=(T,v,d)`, and a private `_native` capsule.
Missing innovation entries/pairs are NaN. Means predicted at step `t` condition
on observations through `t-1`; filtered means condition through `t`.

Smoothing accepts the original filter dictionary and returns `mean[T,d]`,
`covariance[T,d,d]` and `shape=(T,d)`, conditional on the whole sequence.
Sampling returns correlated full trajectories `[draw,T,d]`; it does not draw
independent states from marginal smoothing distributions. `draws` must be
positive and `seed` is local and reproducible.

The private filter capsule retains the original native result, so replacing
public mean/covariance entries does not alter smoothing or sampling. Preserve
the private key for those operations. Native retention is automatically released
with the capsule. All operations retain their own references while the GIL is
released, even if another Python thread removes the key.

Retaining a Kalman filter or extended posterior keeps both its native arrays and
the public Python copies in memory, approximately doubling their array payload.
This explicit separation makes ownership and subsequent operations independent
of public dictionary entries. Ordinary factor and baseline posterior wrappers
release native results after copying; only their Python arrays remain. For
large posterior runs, account for this storage when choosing retained samples.

See [the Kalman equations, singular-state handling and limitations](kalman.md).
