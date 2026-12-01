# Propagating uncertainty through numerical calculations

Itauba supports two distinct uses of uncertainty. A model can replace a point
optimisation with posterior inference, returning draws of its parameters. A later
calculation can then transform every draw, preserving dependence between its
inputs. The latter is a push-forward of the supplied distribution; it does not
fit an additional Bayesian model automatically.

`ita_bayes_fit` already provides a posterior alternative to MCR-ALS: it samples
contributions, free or fixed component signals, an optional baseline and noise.
Its exponential priors and Gaussian likelihood specify a different target from
plain least squares. [The model guide](bayesian.md) derives the updates.
[Extended models](bayesian-extensions.md) add reference uncertainty, acquisition
hierarchy and robust errors. [Bayesian smoothing](bayesian-smoothing.md) provides
Gaussian and asymmetric baseline posterior models. [Kalman filtering](kalman.md)
provides exact conditional Gaussian inference for ordered signals with specified
state transitions, including correlated posterior trajectories.

## Transform complete draws

`ita_draw_propagate` accepts a contiguous `[draw][row][variable]` array and a
callback. It calls the callback once per complete matrix and returns a
`draws*output_size` matrix. The callback may use any deterministic Itauba routine
or the caller's own calculation. Inputs are borrowed and read-only; the output
vector is caller-owned storage supplied by the propagation routine. Context is
an explicit caller pointer, so no global state is needed.

For example, integrate a band in each posterior component signal, calculate a
ratio, reconstruct a matrix, or fit references repeatedly for independently
drawn calibration scenarios. Complete draws preserve correlations between
variables and factors. Combining independently sampled marginal quantiles into
a synthetic matrix generally loses those correlations and is not equivalent.

A callback error, iteration limit or non-finite result aborts the whole call
with a null output. No draws are silently removed. Decide explicitly whether to
increase solver bounds, change an unsuitable model or investigate a problematic
draw. Callbacks execute serially and must not retain transient pointers. Input
sizes, output sizes and allocation products are checked.

[`examples/bayes_uncertainty.c`](../examples/bayes_uncertainty.c) compares the
joint posterior contributions with the output of NNLS applied to the original
data minus each posterior baseline. These have deliberately different labels.
The latter answers how a conditional optimiser varies under those baselines;
it is not the joint posterior distribution of the contributions. When the
contributions themselves are the target, use their joint posterior draws.
Sequentially reusing data can also double-count information if the upstream and
downstream probability models are not specified consistently. A callback is a
computational mechanism, not a justification for that modelling choice.

## Intervals and meaningful thresholds

`ita_draw_summarise` operates on a `draws*variables` matrix. For each variable it
returns the mean, sample standard deviation, linearly interpolated lower,
median and upper quantiles, and optionally the fraction exceeding a supplied
positive scientific threshold. Thresholds can differ by variable. The function
also accepts zero or negative thresholds for signed derived quantities.

The standard deviation uses denominator `draws-1`; it describes spread, not Monte
Carlo standard error. `Pr(value > threshold)` is an empirical estimate under the
draw-generating law. For posterior draws it is conditional on the likelihood and
priors. For bootstrap draws it is a bootstrap frequency. Neither becomes a
probability of exact absence under continuous priors. The helper accepts at
least two finite draws and does not diagnose mixing. Inspect chain diagnostics
and sensitivity before pooling chains. Component summaries of free
factorisations require identification or a justified alignment convention;
this helper does not align factors.

## N-FINDR and uncertain observed components

`ita_extract_ensemble` applies N-FINDR, ATGP or PPI to every draw of a matrix
with the same row identities and dimensions. It retains the selected original
row indices, selected values and solver reports per draw, and returns each
row's selection frequency. A row can be selected at most once per draw; the
frequencies sum to the requested component count up to round-off.

For posterior draws of a latent signal matrix, this propagates that model's
uncertainty through the extraction functional. For independently specified
measurement perturbations it measures sensitivity to that perturbation law.
It is not an intrinsic Bayesian N-FINDR posterior: N-FINDR supplies an extremal
geometry criterion, not a likelihood for pure sources. In particular, a high
selection frequency does not establish physical purity. A bootstrap of rows
also changes row identity; the caller must map indices back to original
observations before interpreting such frequencies. This helper does not do an
implicit bootstrap.

The same extraction seed and starts are used for each input draw. This limits
additional variation from optimiser randomisation. Repeat with other seeds and
more starts to assess local-search sensitivity separately. Results are in
algorithm selection order and have no cross-draw component alignment. Any
unsuccessful solve aborts; unconverged selections are not averaged silently.
VCA and variable-cardinality FIPPI can be propagated with a caller callback and
an explicitly chosen fixed-size summary rather than this fixed-count helper.

## Initialisation and model complexity

VCA, N-FINDR or ATGP can supply observed candidate signals. MCR can refine them;
`ita_bayes_fit` accepts the resulting `k*p` initial signal matrix for free rows.
Compare independent starts. Initialisation changes exploration efficiency, not
the posterior definition, and local optimisation can miss other explanations.

The available posterior models condition on a specified component count and
hyperparameters. Automatic relevance determination, discrete inclusion models,
Dirichlet closure and a posterior over component number remain unimplemented.
ARD MAP pruning would be an optimisation extension, not a substitute for
posterior model probabilities. The signed Gaussian reference hierarchy is
explicitly different from the non-negative exponential factor model. Kalman
trajectories condition on known transition/noise matrices and allow signed
states; they do not add non-negative temporal constraints to the NMF sampler.

These boundaries are part of the scientific contract. A small residual, a
narrow interval or a frequently selected extreme observation does not resolve
factor scale, permutation or broader non-uniqueness.
