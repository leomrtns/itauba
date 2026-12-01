# Bayesian fitting and factorisation

Itauba implements posterior sampling, rather than MAP optimisation. The same
Gibbs sampler handles fixed-reference fitting, free non-negative factorisation
and a prefix of fixed reference signals. Observations are ordinary rows of a
matrix; there is no image object or spatial assumption.

## Model and parameters

For an observation-by-variable matrix `X` with dimensions `n*p`, contributions
`A` have dimensions `n*k` and component signals `S` have dimensions `k*p`:

\[
X_{ij}=\sum_{r=1}^{k}A_{ir}S_{rj}+B_{ij}+\epsilon_{ij},\qquad
\epsilon_{ij}\mathrel{\overset{\mathrm{iid}}\sim}N(0,v).
\]

The likelihood uses one shared noise variance `v`, and assumes independent,
homoscedastic Gaussian errors. Inputs may be signed. Both factors are
non-negative, whereas the optional baseline is signed. The priors are

\[
A_{ir}\sim\operatorname{Exp}(\alpha),\quad
S_{rj}\sim\operatorname{Exp}(\eta)\quad\text{for free signals},\qquad
v\sim\operatorname{IG}(a_0,b_0).
\]

`rate_a` is the exponential **rate** \(\alpha>0\), and `rate_s` is the rate
\(\eta>0\); their prior means are their inverse rates. Fixed signal values have
no sampling update or exponential density contribution. The inverse-gamma
density is

\[
p(v)=\frac{b_0^{a_0}}{\Gamma(a_0)}v^{-a_0-1}\exp(-b_0/v),\quad v>0.
\]

`noise_shape` and `noise_scale` specify \(a_0,b_0>0\). A positive
`fixed_variance` instead conditions on that known variance. Zero requests the
inverse-gamma update. All these priors are proper. Their numerical values depend
on the units and scaling of the data and supplied signals: default values are
convenient starting values, not automatically suitable scientific priors.

When `baseline_lambda` is positive, each observation has an independent prior

\[
B_i\sim N(0,Q^{-1}),\qquad
Q=\lambda D_2^\mathsf{T}D_2+\rho I,\quad \lambda>0,\ \rho>0.
\]

Here \((D_2b)_j=b_j-2b_{j+1}+b_{j+2}\) uses **channel indices**, including for
unevenly sampled physical axes. For fewer than three variables, `D2` has no
rows. `baseline_ridge` is \(\rho\) in inverse squared signal units. The ridge
term gives the constant and linear null space a proper prior and also shrinks
the remaining directions. It is required and cannot be set to zero when the
baseline is enabled. It is a scientific prior parameter, not an undocumented
solver jitter. To represent smoothness per unit of time or wavelength on an
uneven axis requires a different precision matrix, which this release does not
implement. Setting `baseline_lambda=0` disables the baseline entirely.

The baseline prior is independent of `v`. Its penalty is consequently absent
from the inverse-gamma noise update. The zero prior mean and ridge also influence
how slowly varying signal contributions are distinguished from background;
smoothness alone does not identify the decomposition.

There is no sum-to-one closure in this Bayesian model. Amplitudes can represent
arbitrary signal intensities. A simplex prior and an inference kernel that
respects closure would constitute a different model.

## Conditional distributions

Let \(R=X-AS-B\) be the current residual. To update one contribution, add its
old effect back and define

\[
h=\sum_j S_{rj}^{2},\qquad
g=\sum_j S_{rj}(R_{ij}+A_{ir}S_{rj}).
\]

Completing the square in the Gaussian likelihood times the exponential prior
gives

\[
A_{ir}\mid\cdot\sim
N\left(\frac{g-v\alpha}{h},\frac{v}{h}\right)\ \text{truncated to }[0,\infty).
\]

When `h=0`, the likelihood is constant in this parameter, and the update draws
directly from its exponential prior. A free signal ordinate has the analogous
conditional, with sums over observations, \(A_{ir}\) as the predictor and
\(\eta\) as the exponential rate. The implementation updates the residual after
every scalar factor draw and rebuilds it each sweep to limit accumulated
round-off.

For a baseline, set \(y_i=X_i-(AS)_i\). Completing the multivariate square gives

\[
P=Q+v^{-1}I,\qquad
B_i\mid\cdot\sim N(P^{-1}v^{-1}y_i,P^{-1}).
\]

`P` is pentadiagonal. Itauba forms its bandwidth-two Cholesky factor
\(P=LL^\mathsf{T}\) in linear time and storage, then draws
\(P^{-1}v^{-1}y_i+L^{-\mathsf{T}}z\), with independent standard normal
ordinates in `z`. This is an exact Gaussian conditional draw up to floating
point arithmetic, rather than a baseline MAP update. The factorisation is reused
across observations in that sweep.

Finally,

\[
v\mid\cdot\sim\operatorname{IG}\left(a_0+np/2,
 b_0+\tfrac12\lVert X-AS-B\rVert_F^2\right).
\]

The sampler uses a unit-scale gamma draw \(G\) and returns the updated
inverse-gamma scale divided by \(G\). Normal draws use Box–Muller; gamma draws
use the Marsaglia–Tsang rejection construction with the shape-augmentation
identity below shape one. Positive-tail truncated normal draws use exponential
rejection sampling following Robert (1995); ordinary normal rejection suffices
when the untruncated mean is non-negative. Rejection loops have finite guards;
failure propagates as `ITA_NUMERIC`, with no partial result returned.

The fixed scan order is `A`, free `S`, joint `B` per observation, then `v`.
All updates target conditional posterior distributions. A small residual is
neither a stopping condition nor evidence of MCMC convergence.

## Calling the sampler

```c
#include <itauba.h>

/* x is n*p; references is k*p, both row-major. */
ita_bayes_options options = ita_bayes_options_default();
options.seed = 42;
options.chains = 4;
options.warmup = 2000;
options.samples = 4000;
options.thin = 1;
options.rate_a = 0.5;
options.noise_shape = 3;
options.noise_scale = 0.02;
options.baseline_lambda = 100;
options.baseline_ridge = 0.01;
ita_bayes_result *posterior = NULL;
ita_status status = ita_bayes_fit(x, n, p, k, references, k, NULL,
                                 &options, &posterior);
/* Check status before using posterior. */
ita_bayes_result_free(posterior);
```

`fixed_count=k` fits only contributions, baseline and variance. For free
factorisation, use `references=NULL, fixed_count=0`; optionally pass a full
`k*p` `initial_s`. For partially fixed signals, provide `fixed_count*p`
references; these occupy the first signal rows, and all remaining rows are free.
The supplied fixed values remain exactly unchanged in every retained draw.
Inputs are copied. An optional initial signal matrix sets the free rows at the
start of each chain; `A` is freshly initialised from its prior. Without an
initial matrix, the free signals are also drawn from their priors. Distinct
initial factor matrices per chain would require separate sampler calls.

The default options are warm-up 1000, retained draws 1000, thinning one, four
chains, seed one, exponential rates one, inverse-gamma shape two and scale one,
sampled noise variance, and no baseline. Each chain executes exactly
`warmup+samples*thin` sweeps. The first draw is retained after `thin` post-warm-up
sweeps. Thinning is explicit, although retaining every draw is generally more
efficient for uncertainty estimation. There is no adaptive early termination.

Chains run serially with separately initialised local PRNG states. Their seeds
are derived from master-generator outputs, rather than adjacent additive
generator states. The same seed, input and build reproduce the same draws.
These are pseudorandom streams, not a mathematical guarantee of independence;
there is no hidden process-global mutable random state.

`ITA_OK` means that all requested draws were generated. It makes no convergence
claim. Invalid hyperparameters return `ITA_INVALID`, allocation-size overflow
returns `ITA_OVERFLOW`, allocation failures return `ITA_ALLOC`, and non-finite
arithmetic or failed random rejection guards return `ITA_NUMERIC`. The output
pointer is `NULL` on error. Results own all arrays and are destroyed with
`ita_bayes_result_free`, including across a shared-library boundary.

For `d=chain*samples+sample`, the result contains

| Array | Offset within draw `d` | Dimensions per draw |
|---|---|---|
| `a` | `d*n*k+i*k+r` | observations by components |
| `s` | `d*k*p+r*p+j` | components by variables |
| `baseline` | `d*n*p+i*p+j` | observations by variables; `NULL` if disabled |
| `noise_variance` | `d` | one shared variance |

All retained draws are available. Storage is
`chains*samples*(n*k+k*p+1)` doubles, plus `chains*samples*n*p` if baselines are
enabled. Working storage is proportional to `n*k+k*p+n*p+p`. Sampling is intended
for modest matrices and draw counts; streaming draw callbacks are future work.

## Diagnostics and uncertainty

Extract a scalar parameter into a contiguous array of dimensions
`chains*samples` and call `ita_bayes_diagnose`. It returns the mean, standard
deviation, ordinary split \(\widehat R\), an approximate effective sample size
(ESS), and Monte Carlo standard error. It requires at least two original chains
and four retained draws per chain. Odd-length chains discard their middle draw
when split; the returned summaries refer to the used split samples.

With half-chain length `l`, let `W` be the average within-half sample variance
and `B` be `l` times the sample variance of the half-chain means. Then
\(\widehat V=(l-1)W/l+B/l\) and
\(\widehat R=\sqrt{\widehat V/W}\). ESS uses pooled autocovariances and an
initial-positive, monotonised sequence of adjacent autocorrelation pairs. The
integrated autocorrelation time is bounded below by one, so reported ESS cannot
exceed the number of used draws. The implementation examines up to 1023 lags
to keep diagnostic work bounded; longer correlations can lead to optimistic
ESS. Monte Carlo error is \(\sqrt{\widehat V/\mathrm{ESS}}\).

These diagnostics are not rank-normalised or folded; heavy tails, multimodality
and poorly explored tails can defeat them. A constant sequence has no estimable
within-chain variance and returns `ITA_NUMERIC` with undefined Rhat and ESS.
Do not diagnose fixed reference entries. Inspect trace plots, multiple dispersed
starts, scientifically relevant derived quantities, sensitivity to longer runs,
and priors. Use external rank-normalised Rhat, bulk/tail ESS and richer
diagnostics when available. A low Rhat does not establish that all posterior
modes were explored.

Posterior prediction can use each retained `A*S+B` draw and a fresh
`N(0,noise_variance)` error per predicted measurement. Quantiles of a contribution,
reconstruction or scientifically specified contrast propagate uncertainty
without replacing the draw distribution by one point estimate. Intervals depend
on the likelihood, reference values and priors. This release treats supplied
references as exact and cannot represent calibration uncertainty.

An exponential prior is continuous. Its posterior probability of **exactly**
zero is zero, so the frequency of draws near zero is not an inclusion
probability. Instead choose a scientifically meaningful positive threshold
`delta` and estimate `Pr(A_ir < delta | X)` from draws, with Monte Carlo error.
An actual absence probability requires an explicit point-mass inclusion model.

## Identifiability and interpretation

For free factors, multiplication of one contribution column by a positive
constant and division of its signal row by that constant preserve the
likelihood. The exponential priors change under this transformation, so they
affect the posterior allocation of scale. Exchangeable free component labels
also give permutation modes. More general non-unique factorizations can persist
under non-negativity, and a smooth signal may compete with the baseline. Exact
references anchor their own component labels and scale; they do not guarantee
separation from similar free signals.

Itauba returns raw draws and does not automatically average free component
signals. Averaging unmatched labels or drifting scales can conceal distinct
solutions. Prefer label/scale invariant quantities such as `AS`, predictive
signals and their contrasts. If component-wise summaries are needed, use
scientific anchors or explicitly align each draw to a reference solution, move
the matching contribution columns with signal rows, and document the chosen
alignment. Unit-normalising signals with compensating contribution scaling
defines derived parameters; it does not leave the prior on the original factors
unchanged. Report ambiguities when a reliable alignment is unavailable.

This original non-negative model excludes closure, uncertain references, acquisition hierarchy,
heteroscedastic or robust noise, automatic relevance determination, missing data
and temporal dependence across observation rows. Priors over baseline channels
do not create a temporal model over rows. These are extensions, not properties
of this sampler. A separate [extended reference model](bayesian-extensions.md)
now implements uncertain signed Gaussian references, acquisition hierarchy and
Student-t errors. [Kalman inference](kalman.md) supplies signed linear Gaussian
state dynamics. [Posterior smoothing](bayesian-smoothing.md) and
[draw propagation](uncertainty.md) provide other uncertainty calculations;
these do not silently change the non-negative model defined here.

## Independent validation

`tests/test_bayes.c` tests fixed-reference scalar posteriors against analytic
truncated normal means and variances, including a strongly negative observation.
A zero-reference model isolates the analytic inverse-gamma variance posterior.
A zero-reference baseline model tests Gaussian means and variances in constant
and curvature eigendirections of the known posterior precision. A scalar free
factor model is compared with independent two-dimensional Gauss–Legendre
quadrature of its joint posterior, not only a reconstruction residual.
The tests also cover reproducible chains, exact preservation of partially fixed
references, schedule controls, invalid hyperparameters and constant diagnostics.

## References

The Gaussian/exponential factor model follows the mathematical approach of
Schmidt, Winther and Hansen (2009), *Bayesian non-negative matrix factorization*,
in *Independent Component Analysis and Signal Separation*, pp. 540–547,
[DOI:10.1007/978-3-642-00599-2_68](https://doi.org/10.1007/978-3-642-00599-2_68).
Itauba's independent baseline prior and explicit ridge are the model specified
above, not a claim to reproduce all variants in that paper.

Robert, C. P. (1995), *Simulation of truncated normal variables*, Statistics and
Computing **5**, 121–125,
[DOI:10.1007/BF00143942](https://doi.org/10.1007/BF00143942), describes efficient
tail simulation. Marsaglia, G. and Tsang, W. W. (2000), *A simple method for
generating gamma variables*, ACM Transactions on Mathematical Software **26**,
363–372, [DOI:10.1145/358407.358414](https://doi.org/10.1145/358407.358414),
provides the gamma construction. These are mathematical references; no source
code was copied from them.

For modern convergence diagnostics, see Vehtari et al. (2021), *Rank-normalization,
folding, and localization: an improved R-hat for assessing convergence of MCMC*,
Bayesian Analysis **16**, 667–718,
[DOI:10.1214/20-BA1221](https://doi.org/10.1214/20-BA1221). Its rank-normalised
and folded diagnostics are recommended external checks and are not implemented
by Itauba's simpler routine.
