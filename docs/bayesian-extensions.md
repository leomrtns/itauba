# Reference uncertainty, acquisition hierarchy and robust observations

`ita_bayes_extended_fit` implements a separate Bayesian model for calibrated
reference signals, multiple acquisitions and outliers. It supports uncertain
references, an optional acquisition hierarchy, an optional Student-t likelihood,
and the same proper smooth signed baseline prior as the original Gibbs sampler.
All parameters are sampled jointly. The original `ita_bayes_fit` remains the
model with exponential priors on both non-negative factors.

The distinction between these models matters. The extension uses **signed
Gaussian reference signals** and non-negative contributions. Signed references
can be appropriate after baseline correction or for reference uncertainty
small relative to a positive signal. They are not an implementation of
non-negative hierarchical Gaussian signals. Truncating a Gaussian conditional
while keeping an unchanged conjugate update for its inferred mean would omit a
mean-dependent normalising constant and target the wrong posterior. Itauba does
not make that substitution. If strict signal non-negativity is necessary, use
the exponential model or develop a separately validated positive hierarchical
model.

## Model

Let `group_ids[i]` identify the acquisition of observation `i`, denoted \(g_i\).
All acquisitions share a variable axis with `p` ordinates, and each has `k`
component signals:

\[
X_{ij}=\sum_r A_{ir}S_{g_i,rj}+B_{ij}+\epsilon_{ij}.
\]

The groups are dataset labels, not image coordinates. Every group must contain
at least one observation. The model imposes no temporal or spatial relationship
between observation rows. It pools information through its reference hierarchy:

\[
A_{ir}\sim\operatorname{Exp}(\alpha),\qquad
M_{rj}\sim N(m_{rj},\tau_0^2),\qquad
S_{g,rj}\mid M_{rj}\sim N(M_{rj},\tau_g^2).
\]

The supplied `reference_mean[k*p]` is \(m\), `reference_variance` is
\(\tau_0^2\), and `group_variance` is \(\tau_g^2\). The latter is a single
fixed variance shared by acquisitions and signal ordinates. These are variances,
not standard deviations, and have squared signal units. They specify calibration
and acquisition uncertainty; Itauba does not estimate them from unprovided
calibration replicates. Correlated calibration errors, heteroscedastic signal
priors and inferred variance hyperparameters are future model extensions.

Zero variances denote exact restrictions:

- `reference_variance=0` fixes the shared reference `M=m`.
- `group_variance=0` uses complete pooling `S_g=M` for every acquisition. The
  common signal receives one prior and all observations contribute to its
  likelihood, irrespective of group labels.
- The first `fixed_count` rows are exactly `S_g=M=m` for every group regardless
  of these variance settings. This supports fixed anchors alongside uncertain
  reference components.

An optional `fixed_a[n*k]` holds all contributions exactly fixed, for calibrated
experiments and conditional inference. Otherwise contributions are sampled with
the exponential rate `sampler.rate_a`. The nested `sampler.rate_s` is unused:
this model's signals have the Gaussian priors above. Fixed contributions must
be non-negative. Supplied reference values may have either sign.

With `student_df=0`, errors are \(N(0,v)\). A positive fixed `student_df=nu`
uses

\[
\omega_{ij}\sim\operatorname{Gamma}(\nu/2,\operatorname{rate}=\nu/2),\qquad
\epsilon_{ij}\mid\omega_{ij},v\sim N(0,v/\omega_{ij}).
\]

Marginally errors have a Student-t distribution with \(\nu\) degrees of freedom
and scale \(\sqrt v\). Here the field named `noise_variance` stores **scale
squared**, not the marginal error variance. For \(\nu>2\), the error variance
is \(v\nu/(\nu-2)\); at smaller degrees of freedom it is infinite. The error
mean is undefined when \(\nu\leq1\), so the noiseless reconstruction is then a
latent signal/location rather than a marginal predictive mean. Degrees of
freedom are supplied and are not inferred.

The shared scale-squared prior is the same proper
\(\operatorname{IG}(a_0,b_0)\) as in [the original Bayesian model](bayesian.md).
A positive `sampler.fixed_variance` instead fixes `v`. The baseline prior is
independent of `v`:

\[
B_i\sim N(0,Q^{-1}),\qquad
Q=\lambda D_2^\mathsf{T}D_2+\rho I,\quad\lambda,\rho>0.
\]

It is enabled by positive `sampler.baseline_lambda`, requires strictly positive
`sampler.baseline_ridge`, and uses channel-index second differences. The ridge
anchors constant and linear null directions. It is a model parameter, not a
hidden numerical regulariser. Its limitations for uneven physical coordinates
and separation of baseline from smooth signals remain those of the original
sampler. There is no closure constraint in either Bayesian model.

## Gibbs updates

Write \(R=X-AS_g-B\). A contribution conditional adds its old effect back and
uses

\[
h=\sum_j\omega_{ij}S_{g_i,rj}^2,\qquad
q=\sum_j\omega_{ij}S_{g_i,rj}
  (R_{ij}+A_{ir}S_{g_i,rj}).
\]

The update is \(N((q-v\alpha)/h,v/h)\), truncated at zero. When `h=0`, it
draws from the exponential prior. For Gaussian observations, all weights are
one. Known contributions bypass this update.

For positive `group_variance`, one acquisition signal ordinate has precision
and precision-weighted mean

\[
P_S=\tau_g^{-2}+v^{-1}\sum_{i:g_i=g}\omega_{ij}A_{ir}^2,
\]
\[
q_S=\tau_g^{-2}M_{rj}+v^{-1}\sum_{i:g_i=g}\omega_{ij}A_{ir}
 (R_{ij}+A_{ir}S_{g,rj}).
\]

It is drawn from \(N(q_S/P_S,P_S^{-1})\). The global signal then has

\[
P_M=\tau_0^{-2}+G\tau_g^{-2},\qquad
q_M=\tau_0^{-2}m_{rj}+\tau_g^{-2}\sum_g S_{g,rj},
\]

and conditional \(N(q_M/P_M,P_M^{-1})\). A zero reference variance keeps `M`
fixed instead. With complete pooling, `M` itself has the first conditional,
using prior mean `m`, variance \(\tau_0^2\), and sums over **all** observations.
The code never treats the same calibration prior as an independent prior for
each acquisition.

Conditional on weights, the joint baseline draw uses

\[
P_i=Q+v^{-1}\operatorname{diag}(\omega_i),\qquad
q_i=v^{-1}\operatorname{diag}(\omega_i)(X_i-(AS_g)_i).
\]

It draws \(N(P_i^{-1}q_i,P_i^{-1})\) with bandwidth-two Cholesky factors.
Robust weights vary between observations, so each row has its own factorisation.
No baseline point estimate is substituted into the other updates.

Student-t mixing precisions have exact conditionals

\[
\omega_{ij}\mid\cdot\sim\operatorname{Gamma}\left(
\frac{\nu+1}{2},\operatorname{rate}=\frac{\nu+R_{ij}^2/v}{2}\right).
\]

Large residuals tend to reduce their associated precision, limiting their
influence on contribution, signal and baseline updates. That does not certify
that any particular point is an experimental artefact. A poor model can also
produce large residuals. Inspect inferred weights alongside residuals and
scientific expectations.

The scale update is

\[
v\mid\cdot\sim\operatorname{IG}\left(a_0+np/2,
 b_0+\tfrac12\sum_{ij}\omega_{ij}R_{ij}^2\right).
\]

The baseline and reference priors are independent of `v`; no extra penalties
belong in this inverse-gamma scale. Fixed references and fixed contributions
are never updated. The scan order is contributions, acquisition signals, shared
signals, joint baselines, mixing precisions, noise scale. Residuals are updated
within each block and rebuilt every sweep.

## API and posterior propagation

```c
#include <itauba.h>

ita_bayes_extended_options options = ita_bayes_extended_options_default();
options.sampler.seed = 71;
options.sampler.chains = 4;
options.sampler.warmup = 2000;
options.sampler.samples = 4000;
options.reference_variance = 0.01;
options.group_variance = 0.0025;
options.student_df = 4;
ita_bayes_extended_result *posterior = NULL;
ita_status status = ita_bayes_extended_fit(x, n, p, k, acquisition, groups,
                                          measured_signals, 0, NULL,
                                          &options, &posterior);
/* Check status and mixing diagnostics before scientific interpretation. */
ita_matrix *replicates = NULL;
if (status == ITA_OK)
  status = ita_bayes_extended_predict(posterior, 1, 99, &replicates);
ita_matrix_free(replicates);
ita_bayes_extended_result_free(posterior);
```

Sampling defaults follow `ita_bayes_options_default`; extension defaults are
reference variance `.01`, complete pooling, and Gaussian errors. Each chain
executes exactly `warmup+samples*thin` sweeps, retains the first draw after `thin`
post-warm-up sweeps, and uses local pseudorandom state derived from the supplied
seed. This is a finite sampling schedule, not an optimisation convergence rule.
`ITA_OK` confirms completed sampling, not MCMC convergence. The original
`ita_bayes_diagnose` routine accepts extracted scalar chains from these outputs;
its limitations apply unchanged. Use trace plots, longer chains, dispersed
initial states and external rank-normalised diagnostics where appropriate.

For `d=chain*samples+sample`, result arrays have these layouts:

| Output | Per-draw layout |
|---|---|
| `a` | `[observation][component]`, `n*k` entries |
| `group_signals` | `[group][component][variable]`, `groups*k*p` entries |
| `global_signals` | `[component][variable]`, `k*p` entries |
| `baseline` | `[observation][variable]`, `n*p` entries, or `NULL` |
| `noise_variance` | one noise variance or Student-t scale squared |
| `precision` | `[observation][variable]` training mixing precisions, or `NULL` for Gaussian |

The result also owns a copy of `group_ids[n]`. Inputs remain read-only and
independently owned outputs are destroyed with
`ita_bayes_extended_result_free`. Size products are checked before allocation.
Invalid arguments, allocation failures, size overflow and non-finite numerical
updates return their corresponding error statuses with a null result. Draws
remain fully in memory. Storage grows linearly with retained draw count,
including potentially large arrays for baselines and robust precisions; streaming
draw interfaces are future work.

`ita_bayes_extended_predict(posterior, 0, seed, &out)` propagates **every** draw
through `A*S_g+B`. The result has `chains*samples*n` rows and `p` columns, in
`[chain][sample][observation][variable]` order. This preserves reference,
contribution, baseline and hierarchy uncertainty and their posterior
correlations. Computing the product of marginal posterior means would generally
not give the posterior mean reconstruction.

With `add_noise=1`, it adds a new observation error for each retained draw.
For Student-t errors it draws **fresh prior** Gamma mixing precisions, rather
than recycling the posterior precisions of the original measurements. These are
replicated measurements at the existing design: contributions, group membership
and baseline refer to the observed rows. Prediction for new observation rows or
unseen acquisitions needs priors and draws for their unknown factors and is not
provided by this helper. Posterior quantiles of replicated matrices support
predictive checks; quantiles of noiseless matrices represent latent signal
uncertainty conditional on this model.

## Interpretation and coverage

Measured reference means anchor component labels, but overlapping references,
weak calibration priors and broad group variation can still leave large
uncertainty. Unknown contributions and signals retain scale confounding and
broader factorisation ambiguities; priors influence how scale is distributed.
Signed signals can also cancel. Inspect reconstructed signals and
scientifically meaningful contrasts; do not average interchangeable components
without a stated alignment. Exact fixed anchors can help but do not establish
identification of every free component. Calibration uncertainty does not include
unmodelled instrumental drift, registration or misspecified likelihoods.

| Suggested addition | Implemented scope | Remaining limitation |
|---|---|---|
| Uncertain references | Signed Gaussian priors around supplied measured means; jointly sampled with contributions | Scalar shared calibration variance; no arbitrary covariance or strictly positive hierarchy |
| Hierarchy across acquisitions | Gaussian acquisition signals around shared inferred signals; optional complete pooling | Fixed shared deviation variance; no inferred hierarchy hyperparameters or unseen-group prediction |
| Robust likelihood | Student-t observation errors via per-entry latent precisions | Fixed degrees of freedom, shared scale; no robust mixture labels or correlated noise |
| Uncertainty propagation | All raw joint draws and same-design reconstruction/replicate helper | Results depend on priors and likelihood; no new-row factor prediction |
| Automatic relevance determination | Not implemented | Requires a component-selection model and validation; low amplitudes under a continuous prior are not absence probabilities |

Temporal models are a separate API, where available; grouping alone imposes no
temporal dependence. The extension does not infer component count. Use a stated
positive threshold for scientifically negligible amplitudes; the exponential
prior has zero probability of exact absence. Comparing component counts or
adding ARD entails a separate choice of prior and inferential target. Closure
and point-mass inclusion are also distinct models.

## Validation

`tests/test_bayes_extended.c` compares uncertain-reference samples with exact
Gaussian posterior moments, and compares the full global/acquisition posterior
mean and covariance with an independently inverted Gaussian precision matrix.
It checks Student-t latent precision samples against their exact Gamma
conditionals. An outlier experiment verifies the change in inferred signal
relative to the Gaussian likelihood, while a robust baseline example is checked
against independent scalar quadrature. Signed fixed-reference amplitudes and
sampled noise are checked against their analytic posteriors.

Propagation tests verify exact draw-by-draw reconstructed signals, total
predictive variance for a Gaussian calibration problem, and the Student-t
replicate variance after an extreme original residual. The latter detects the
incorrect reuse of training mixing precisions for new replicate noise. Tests
also cover exact fixed prefixes across acquisitions, reproducibility,
read-only inputs, dimensions, invalid group labels, missing groups and invalid
hyperparameters. Normalisation constants and model definitions are part of this
validation, rather than inferring correctness from finite outputs alone.

The robust model is the standard Gaussian scale-mixture representation of the
Student-t distribution. See Lange, K. L., Little, R. J. A. and Taylor, J. M. G.
(1989), *Robust statistical modeling using the t distribution*, Journal of the
American Statistical Association **84**, 881–896,
[doi:10.1080/01621459.1989.10478852](https://doi.org/10.1080/01621459.1989.10478852).
All Gibbs conditionals above are derived from the stated densities. No external
sampler source was copied; new code is MIT licensed.
