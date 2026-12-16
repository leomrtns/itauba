# Uncertain references, acquisitions and robust errors
Use `ita_bayes_extended_fit` when you have measured reference spectra and want to carry their uncertainty through an unmixing fit. The model estimates non-negative contributions and allows signed reference spectra. It can share information across acquisitions and use Student-t errors for outlying measurements.

## API and posterior propagation
Pass `x` as a row-major `n*p` matrix and `reference_mean` as `k*p` measured reference values. For several acquisitions, give each row a group label between zero and `groups-1`. For one acquisition, the group labels may be null.

```c
#include <itauba/bayes.h>

ita_bayes_extended_options options = ita_bayes_extended_options_default();
options.reference_variance = 0.01;
options.group_variance = 0.0025;
options.student_df = 4;

ita_bayes_extended_result *posterior = NULL;
ita_status status = ita_bayes_extended_fit(x, n, p, k, acquisition, groups,
                                           measured_signals, 0, NULL, &options, &posterior);
ita_matrix *replicates = NULL;
if (status == ITA_OK)
  status = ita_bayes_extended_predict(posterior, 1, 99, &replicates);
ita_matrix_free(replicates);
ita_bayes_extended_result_free(posterior);
```

Set `group_variance=0` for one shared spectrum per component across acquisitions, or `reference_variance=0` to fix the shared reference to its measured value. `fixed_count` holds the first reference spectra fixed across every group. Defaults use reference variance `.01`, complete pooling and Gaussian errors. Check mixing before interpreting the retained draws. [Sampling schedule and diagnostics](bayesian.md#diagnostics-and-uncertainty)

Every array has a contiguous block per draw in chain then sample order.

| Array | Entries per draw |
| --- | --- |
| `a` | `n*k` contributions, in observation order. |
| `group_signals` | `groups*k*p` spectra, grouped by acquisition. |
| `global_signals` | `k*p` shared reference means. |
| `baseline` | `n*p` baseline entries when enabled. |
| `noise_variance` | One Gaussian variance or Student-t scale squared. |
| `precision` | `n*p` Student-t mixing precisions when enabled. |

`ita_bayes_extended_predict` reconstructs the observed design for every draw. It returns `chains*samples*n` rows with `p` columns. Set `add_noise=1` to simulate replicates at those rows. Student-t replicates use fresh mixing precisions, independently of the original measurement errors. The result describes the fitted acquisitions and observation rows.

## Model

Let `group_ids[i]` identify the acquisition of observation `i`, denoted $g_i$.
All acquisitions share a variable axis with `p` ordinates, and each has `k`
component signals:
$$
X_{ij}=\sum_r A_{ir}S_{g_i,rj}+B_{ij}+\epsilon_{ij}.
$$
Every group must contain at least one observation. Groups share information through the reference priors.
$$
A_{ir}\sim\operatorname{Exp}(\alpha),\qquad
M_{rj}\sim N(m_{rj},\tau_0^2),\qquad
S_{g,rj}\mid M_{rj}\sim N(M_{rj},\tau_g^2).
$$
The supplied `reference_mean[k*p]` is $m$, `reference_variance` is
$\tau_0^2$, and `group_variance` is $\tau_g^2$. The latter is a single
fixed variance shared by acquisitions and signal ordinates. Both are in squared signal units. The caller sets them using the calibration and acquisition information available.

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

With `student_df=0`, errors are $N(0,v)$. A positive fixed `student_df=nu`
uses
$$
\omega_{ij}\sim\operatorname{Gamma}(\nu/2,\operatorname{rate}=\nu/2),\qquad
\epsilon_{ij}\mid\omega_{ij},v\sim N(0,v/\omega_{ij}).
$$
Marginally errors have a Student-t distribution with $\nu$ degrees of freedom
and scale $\sqrt v$. Here the field named `noise_variance` stores **scale
squared**, not the marginal error variance. For $\nu>2$, the error variance
is $v\nu/(\nu-2)$; at smaller degrees of freedom it is infinite. The error
mean is undefined when $\nu\leq1$, so the noiseless reconstruction is then a
latent signal/location rather than a marginal predictive mean. Degrees of
freedom are supplied and are not inferred.

The model uses the same inverse-gamma noise prior and optional baseline prior as `ita_bayes_fit`. Enable the baseline with positive `sampler.baseline_lambda` and `sampler.baseline_ridge` to set its shrinkage. Use a positive `sampler.fixed_variance` to hold the noise scale squared fixed. [Noise and baseline priors](bayesian.md#model-and-parameters)

## Gibbs updates

Write $R=X-AS_g-B$. A contribution conditional adds its old effect back and
uses
$$
h=\sum_j\omega_{ij}S_{g_i,rj}^2,\qquad
q=\sum_j\omega_{ij}S_{g_i,rj}
  (R_{ij}+A_{ir}S_{g_i,rj}).
$$
The update is $N((q-v\alpha)/h,v/h)$, truncated at zero. When `h=0`, it
draws from the exponential prior. For Gaussian observations, all weights are
one. Known contributions bypass this update.

For positive `group_variance`, one acquisition signal ordinate has precision
and precision-weighted mean
$$
P_S=\tau_g^{-2}+v^{-1}\sum_{i:g_i=g}\omega_{ij}A_{ir}^2,
$$
$$
q_S=\tau_g^{-2}M_{rj}+v^{-1}\sum_{i:g_i=g}\omega_{ij}A_{ir}
 (R_{ij}+A_{ir}S_{g,rj}).
$$
It is drawn from $N(q_S/P_S,P_S^{-1})$. The global signal then has
$$
P_M=\tau_0^{-2}+G\tau_g^{-2},\qquad
q_M=\tau_0^{-2}m_{rj}+\tau_g^{-2}\sum_g S_{g,rj},
$$
and conditional $N(q_M/P_M,P_M^{-1})$. A zero reference variance keeps `M`
fixed instead. With complete pooling, `M` itself has the first conditional,
using prior mean `m`, variance $\tau_0^2$, and sums over **all** observations.
The code never treats the same calibration prior as an independent prior for
each acquisition.

Conditional on weights, the joint baseline draw uses
$$
P_i=Q+v^{-1}\operatorname{diag}(\omega_i),\qquad
q_i=v^{-1}\operatorname{diag}(\omega_i)(X_i-(AS_g)_i).
$$
It draws $N(P_i^{-1}q_i,P_i^{-1})$ with bandwidth-two Cholesky factors.
Robust weights vary between observations, so each row has its own factorisation.
No baseline point estimate is substituted into the other updates.

Student-t mixing precisions have exact conditionals
$$
\omega_{ij}\mid\cdot\sim\operatorname{Gamma}\left(
\frac{\nu+1}{2},\operatorname{rate}=\frac{\nu+R_{ij}^2/v}{2}\right).
$$
Large residuals tend to receive smaller precisions. Inspect weights alongside the residuals and the assumed signal model.

The scale update is
$$
v\mid\cdot\sim\operatorname{IG}\left(a_0+np/2,
 b_0+\tfrac12\sum_{ij}\omega_{ij}R_{ij}^2\right).
$$
Each sweep updates contributions, acquisition spectra, shared spectra, baselines, mixing precisions and then the noise scale. Fixed parameters skip their update.

## Interpretation
Measured reference means help label components. Overlapping signals and broad priors can still leave the factors uncertain. Check reconstructions and scientifically meaningful contrasts. For component-level summaries, inspect label and scale ambiguity before averaging the draws.

## Validation
The C tests compare uncertain-reference and acquisition posteriors with Gaussian calculations. They check the Student-t precision update against Gamma conditionals and a robust baseline against quadrature. Replicate tests verify that extreme training residuals do not change the law of fresh Student-t precisions. [Extended model tests](../tests/test_bayes_extended.c)

Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution. *Journal of the American Statistical Association* **84**, 881–896. [DOI](https://doi.org/10.1080/01621459.1989.10478852)
