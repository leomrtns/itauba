# Bayesian fitting and factorisation
Use `ita_bayes_fit` to sample non-negative contributions and component spectra. You can supply exact reference spectra, estimate all spectra, or fix a prefix of them. The model also supports a signed baseline for each observation.

Use the [uncertain-reference model](bayesian-extensions.md) to account for calibration error, differences between acquisitions or Student-t observation errors. For baseline uncertainty from a single spectrum, see [posterior smoothing](bayesian-smoothing.md).

## Calling the sampler
Rows of `x` are observations and columns are variables. Let `n` be the number of rows, `p` the number of variables and `k` the number of components. Reference spectra use the same `p` variables in the same order.

| What to estimate | References and initial spectra |
| --- | --- |
| Contributions with known spectra | Pass `k*p` references and set `fixed_count=k`. |
| Contributions and spectra | Pass `NULL` references and set `fixed_count=0`. |
| Some unknown spectra | Put the `fixed_count` known spectra first. The remaining spectra are free. |

An optional `initial_s` has `k*p` entries and sets the starting values of the free spectra in each chain. Otherwise, the sampler starts those spectra from their prior. Fixed spectra stay unchanged in every draw.

```c
#include <itauba/bayes.h>

/* x has n*p entries, references has k*p. */
ita_bayes_options options = ita_bayes_options_default();
options.seed = 42;
options.baseline_lambda = 100;
options.baseline_ridge = 0.01;

ita_bayes_result *posterior = NULL;
ita_status status = ita_bayes_fit(x, n, p, k, references, k, NULL,
                                 &options, &posterior);
if (status == ITA_OK) {
  /* Read the draws here, then release them together. */
}
ita_bayes_result_free(posterior);
```

## Draws and sampling schedule
One sweep updates every unknown once. Defaults are four chains, 1,000 warm-up sweeps and 1,000 retained draws per chain. `thin=1` saves every sweep after warm-up. A larger `thin` saves every `thin`th sweep, so each chain runs `warmup + samples*thin` sweeps. The seed and input reproduce the draws on the same build.

`ITA_OK` confirms that the sampler generated the requested draws. Assess mixing before interpreting them. An error leaves the result pointer null. The result owns its arrays. For draw `d = chain*samples + sample`, each array contains one contiguous block.

| Array | Entries per draw |
| --- | --- |
| `a` | `n*k` contributions, in observation order. |
| `s` | `k*p` spectra, in component order. |
| `baseline` | `n*p` baseline ordinates, in observation order. The pointer is null when disabled. |
| `noise_variance` | One shared noise variance. |

## Model and parameters
The model uses independent Gaussian errors with one variance $v$. Contributions $A$ and free spectra $S$ have exponential priors. Each row can have a signed baseline $B$.
$$
X_{ij}=\sum_{r=1}^{k} A_{ir}S_{rj}+B_{ij}+\epsilon_{ij},\qquad
\epsilon_{ij}\sim N(0,v).
$$
Set `rate_a` and `rate_s` to the inverse prior means for $A$ and $S$. Both default to one. Contributions can sum to any value. The observed data can contain signed values.

The noise variance has an inverse-gamma prior with shape `noise_shape` and scale `noise_scale`. Its density is proportional to $v^{-a_0-1}\exp(-b_0/v)$ for $v>0$. The defaults are $a_0=2$ and $b_0=1$. A positive `fixed_variance` holds $v$ at that value. Choose priors in the units of your data.

Set `baseline_lambda` to a positive value to enable the baseline. `baseline_ridge` must then be strictly positive. It controls the prior on constant and linear backgrounds as well as curved ones.
$$
B_i\sim N(0,Q^{-1}),\qquad
Q=\lambda D_2^\mathsf{T}D_2+\rho I .
$$
$D_2$ takes second differences along channel indices. It has no rows when $p<3$. The prior uses the same index spacing even on an uneven physical axis. Its strength is independent of $v$.

## Conditional distributions
Let $R=X-AS-B$. For contribution $A_{ir}$, add its old effect back to the residual. With $h=\sum_j S_{rj}^2$ and $g=\sum_j S_{rj}(R_{ij}+A_{ir}S_{rj})$, the update is
$$
A_{ir}\mid\cdot\sim
N\!\left((g-v\alpha)/h,\ v/h\right)\ \text{truncated to }[0,\infty).
$$
Here $\alpha$ is `rate_a`. A free spectral ordinate uses the same calculation over observations, with contributions as predictors and `rate_s` as the rate. When $h=0$, draw from the exponential prior.

For one baseline row, use $y_i=X_i-(AS)_i$ and $P=Q+I/v$. Its conditional distribution is $N(P^{-1}y_i/v,P^{-1})$. Itauba factors the two lower bands of $P$ once per sweep and reuses them for all observations. Given the updated residual, the noise conditional is
$$
v\mid\cdot\sim\operatorname{IG}\!\left(a_0+np/2,\ b_0+\tfrac12\lVert X-AS-B\rVert_F^2\right).
$$
Each sweep updates $A$, free $S$, then $B$ and $v$ when enabled. Within a sweep, each update adjusts the residual before the next draw. Recomputing the residual at the start of each sweep limits round-off. A failed random draw returns `ITA_NUMERIC`. [Random sampling references](#references)

## Diagnostics and uncertainty
To diagnose one scalar, collect it into a `chains*samples` array and call `ita_bayes_diagnose`. Use at least two chains and four draws per chain. The function splits each chain and drops the middle draw for odd-length chains. It returns the mean, standard deviation, split $\widehat R$, effective sample size (ESS) and Monte Carlo standard error. A constant series returns `ITA_NUMERIC` with undefined diagnostics. Skip fixed reference entries.

Inspect traces from dispersed starts, run longer chains when needed and check quantities that matter to the intended analysis. Itauba computes ordinary split $\widehat R$. Its ESS uses a monotonised sequence of adjacent autocorrelation pairs and looks at up to 1,023 lags. Slowly mixing chains can have optimistic ESS estimates. Rank-normalised diagnostics are available in other statistical software. [Vehtari et al.](https://doi.org/10.1214/20-BA1221)

Use joint draws for summaries and predictions. For a replicate observation, compute $AS+B$ from one draw and add fresh Gaussian noise with that draw's variance. To estimate the probability of a negligible contribution, choose a positive threshold in signal units and count draws below it. The exponential prior has zero mass at exact absence. [Summarising draws](uncertainty.md)

## Identifiability and interpretation
Many combinations of $A$ and $S$ give the same reconstruction. Scaling a contribution column and inversely scaling its spectrum leaves $AS$ unchanged. Free components can also swap labels. Fixed references anchor their own scale and label. Similar spectra and slowly varying baselines can still be hard to distinguish.

Summarise $AS$, predictions or other quantities that survive these ambiguities. For component-level summaries, use fixed anchors when appropriate or document how you align the draws. Apply the same permutation and compensating rescaling to contributions and spectra.

## Independent validation
The C tests use analytic truncated-normal and inverse-gamma moments, Gaussian baseline moments and quadrature for a free-factor posterior. They also check fixed reference rows, reproducibility, invalid arguments and diagnostics. [Bayesian tests](../tests/test_bayes.c)

## References

- Schmidt, M. N., Winther, O. and Hansen, L. K. (2009). Bayesian non-negative matrix factorization. *Independent Component Analysis and Signal Separation*, 540–547. [DOI](https://doi.org/10.1007/978-3-642-00599-2_68)
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing* **5**, 121–125. [DOI](https://doi.org/10.1007/BF00143942)
- Marsaglia, G. and Tsang, W. W. (2000). A simple method for generating gamma variables. *ACM Transactions on Mathematical Software* **26**, 363–372. [DOI](https://doi.org/10.1145/358407.358414)
- Vehtari, A. et al. (2021). Rank-normalization, folding, and localization. An improved R-hat for assessing convergence of MCMC. *Bayesian Analysis* **16**, 667–718. [DOI](https://doi.org/10.1214/20-BA1221)
