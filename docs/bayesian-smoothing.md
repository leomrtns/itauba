# Posterior smoothing and asymmetric baselines
Use `ita_bayes_smooth` to estimate a baseline and its uncertainty for each row. Supply a finite row-major matrix with at least three columns. The result contains complete baselines in `[chain][sample][row][variable]` order.

## Fit a baseline
Use `variance` for a known observation variance. The default Gaussian model uses `asymmetry=.5`. Smaller `asymmetry` allows broader positive residuals, useful when peaks sit above the baseline.

```c
#include <itauba/bayes.h>

ita_bayes_smooth_options options = ita_bayes_smooth_default();
options.variance = 0.01;
ita_bayes_smooth_result *result = NULL;
ita_status status = ita_bayes_smooth(x, rows, cols, NULL, NULL, &options, &result);
if (status == ITA_OK) {
  /* Read the baseline draws here. */
}
ita_bayes_smooth_free(result);
```

Set `penalty=ITA_PRIOR_CUBIC_SPLINE` and pass an increasing `axis` to measure curvature in physical coordinates. The default, `ITA_PRIOR_INDEX_SECOND`, uses channel indices. The optional `prior_mean` has the same shape as `x`. Pass `NULL` for a zero prior mean.

## Proper smooth prior
Each baseline row $b$ has the prior $N(\mu,Q^{-1})$, with $Q=\lambda K+\rho I$. Choose non-negative `lambda` and positive `ridge` ($\rho$). The ridge controls shrinkage of constant and linear backgrounds as well as curved ones. Prior precision is independent of the observation variance.

| Penalty | Meaning | Units for `lambda` |
| --- | --- | --- |
| Index second differences | $K=D_2^\mathsf{T}D_2$ | Inverse squared intensity |
| Natural cubic spline | $b^\mathsf{T}Kb$ is the integrated squared curvature of the spline through $b$ | Axis cubed per squared intensity |

Changing the physical coordinate scale changes the spline penalty. The units of `ridge` are inverse squared intensity. [Spline curvature](smoothing.md)

## Gaussian observations
At `asymmetry=.5`, the likelihood is $y\mid b\sim N(b,vI)$ for known variance $v$. The posterior mean and precision are
$$
m=P^{-1}(Q\mu+v^{-1}y),\qquad P=Q+v^{-1}I .
$$
Itauba factors $P=LL^\mathsf{T}$ once. It draws $m+L^{-\mathsf{T}}z$ with independent standard normals in $z$. Entries within a baseline are correlated. The joint draws are independent, so warm-up is optional in this case. At zero prior mean, the posterior mean minimises squared error penalised by $v\lambda K+v\rho I$.

## An asymmetric observation model
For $0<p=\text{asymmetry}<1$, the residual $r=y-b$ has a two-piece normal density with weight $w$ chosen by its sign.
$$
p(r)=C\exp(-w(r)r^2/(2v)),\qquad
w(r)=\begin{cases}2p & r>0\\ 2(1-p)&r\leq 0,\end{cases}
\qquad C^{-1}=\sqrt{\pi v/2}\left((2p)^{-1/2}+[2(1-p)]^{-1/2}\right).
$$
Away from $p=.5$, the field `variance` supplies a scale and the residual mean can differ from zero. The baseline then describes the location of the likelihood. For the index penalty and zero prior mean, the posterior mode has the AsLS objective with curvature penalty $v\lambda/2$ and an additional ridge penalty $v\rho/2$. [AsLS](signals.md#penalised-baselines)

## Conditional sampler
For the asymmetric model, condition on all other baseline entries when updating $b_j$. Its conditional prior has precision $a=Q_{jj}$ and location $c=\mu_j-\sum_{l\ne j}Q_{jl}(b_l-\mu_l)/a$. On each side of $b_j=y_j$, the likelihood adds precision $d=w/v$. Write $h=a+d$ and $m=(ac+dy_j)/h$. The unnormalised masses on the two sides are
$$
h^{-1/2}\exp(-ad(c-y_j)^2/(2h))\,
\begin{cases}\Phi((y_j-m)\sqrt h) & b_j\leq y_j\\
\Phi((m-y_j)\sqrt h) & b_j>y_j.\end{cases}
$$
The sampler chooses a side by these masses and draws from its truncated normal. Itauba computes the masses on the log scale to keep small tail probabilities usable. Very smooth asymmetric baselines can mix slowly. Check trace plots and diagnostics from multiple starts. [Sampling schedule and diagnostics](bayesian.md#diagnostics-and-uncertainty)

## Computation, failures and validation
With $p$ columns, the Gaussian factorisation takes order $p^3$ work and stores order $p^2$ entries. Each asymmetric sweep takes order $p^2$ work per row. Stored draws use `chains*samples*rows*cols` doubles. On error the result pointer is null. Success confirms completion of the schedule.

Tests compare Gaussian means and covariances with direct calculation and SciPy's spline curvature. They compare asymmetric draws with exact diagonal moments and independent quadrature. [Validation](validation-extensions.md)

## References

- Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik* **10**, 177–183. [DOI](https://doi.org/10.1007/BF02162161)
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing* **5**, 121–125. [DOI](https://doi.org/10.1007/BF00143942)
