# Posterior smoothing and asymmetric baselines

`ita_bayes_smooth` accepts any finite observation-by-variable matrix. Each row
is an independent ordered signal with at least three variables. It returns complete baseline draws in
`[chain][sample][row][variable]` order, with reproducible local seeds, explicit
warm-up, retained draws and thinning. It does not require an image or an
unmixing problem. Destroy the owned result with `ita_bayes_smooth_free`.

## Proper smooth prior

For each row, the prior is

\[
b\sim N(\mu,Q^{-1}),\qquad Q=\lambda K+\rho I,
\quad \lambda\geq0,\quad\rho>0.
\]

`prior_mean` has the same shape as the observations; null selects zero. For
`ITA_PRIOR_INDEX_SECOND`, `K=D2' D2` uses second differences on channel indices.
A supplied physical axis does not alter that penalty. For
`ITA_PRIOR_CUBIC_SPLINE`, `K` is the exact natural cubic-spline curvature matrix
on a strictly increasing physical axis:

\[
b^T K b=\int [f_b''(t)]^2\,dt.
\]

Here `f_b` is the natural spline interpolating values `b` at the knots.
[`ita_spline_penalty`](smoothing.md) calculates this matrix. Both penalties have
constant/linear null directions. The positive `ridge` parameter supplies a
proper prior to every direction; it cannot be zero. It also shrinks curved
directions and is a scientific parameter, not numerical jitter. Prior precision
is independent of the likelihood scale. For an intensity unit `u`, the index
penalty's `lambda` and `ridge` have units `u^-2`; physical spline `lambda` has
units `axis^3/u^2`. Rescaling coordinates changes the smoothness model.

## Gaussian observations

At `asymmetry=.5`, observations satisfy `y|b ~ N(b,v I)`, where positive
`variance` is the known variance `v`. The posterior is exactly Gaussian:

\[
P=Q+v^{-1}I,\qquad m=P^{-1}(Q\mu+v^{-1}y),\qquad
b|y\sim N(m,P^{-1}).
\]

The implementation factors `P=L L'`, solves for `m`, and generates independent
joint draws `m+L'^-1 z`. The factor is reused across rows. These are correlated
within a signal and independent between retained draws; MCMC warm-up is
unnecessary in this branch, although the requested schedule is respected for
consistent reproducibility. No explicit inverse is used for sampling.

With zero mean, the posterior mode/mean corresponds to squared-error smoothing
with penalty `v*lambda*K+v*ridge*I`. Consequently this is a probabilistic
alternative to spline smoothing; its hyperparameters must be converted rather
than assumed numerically identical to the deterministic smoother's `lambda`.

## An asymmetric observation model

For `0<p=asymmetry<1`, residuals `r=y-b` instead have the proper density

\[
p(r)=C\exp\{-w(r)r^2/(2v)\},\quad
w(r)=\begin{cases}2p&r>0\\2(1-p)&r\leq0,\end{cases}
\quad
C^{-1}=\sqrt{\pi v/2}\{(2p)^{-1/2}+[2(1-p)]^{-1/2}\}.
\]

This is a two-piece-normal location likelihood. For asymmetry other than .5,
`v` is a scale parameter and the residual mean is not zero. The baseline is
therefore not the conditional mean of the observations. Small `p` permits
broader positive residuals, making this a possible baseline model for positive
features. It assumes independent residuals and does not explicitly model peak
widths or component shapes.

For the index penalty and zero prior mean, multiplying the negative log
posterior by `v` yields

\[
\sum_j \rho_p(y_j-b_j)+\frac{v\lambda}{2}\|D_2 b\|^2
 +\frac{v\rho}{2}\|b\|^2,
\quad \rho_p(r)=p r^2\ (r>0),\ (1-p)r^2\ (r\leq0).
\]

The mode thus has the AsLS objective with `lambda_AsLS=v*lambda/2` and an
additional, explicitly proper ridge prior. This derivation specifies a full
likelihood and prior. It is not a claim that residual-weight updates from the
deterministic algorithm are posterior draws, or that every historical AsLS
parameter is a probability model.

## Conditional sampler

Conditioning on other baseline entries gives a scalar Gaussian prior with
precision `a=Q_jj` and location
`c=mu_j-sum_l!=j Q_jl*(b_l-mu_l)/a`. On each side of `b_j=y_j`, combine this
prior with likelihood precision `d=w/v`. The resulting normal has precision
`h=a+d`, location `(a*c+d*y_j)/h` and unnormalised integrated mass

\[
h^{-1/2}\exp\{-ad(c-y_j)^2/(2h)\}\,
\begin{cases}\Phi((y_j-m)\sqrt h)&b_j\leq y_j\\
1-\Phi((y_j-m)\sqrt h)&b_j>y_j.\end{cases}
\]

Choose a side using these masses, then draw from its truncated normal. Mixture
masses are evaluated on the log scale with a tail expansion to avoid Gaussian
CDF underflow. Truncated normals use the same bounded rejection kernel as the
factor sampler. Each sweep updates every variable in order. This is Gibbs
sampling, not optimisation; there is no reconstruction-residual convergence
criterion. Run independent chains and inspect scalar and derived-quantity
diagnostics. Strongly coupled, very smooth asymmetric baselines can mix slowly.

## Computation, failures and validation

The implementation uses dense local storage `O(cols^2)` and factorisation
`O(cols^3)` for the Gaussian branch, with `O(cols^2)` per asymmetric sweep.
Retaining draws requires `chains*samples*rows*cols` doubles. This API targets
small/moderate channel counts; the original banded joint-unmixing baseline
sampler remains available for larger index-penalty problems.

Invalid priors or dimensions return `ITA_INVALID`, allocation products are
checked for overflow, and unrepresentable arithmetic or exhausted rejection
guards return `ITA_NUMERIC`. Failure returns a null output and releases all
intermediate storage. Success establishes completion of the requested schedule,
not mixing. Posterior intervals depend on the two-piece/Gaussian likelihood,
the prior mean and precision, and the fixed scale parameter.

Tests compare Gaussian draw means and covariance with direct linear algebra and
SciPy's natural-spline cardinal curvature, and asymmetric posterior moments and
quantiles with independent quadrature. A separate C test uses elementary
half-Gaussian integrals when the prior is diagonal and observations are zero.
See [extension validation](validation-extensions.md). The implementation is
original MIT code from these equations, using no external numerical library.
