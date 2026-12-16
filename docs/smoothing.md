# LOWESS and natural cubic smoothing splines
Use LOWESS for local fits with a neighbourhood specified in samples. Choose a natural cubic smoothing spline when the penalty should measure curvature on the physical axis or when you need to evaluate the fit on several grids. Both methods accept uneven spacing. Pass finite row-major signals and a strictly increasing coordinate for each column. [Common model request](models.md)

## Locally weighted linear regression
Call `ita_lowess` to smooth every row at its input coordinates. `ita_lowess_default()` uses robust weighting and a maximum of 20 passes. The default neighbourhood is `max(3, ceil(2*cols/3))`, capped at `cols`. With only two neighbours the farthest has zero weight, so the fit may reproduce the input. Ties select the earliest contiguous window.

### Local fit
At coordinate $t_j$, let $h$ be the distance to the farthest neighbour and $u_l=(t_l-t_j)/h$. The spatial weights are
$$
v_l=\begin{cases}(1-|u_l|^3)^3&|u_l|<1,\\0&|u_l|\geq 1.\end{cases}
$$
The fit minimises
$$
\sum_l v_l r_l(y_l-a-bu_l)^2
$$
and returns its intercept $a$. The implementation accumulates weighted means and centred covariance in extended precision. If only one positive-weight coordinate is distinguishable, use its weighted local constant. The edge windows use measured points on the available side. Local lines can overshoot the observed range.

### Robust passes
With `robust=0` there is one pass with all $r_l=1$, and its report gives `ITA_STOP_DIRECT`. Robust mode starts with these weights. Subsequent passes use residuals $e_l=y_l-f_l$ and a scale $s=6\,\mathrm{median}_l(|e_l|)$,
$$
r_l=\begin{cases}(1-(e_l/s)^2)^2&|e_l|<s,\\0&|e_l|\geq s.\end{cases}
$$
At $s=0$, only zero residuals receive weight one. If robust rejection empties a neighbourhood, expand it one coordinate at a time until a retained sample has positive tricube weight. Return `ITA_RANK` if the full domain still has no usable support.

`max_iter` includes the initial pass. The absolute tolerance bounds the largest fitted change in amplitude units. From the second pass, the relative tolerance divides that change by the previous maximum absolute fit. The defaults are `abs_tol=0` and `rel_tol=1e-6`, and zero disables either test.

The report's objective is the unweighted residual sum of squares. It can rise as robust weighting reduces an outlier's influence. At the pass limit, `ITA_CONVERGENCE` and `ITA_STOP_LIMIT` retain the last fitted matrix. Other failures return a null output. Release a returned matrix with `ita_matrix_free`.

## Natural cubic smoothing splines
Call `ita_spline_smooth` for a fitted matrix at the original knots. Use `ita_spline_fit` for a retained model with copied coordinates, fitted values, second derivatives and one objective per row. Release it with `ita_spline_free`.

For strictly positive weights $w_j$ and finite $\lambda\geq0$, the fit minimises
$$
J(f)=\sum_{j=0}^{n-1} w_j\{y_j-f(t_j)\}^2+\lambda\int_{t_0}^{t_{n-1}}\{f''(t)\}^2\,dt.
$$
Null weights select unit weights. The knots are all measured coordinates, and the second derivative vanishes at the two endpoints. The stored objective has squared amplitude units for dimensionless weights.

At $\lambda=0$ the model interpolates the observations. As $\lambda$ grows, curvature costs more and the fit tends to weighted straight-line regression. With only two coordinates, the natural spline always fits both points exactly. Ill-conditioned band systems can return `ITA_NUMERIC`.

If you rescale the axis to $t_{\mathrm{new}}=c\,t$, use $\lambda_{\mathrm{new}}=c^3\lambda$ to preserve the fit. Multiplying all weights by a factor requires the same factor on $\lambda$. With dimensionless weights, $\lambda$ has units of the cube of the axis unit.

### Banded Reinsch equations
Let $h_j=t_{j+1}-t_j$ and let $m$ contain the $n-2$ interior second derivatives. Each column of the $n\times(n-2)$ matrix $Q$ has three non-zero entries,
$$
Q_{j,j}=\frac{1}{h_j},\quad Q_{j+1,j}=-\left(\frac{1}{h_j}+\frac{1}{h_{j+1}}\right),\quad Q_{j+2,j}=\frac{1}{h_{j+1}}.
$$
The symmetric tridiagonal matrix $R$ has entries
$$
R_{j,j}=(h_j+h_{j+1})/3,\qquad R_{j,j+1}=h_{j+1}/6.
$$
Natural cubic interpolation gives $Rm=Q^\mathsf{T}f$ and integrated squared curvature $m^\mathsf{T}Rm$. The stationarity equations for the fitted knot values are
$$
(R+\lambda Q^\mathsf{T}W^{-1}Q)m=Q^\mathsf{T}y,\qquad f=y-\lambda W^{-1}Qm.
$$
Factor the positive-definite, pentadiagonal system once in extended precision and solve it for each row. Both storage and work per row are linear in the number of knots. The solve is direct.

### API and evaluation
`ita_spline_evaluate` evaluates a retained model at increasing coordinates inside the original domain. Derivative orders zero through three are supported. The third derivative can jump at a knot, so evaluation uses the interval to its right, or the final interval at the last knot.

For an interval of length $h$ with $a=(t_{\mathrm{right}}-t)/h$ and $b=1-a$, evaluate and differentiate
$$
f(t)=a f_{\mathrm{left}}+b f_{\mathrm{right}}+\frac{h^2}{6}\{(a^3-a)m_{\mathrm{left}}+(b^3-b)m_{\mathrm{right}}\}.
$$
Release the evaluation matrix with `ita_matrix_free`. A fitted curve can be subtracted from the measured signal when its interpretation as a background is justified.

### Curvature matrices for Bayesian models
`ita_spline_penalty(axis, cols, &K)` constructs the dense physical curvature matrix
$$
K=QR^{-1}Q^\mathsf{T},\qquad f^\mathsf{T}Kf=\int\{s_f''(t)\}^2\,dt,
$$
where $s_f$ is the natural interpolant of $f$. Construction requires quadratic work and storage. The matrix is positive semidefinite. A prior based on this precision needs proper priors on, or identifiability constraints for, the constant and linear directions. [Bayesian smoothing](bayesian-smoothing.md)

## Validation and provenance
The C tests use exact three-knot solutions for interpolation, smoothing, derivatives and curvature, as well as explicit local-linear fits. They exercise affine null spaces, uneven spacing, robust outlier rejection and iteration limits. Independent Python checks use SciPy's natural `CubicSpline` and `make_smoothing_spline`, integrate cardinal-spline curvature numerically and compare ordinary LOWESS with weighted least squares. [Validation](validation-extensions.md)

Itauba's C implementations follow these mathematical sources.

- Cleveland, W.S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American Statistical Association* 74, 829–836. [DOI 10.1080/01621459.1979.10481038](https://doi.org/10.1080/01621459.1979.10481038)
- Reinsch, C.H. (1967). Smoothing by spline functions. *Numerische Mathematik* 10, 177–183. [DOI 10.1007/BF02162161](https://doi.org/10.1007/BF02162161)
- de Boor, C. (2001). *A Practical Guide to Splines*, revised edition. Springer. Natural cubic interpolation and piecewise-polynomial evaluation.
