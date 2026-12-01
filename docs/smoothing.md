# LOWESS and natural cubic smoothing splines

`itauba/smoothing.h` provides two distinct smoothers for ordinary finite
observation-by-variable matrices. Both use an explicit, strictly increasing
physical coordinate array with one entry per variable. Observations can be
time series or other ordered signals. Uneven spacing is supported. The routines
borrow read-only input arrays and return independently owned outputs. Signed
values and signed residuals are meaningful and are retained.

## Locally weighted linear regression

`ita_lowess` fits a local straight line at each input coordinate. Its
`ita_lowess_options.neighbours` specifies the number of nearest measured
coordinates used to determine the initial neighbourhood. Zero selects
`max(3, ceil(2*cols/3))`, capped at the available sample count. Two neighbours
are permitted, but the farthest neighbour has zero tricube weight; such small
windows often reproduce the input rather than smooth it. At least two distinct
coordinates are required. Equal-distance choices use the earliest contiguous
window in coordinate order.

At evaluation coordinate `t_j`, let `h` be the maximum coordinate distance in
the neighbourhood, and let `u_l=(t_l-t_j)/h`. The spatial weight is

\[
 v_l = \begin{cases}(1-|u_l|^3)^3& |u_l|<1,\\0& |u_l|\geq1.\end{cases}
\]

The local fit minimises

\[
 \sum_l v_l r_l\,(y_l-a-bu_l)^2
\]

and returns its intercept `a` at `t_j`. Here `r_l` is initially one. Weighted
means, centred covariance and centred coordinate variance are accumulated in
extended precision, rather than forming and inverting an uncentred normal
equation matrix. A neighbourhood with only one numerically distinguishable
positive-weight coordinate uses its weighted local constant. Its slope is not
invented. Boundary neighbourhoods are asymmetric: no reflected samples or
unmeasured endpoint values are added. Local straight lines can overshoot the
range of observations; the output is not clipped.

With `robust=0`, one pass is performed, and the report records
`ITA_STOP_DIRECT`. With `robust!=0`, the next pass multiplies the spatial weights
by residual bisquare weights. If `e_l=y_l-f_l` and
`s=6*median_l(|e_l|)`, these are

\[
 r_l=\begin{cases}(1-(e_l/s)^2)^2&|e_l|<s,\\0&|e_l|\geq s.\end{cases}
\]

When `s=0`, exact zero residuals receive weight one and other residuals receive
zero. Robust rejection can empty a local neighbourhood, for example when most
of a row is an exact line with a single gross outlier. In that case the
neighbourhood expands one coordinate at a time until retained samples have
positive tricube weight. If the entire coordinate domain has no usable support,
the call returns `ITA_RANK`. This explicitly documented recovery means robust
results need not match another package's handling of degenerate windows.

`control.max_iter` is the finite maximum number of total smoothing passes,
including the initial fit. A positive `abs_tol` stops when the maximum change
in fitted values is at most that tolerance in amplitude units. A positive
`rel_tol` stops when that change is at most `rel_tol` times the preceding
maximum absolute fitted value; the relative check begins after the second
pass. Zero disables either tolerance. Reports have one entry per observation.
An iteration limit returns `ITA_CONVERGENCE`, with the last allocated fitted
matrix and `ITA_STOP_LIMIT`. Other failures return a null output.

The report's objective is the unweighted residual sum of squares, in squared
amplitude units. It is a diagnostic, not a global criterion minimised by the
robust local procedure. Robust iterations can increase this sum while reducing
the influence of an outlier. A small residual is not evidence that the
neighbourhood or robustness choice is scientifically appropriate. The stopping
tests measure fitted-curve stability, not monotonic residual optimisation.
Neighbourhood sizes, outliers near boundaries and sharply varying sampling
density warrant sensitivity checks. This is a local linear LOWESS implementation;
local quadratic LOESS and automatic span selection are future work.

## Natural cubic smoothing splines

`ita_spline_fit` minimises the genuine smoothing-spline criterion

\[
 J(f)=\sum_{j=0}^{n-1} w_j\{y_j-f(t_j)\}^2
       +\lambda\int_{t_0}^{t_{n-1}}\{f''(t)\}^2\,dt.
\]

The weights must be strictly positive and finite; a null pointer selects unit
weights. The non-negative finite `lambda` is supplied explicitly. The fitted
function is a natural cubic spline with knots at all measured coordinates and
`f''(t_0)=f''(t_{n-1})=0`. This is not an arbitrary B-spline basis approximation
or a discrete second-difference smoother. Uneven physical coordinate spacing
enters both the interpolation equations and the curvature integral.

At `lambda=0`, fitted knot values equal the observations exactly and the model
is the natural cubic interpolant. As `lambda` increases, curvature is penalised
more strongly. The mathematical large-`lambda` limit is weighted least-squares
linear regression, because constant and linear functions have zero curvature.
Very large penalties or extreme coordinate/weight scales can make even the
banded equations numerically ill conditioned; the implementation returns
`ITA_NUMERIC` on a detected factorisation failure rather than silently changing
the objective. Rescaling coordinates and selecting a correspondingly transformed
penalty can help.

The spline criterion uses the weights directly, not their squares. If the
coordinate is changed to `t_new=c*t` with `c>0`, the curvature integral is
multiplied by `c^-3`. The equivalent penalty is therefore
`lambda_new=c^3*lambda`. Scaling all observation weights by `a` requires scaling
`lambda` by `a` to preserve the fit. With dimensionless weights, `lambda` has
units of the cube of the coordinate unit. The objective has squared amplitude
units. Its value is retained for each observation in `spline->objective`.

### Banded Reinsch equations

Write `h_j=t_{j+1}-t_j`, let `m` contain the `n-2` interior second derivatives,
and define the `n × (n-2)` matrix `Q` by its three entries per column:

\[
 Q_{j,j}=1/h_j,\quad Q_{j+1,j}=-(1/h_j+1/h_{j+1}),\quad
 Q_{j+2,j}=1/h_{j+1}.
\]

Define the symmetric tridiagonal matrix `R` with

\[
 R_{j,j}=(h_j+h_{j+1})/3,\qquad R_{j,j+1}=h_{j+1}/6.
\]

Natural cubic interpolation gives `Rm=Q' f`, and its exact integrated squared
curvature is `m'Rm`. Differentiating the criterion with respect to the knot
values gives

\[
 (R+\lambda Q'W^{-1}Q)m=Q'y,\qquad
 f=y-\lambda W^{-1}Qm.
\]

The first system is positive definite and pentadiagonal. A band-two `LDL'`
factorisation uses linear storage and linear work per observation after a
shared factorisation. Extended precision is used for the bands and intermediate
solutions. No dense inverse, general sparse solver, iterative optimisation or
third-party numerical dependency is involved. Since the calculation is direct,
there are no iterative stopping tolerances or convergence claims. With two
coordinates the unique natural interpolant is a straight line and all values
are fitted exactly for every `lambda`.

### API and evaluation

The owned `ita_spline` model contains copied coordinates, the `rows*cols` fitted
knot values, the corresponding second derivatives, and one objective per
observation. Destroy it with `ita_spline_free`. The convenience transformation
`ita_spline_smooth` returns just an independently allocated matrix of fitted
values at the original coordinates, destroyed with `ita_matrix_free`.

`ita_spline_evaluate` evaluates an existing model at a new strictly increasing
axis inside the measured domain. Extrapolation is rejected. Derivative orders
zero through three are supported, with units of amplitude per coordinate unit
to the derivative order. The first and second derivatives are continuous; the
third is generally discontinuous at interior knots, where the right-hand
interval is used. At the final knot the final interval is used. For a coordinate
inside an interval of length `h`, with
`a=(t_right-t)/h` and `b=1-a`, the evaluated function is

\[
 f(t)=a f_{left}+b f_{right}
       +\frac{h^2}{6}\{(a^3-a)m_{left}+(b^3-b)m_{right}\}.
\]

The derivatives are calculated analytically from this expression. Retaining the
model avoids fitting again for different prediction grids or derivative orders.
Callers may subtract the returned smooth curve from their original data for
correction, but a smooth component is not automatically a physical baseline.

### Curvature matrices for Bayesian models

`ita_spline_penalty(axis, cols, &K)` returns the dense symmetric matrix

\[
 K=QR^{-1}Q',\qquad f'Kf=\int\{s_f''(t)\}^2\,dt,
\]

where `s_f` is the natural cubic interpolant of knot values `f`. It uses the
same physical coordinate convention. This optional operation costs quadratic
storage and work and is intended for modest Bayesian models. It does not alter
the linear storage of ordinary spline smoothing. `K` is positive semidefinite
with constant and linear null spaces and is **not** a proper prior precision on
its own. A probabilistic model must give those directions proper priors or
explicit identifiability constraints. Multiplying `K` by a curvature precision
and adding a proper ridge gives one possible proper Gaussian prior; such a
prior needs its own scientific interpretation. The smoothing spline calculation
above is a penalised estimate, not posterior sampling or a posterior interval.

## Validation and provenance

All source in this module was written for Itauba from mathematical definitions
and is MIT licensed. No LOWESS or spline source was copied from Specimage,
Curupixa, SciPy, statsmodels or GPL implementations.

The C tests include the closed-form three-knot natural interpolant, its analytic
derivatives, exact weighted and unweighted three-knot smoothing solutions and
objectives, an explicitly calculated curvature matrix, affine null spaces,
two-coordinate boundaries, uneven axes, a rational local-linear example,
robust outlier removal, iteration limits and invalid/extreme input cases. The
independent Python tests compare interpolation with SciPy `CubicSpline` under
natural boundary conditions and smoothing with `make_smoothing_spline`,
including positive weights, uneven coordinates and derivative orders zero to
three. The curvature matrix is checked by independent quadrature of SciPy
cardinal-spline second derivatives. Non-robust LOWESS is checked against
independently constructed weighted least-squares regressions.

- Cleveland, W.S. (1979). Robust locally weighted regression and smoothing
  scatterplots. *Journal of the American Statistical Association* 74, 829–836.
  [doi:10.1080/01621459.1979.10481038](https://doi.org/10.1080/01621459.1979.10481038).
- Reinsch, C.H. (1967). Smoothing by spline functions. *Numerische Mathematik*
  10, 177–183. [doi:10.1007/BF02162161](https://doi.org/10.1007/BF02162161).
- de Boor, C. (2001). *A Practical Guide to Splines*, revised edition. Springer.
  Natural cubic interpolation and piecewise-polynomial evaluation.

These are mathematical references, not incorporated software licences. Fixed
`lambda` and neighbourhood sizes are explicit modelling choices. Automatic
cross-validation, GCV selection and uncertainty estimates from deterministic
smoothers remain outside this API.
