# Fixed-reference fitting and MCR

`ita_fit` accepts observations `X` with `n` rows and `p` variables and reference
signals `S` with `k` rows and `p` variables. Arrays use row-major order. The model is

\[
X=AS+R,\qquad \mathrm{RSS}=\sum_{ij}R_{ij}^2.
\]

`ita_unmix_result` owns its `a`, `s` and `residual` matrices and its `history`
array. Destroy the complete result with `ita_unmix_result_free`. Inputs are
read-only; the returned copy of `S` is independent. `ita_fit_into` accepts an
`n*k` caller-owned coefficient buffer, which must not overlap the input arrays.
Like other caller-owned numerical output buffers, it can contain partial output
if a row fails. No input files or image objects are involved.

UCLS minimises RSS without sign constraints. NNLS requires `A>=0`. FCLS requires
both `A>=0` and each row sum of `A` to equal one. The equality is imposed inside
each optimisation step; NNLS followed by normalisation solves a different
problem. For example, `S=[[1,0],[0,2]]` and `x=[2,2]` give FCLS coefficients
`[0.4,0.6]`, whereas normalised NNLS gives `[2/3,1/3]`.

The fixed-reference implementation requires `k<=p` and numerically independent
reference rows. Pivoted Householder QR detects rank deficiency and returns
`ITA_RANK`. This deliberately rejects non-unique designs, including duplicate
references, instead of returning an arbitrary coefficient allocation. NNLS and
FCLS can fit signed data or signed reference ordinates: it is the coefficients
that these interfaces constrain. They preserve signed residuals.
Constrained solvers require residual and reference squared norms representable
in `double`; overflow or complete underflow of a reference squared norm returns
`ITA_NUMERIC`. Rescale extreme data explicitly when this occurs. UCLS's QR
internally scales its design and has a wider usable dynamic range.
All reported residual sums of squares, including the total across observations,
must remain representable; otherwise the call returns `ITA_NUMERIC`.

## Solvers and stopping

UCLS uses pivoted Householder QR. NNLS uses a feasible active-set method: add the
inactive coefficient with largest positive residual correlation, solve the
passive least-squares problem by QR, and walk to that optimum until a coefficient
reaches its non-negative boundary. FCLS uses the same geometry on simplex faces.
The equality-constrained face solve eliminates one coefficient, fitting
differences from the anchor reference by QR. It starts at the nearest reference
vertex, and its iterates remain on the simplex.

`max_iter` is the maximum number of active-set additions per observation. An
addition can remove at most `k` blocking coefficients before the next addition.
`abs_tol>0` permits stopping when that observation's RSS is no larger than the
threshold, measured in squared signal units. `rel_tol>0` permits stopping when a
non-negative RSS improvement is no larger than `rel_tol*current_RSS`. A zero
threshold disables that test. KKT stationarity, checked using a machine-precision
scale-aware tolerance, is also a successful stopping condition and is reported
as `ITA_STOP_RELATIVE`. UCLS reports `ITA_STOP_DIRECT`. Reports from a matrix fit
contain the maximum row iteration count and total RSS. A mixed matrix result is
marked as a limit if any row reached its limit; an absolute reason means at least
one row used the absolute test, while other rows may have reached stationarity.

The final permissible addition is checked for stationarity before an iteration
limit is declared. An unacceptable RSS increase returns `ITA_INCREASE`; an
increase is never interpreted as convergence. Numeric and rank errors return no
allocated result. `ITA_CONVERGENCE` returns the final feasible allocated result
with `ITA_STOP_LIMIT` and must be handled by the caller. Both successful and
limited results require destruction. Fixed fitting records one total RSS value;
MCR records the initial RSS and each completed outer iteration.

## Alternating factorisation

`ita_mcr_options_default` supplies bounded outer and inner controls. `ita_mcr`
alternates a fit for `A` against `S` with a fit for the free rows of `S` against
`A`. There is no automatic baseline shift or clipping. With
`nonnegative=1`, data and initial/fixed signals must be non-negative; use an
explicit signed fit after corrections that yield signed data. Signed mode uses
UCLS for both factors. With `closure=1`, coefficient updates use FCLS, and signal
updates remain NNLS. Closure is a scientific modelling assumption, appropriate
only when contributions describe fractions on the same scale.

The first `fixed_count` signals are copied from the supplied `fixed` array at
their original scale and held exactly fixed. A supplied `initial_s` initialises
the other rows. Otherwise a local seeded generator supplies positive initial
ordinates. The fixed contribution is removed before fitting the free signals.
The initialisation is reproducible for a given seed; multiple starts are
recommended. There is no automatic rescaling of factors.

Outer `abs_tol` is total RSS in squared signal units. Outer `rel_tol` is
non-negative improvement divided by the previous total RSS. The implementation
reports an increase greater than `1e-10*previous_RSS` separately. The outer bound
is always finite. Inner controls have the per-response interpretation above:
each signal ordinate is an NNLS/UCLS fit across observations, and each observation
is an NNLS/FCLS/UCLS fit across variables. An inner iteration limit is propagated
without being called outer convergence. The previous complete outer iterate is
returned, with a limit report and freshly evaluated RSS. If the initial fit itself
reaches its inner limit, that feasible initial fit is returned. The main report
always counts completed outer iterations; `inner_report` gives the most recent
nested solve's diagnostics, including its own iteration count and RSS. The
history contains complete accepted outer iterates, beginning at the initial fit;
partial failed updates do not enter it. Rank failure of a free coefficient
design returns `ITA_RANK`, as does rank failure of a signal design. Dead or
linearly dependent components therefore require another initialisation or a
smaller component count.

MCR has local optima and scale, permutation and rotational/non-uniqueness
ambiguities. A small RSS is not evidence of physical uniqueness or pure sources.
Fixed references help identify selected components but do not generally identify
all free factors. Compare starts, residual structure and external scientific
information before interpreting factors.

## Ridge-regularised MCR-ALS
Use `ita_ridge_mcr` or the common selector `ITA_MODEL_RIDGE_MCR` when correlated or weakly determined factors need quadratic shrinkage. The objective combines the data misfit with two independent penalties.
$$
\lVert X-AS\rVert_F^2 + \lambda_A\lVert A\rVert_F^2 + \lambda_S\lVert S_{\mathrm{free}}\rVert_F^2
$$
The final term excludes the fixed prefix. Each update solves the corresponding penalised least-squares subproblem by adding diagonal rows of magnitude $\sqrt{\lambda}$ to its design and zeros to its target. The update retains any non-negativity or closure constraint specified for the corresponding factor. Positive ridge weights can make the augmented subproblems full rank even when the raw design is rank deficient. [Tauler](https://doi.org/10.1016/0169-7439(95)00047-X) · [Hoerl and Kennard](https://doi.org/10.1080/00401706.1970.10488634)

`ita_ridge_mcr_options_default` supplies an embedded `mcr` option structure and sets `lambda_a=lambda_s=1e-3`. Use zero for each penalty to recover classical MCR. With a positive penalty, the report and history contain the penalised objective. The inner report contains its own subproblem objective and applicable penalty. The residual matrix contains the signed data error $X-AS$ even when penalties are active. The iteration tolerances apply to the corresponding penalised objectives.

Choose weights on the scale of the data and factors, and compare reconstruction error separately from the penalised objective. When a free component's scale can move between the factors, penalising only one side can drive that factor towards zero while the other grows. Two-sided penalties control that trade-off but do not identify rotations or distinguish correlated physical species by themselves. Inspect repeated starts, reference constraints and residual structure. See [ridge MCR in the spectral tutorial](spectral-tutorial.md#fit-a-mixture).

## References and provenance

The implementation is original C derived from least-squares and feasible
active-set mathematics. No source was copied from Specimage or SciPy. Numerical
behaviour was compared with the supported Specimage API and independent SciPy
solvers in the validation suite.

* Lawson, C. L. and Hanson, R. J. (1974), *Solving Least Squares Problems*,
  Prentice-Hall; reprinted SIAM, 1995, doi:10.1137/1.9781611971217.
* Tauler, R. (1995), Multivariate curve resolution applied to second order data,
  *Chemometrics and Intelligent Laboratory Systems* 30, 133–146,
  doi:10.1016/0169-7439(95)00047-X.
* Heinz, D. C. and Chang, C.-I. (2001), Fully constrained least squares linear
  spectral mixture analysis method for material quantification in hyperspectral
  imagery, *IEEE Transactions on Geoscience and Remote Sensing* 39, 529–545,
  doi:10.1109/36.911111. The numerical API here has no image assumptions.

* Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression. Biased estimation for nonorthogonal problems. *Technometrics* **12**, 55–67. [DOI 10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
