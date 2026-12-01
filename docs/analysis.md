# Matrix analysis and component extraction

All inputs are ordinary row-major arrays. A matrix `X` has `n` observations and
`p` variables; a variable may be a time point within a signal, a wavelength or
any other channel. Numerical analysis does not depend on an image object.
`include/itauba/analysis.h` defines the interfaces. Allocated outputs own their
storage and must be destroyed with the corresponding `*_free` function.

## Principal components

`ita_pca` calculates the column mean \(\mu\), then a thin singular-value
decomposition of the centred matrix:

\[
X_c=X-\mathbf 1\mu^T=U\,\operatorname{diag}(s)\,V^T.
\]

For a retained rank `k`, the scores are the first `k` columns of
\(U\operatorname{diag}(s)\), and the loadings are the first `k` rows of
\(V^T\). Their dimensions are `n*k` and `k*p`, respectively. Singular values
are in decreasing order; explained variance ratios are
\(s_r^2/\sum_j s_j^2\), including all singular values in the denominator.
Constant matrices have zero ratios. A rank-deficient matrix is a valid PCA
input: zero singular values represent absent variation. The decomposition
does not promise a particular sign for a component or a unique basis inside
a repeated-singular-value subspace.

`ita_pca_transform` applies the training mean and loadings to new observations.
`ita_pca_reconstruct` adds the training mean to the product of supplied scores
and loadings. Passing `NULL` scores reconstructs the training observations.
Retaining all thin components reconstructs the input up to round-off; retaining
fewer components gives the truncated-SVD approximation. Discarded variation is
not automatically a physical background, and the retained components are not
automatically physical sources.

The internal backend is a scaled, one-sided Jacobi SVD with a finite sweep
limit. It operates on the transpose for wide matrices. Its convergence report
excludes deflated working columns whose norm is at most
`4*DBL_EPSILON*||scaled_input||_F`. These numerically unresolved directions are
returned with zero singular values; this relative floor prevents rank-deficient
round-off columns from exhausting sweeps and does not discard uniformly small
signals. Apart from those deflated columns, the report
measures the largest absolute normalised correlation between working columns
in the last sweep; this is dimensionless, and is neither reconstruction RSS
nor an explained-variance criterion. `control.rel_tol` and `control.abs_tol`
are bounds on this quantity; a round-off floor applies. A `NULL` control uses
100 sweeps and `8*DBL_EPSILON`. The exact backend and intended matrix sizes are
discussed in the main numerical documentation. A failed SVD returns no PCA
result; `ITA_CONVERGENCE` reports an exhausted sweep bound.

```c
ita_pca_result *fit = NULL;
ita_matrix *denoised = NULL;
ita_report report;
ita_status status = ita_pca(x, n, p, 3, NULL, &fit, &report);
if (status == ITA_OK)
  status = ita_pca_reconstruct(fit, NULL, n, &denoised);
/* use denoised->data when status == ITA_OK */
ita_matrix_free(denoised);
ita_pca_free(fit);
```

## Observed components

`ita_extract` returns selected original rows and their indices, without modifying
the input. Selected indices are distinct. `signals` owns a copied `k*p` matrix;
`indices` owns `k` row numbers. Destroy both through `ita_extract_free`.
Extraction of one component selects the greatest Euclidean row norm directly,
with the first row winning a tie. For larger extractions, the methods below
apply. Local random state is seeded by `options.seed`; no process-global RNG
or hidden mutable numerical state is used.

Extreme observations may be artefacts, outliers or mixtures. An extraction is
not evidence that the chosen rows are physically pure sources.

### N-FINDR

The general matrix implementation follows the simplex criterion of Winter
(1999), with no image geometry:

1. Centre the observations and project onto the first `k-1` PCA directions.
2. Choose `k` distinct observed rows with a local seeded random permutation.
3. If the initial simplex is degenerate, construct an affine-independent
   simplex greedily from the first selected row using orthogonal residuals.
4. Visit every vertex position and candidate observation. Accept a replacement
   only if it increases volume beyond round-off.
5. Repeat whole sweeps until the stopping criterion or finite iteration bound
   applies. Repeat this local search for `options.starts` starts and retain
   the greatest volume.

For projected rows \(z_i\in\mathbb R^{k-1}\), the volume is

\[
V=\frac{\left|\det\begin{bmatrix}
1&z_{i_1}^T\\\vdots&\vdots\\1&z_{i_k}^T
\end{bmatrix}\right|}{(k-1)!}.
\]

The code standardises projected columns by their singular values while
comparing candidates. This is an invertible common coordinate transformation,
so it preserves the ordering of volumes. Partial-pivoted LU and sums of
logarithms avoid raw determinant overflow and underflow. The returned objective
is the log volume in the original retained PCA coordinates, with the singular
value scale and factorial restored. Its numerical value depends on signal
units, while differences of log volume are dimensionless.

The requested simplex requires affine rank at least `k-1`. A retained singular
value at most `1e-12` times the leading singular value is treated as absent for
this purpose. The permitted count is `1 <= k <= min(n,p+1)`, which includes the
full-dimensional simplex with `p+1` vertices. This slightly extends the count
accepted by current Specimage. SVD controls are independently available as
`options.svd_control`.

`options.control.max_iter` bounds complete exchange sweeps **per start**.
`rel_tol` bounds the fractional increase in volume per sweep: equivalently,
the log-volume gain must be at most `log1p(rel_tol)`. `abs_tol` bounds the
dimensionless log-volume gain directly. A zero threshold disables that
threshold; a sweep with no accepted exchanges still establishes a local
fixed point. The report gives the winning start's sweep count and final log
volume. A limit returns `ITA_CONVERGENCE` and a usable allocated result whose
report is `ITA_STOP_LIMIT`. Calls that fail validation, allocation, rank or
numerical checks return no result. No decrease in the maximised objective is
accepted or described as convergence.

An exhausted **inner SVD** also returns `ITA_CONVERGENCE`, but leaves the output
`NULL`: no simplex has been selected in that case. This differs from an
exhausted exchange search, which returns a valid best-so-far simplex. Callers
must check both status and output before inspecting a limit result. ATGP has no
inner SVD.

N-FINDR is a local search. Several starts reduce sensitivity to initialisation
but do not establish a global optimum. The default is four starts, 100 sweeps
per start and relative volume tolerance `1e-12`.

### ATGP

Automatic target generation process (ATGP) starts with the greatest raw row
energy and successively chooses the row with greatest residual energy outside
the selected linear span. The code uses scaled data and reorthogonalised
residual updates. It requires `k <= min(n,p)` and numerical linear rank `k`;
residual energy at most `1e-24` times the initial maximum is treated as absent.
The report records `k` direct selection steps and the final residual energy
on data scaled by the maximum absolute entry. This scale prevents energy
overflow; the reported energy is dimensionless. ATGP is deterministic.

### PPI

The pixel purity index (PPI) is applied to rows, which need not be pixels. The
data are centred and represented in their thin PCA coordinates. Each of
`options.projections` independent Gaussian random directions contributes one
count to the minimum and maximum projection. The `k` rows with greatest counts
are returned; lower row index wins a tie. Except for the one-component shortcut,
`counts` has `n` entries summing to twice the projection count. If fewer than
`k` rows ever become extremes, zero-count rows may appear. Counts depend on the
number of directions and do not provide calibrated purity probabilities.
The report gives the projection count and largest extreme count. A completely
constant centred matrix has no direction and returns `ITA_RANK`.

## Band integration and distances

`ita_band_integral` integrates piecewise-linear interpolation between strictly
increasing supplied coordinates, including interpolated lower and upper band
endpoints. The output has `n` rows and one column, in signal times coordinate
units. Uneven coordinate spacing is supported. With `subtract_line` true, it
first removes the straight line joining the interpolated endpoints. The
endpoints must lie inside the measured axis; extrapolation is not performed.

`ita_distance` accepts two ordinary vectors. Euclidean distance has signal
units. Spectral angle (SAM) is an angle in radians. Cosine distance is
\(1-a^Tb/(\|a\|\|b\|)\). Correlation distance first centres each vector, then
uses the same expression, giving `1-r`, not the correlation coefficient.
Angles and cosine distances reject zero-norm vectors; correlation also rejects
constant vectors. Scaled long-double accumulation limits avoidable overflow.

Spectral information divergence (SID) normalises non-negative vectors to
positive totals, then returns the sum of both directed Kullback–Leibler
divergences. A positive value opposite an exact zero gives positive infinity,
which is a valid divergent result. Negative inputs or zero-total vectors are
invalid. No arbitrary pseudocount is added.

`ita_entropy` calculates row-wise Shannon entropy in nats after normalising
non-negative contributions to unit total. An all-zero row gives `NaN` because
its composition is undefined. This convention follows the supported Python
behaviour. Entropy describes mixing of a supplied composition; it neither
proves component identifiability nor measures posterior uncertainty.

## Ordered observations

These summaries interpret row order as an explicitly ordered, regularly sampled
sequence. They do not silently delete missing observations or infer physical
time intervals.

`ita_block_average` averages consecutive complete blocks. The caller chooses
whether to drop an incomplete final block or reject it. `ita_autocorrelation`
returns lags zero through `max_lag`, one column per variable, using the biased
normalisation

\[
\widehat\rho_j(h)=
\frac{\sum_{i=0}^{n-h-1}(X_{ij}-\bar X_j)(X_{i+h,j}-\bar X_j)}
{\sum_{i=0}^{n-1}(X_{ij}-\bar X_j)^2}.
\]

Constant variables return `NaN`. The implementation uses direct accumulation
with `O(n*p*max_lag)` arithmetic and no FFT dependency.
`ita_lag_distances` returns the mean Euclidean, cosine or correlation distance
between rows separated by lags 1 through `max_lag`; lag units are observation
counts. Missing-point interpolation, lag-distance quantile bands and shuffled
null curves are outside the present C API.

## References and provenance

These are original implementations from mathematical descriptions. Current
Specimage was inspected for its public numerical contracts and migration
semantics; no Python source was translated or incorporated. Curupixa's current
MIT matrix/SVD and regression modules were inspected for C API and layout
conventions; the analysis implementation contains no copied Curupixa source.

- Pearson, K. (1901). On lines and planes of closest fit to systems of points
  in space. *Philosophical Magazine*, 2, 559–572.
  DOI: [10.1080/14786440109462720](https://doi.org/10.1080/14786440109462720).
- Winter, M. E. (1999). N-FINDR: an algorithm for fast autonomous spectral
  end-member determination in hyperspectral data. *Proceedings of SPIE*, 3753,
  266–275. DOI: [10.1117/12.366289](https://doi.org/10.1117/12.366289).
- Ren, H. and Chang, C.-I. (2000). Automatic spectral target recognition in
  hyperspectral imagery. *IEEE Transactions on Aerospace and Electronic
  Systems*, 36, 1232–1249. DOI:
  [10.1109/7.892673](https://doi.org/10.1109/7.892673).
- Boardman, J. W., Kruse, F. A. and Green, R. O. (1995). Mapping target
  signatures via partial unmixing of AVIRIS data. *Summaries of the Fifth JPL
  Airborne Earth Science Workshop*, JPL Publication 95-1, 23–26.
- Cover, T. M. and Thomas, J. A. (2006). *Elements of Information Theory*,
  second edition. Wiley.

The tests check analytically known PCA eigenvalues and approximation error,
full reconstruction on tall and wide data, exact simplex area independently of
PCA rotation, rank failures, reproducibility, band-integral units, direct ACF
values and undefined compositions. Independent NumPy/SciPy comparisons are
provided by the project validation suite.
