# Signal transformations and correction

The functions in `itauba/signal.h` accept finite row-major arrays. There are
`rows` observations and `cols` ordered variables. A single time series is a
`1 × cols` matrix. No image, acquisition class or spatial layout is required.
Inputs are read-only. Each allocated matrix has independent storage and is
destroyed with `ita_matrix_free`. A transformation never clips signed residuals.
File parsing belongs to the examples, outside these numerical routines.

## Normalisation

`ita_normalise` allocates the transformed copy. `ita_normalise_into` accepts an
already allocated `rows*cols` buffer, which must not overlap the input. The latter
may have written earlier rows when a subsequent row fails; discard its contents
after an error. Allocating calls return a null output on an error.

Each row is treated separately:

| Method | Transformation | Coordinate convention |
|---|---|---|
| Area | Divide by its signed trapezoidal integral | Strictly increasing physical `axis`, at least two samples |
| Sum | Divide by the signed discrete sum | Sample values; no spacing |
| Mean | Divide by the signed arithmetic mean | Sample values; no spacing |
| Vector | Divide by the Euclidean norm | Sample values; no spacing |
| Range | Subtract the minimum, divide by the range | Sample values |
| Zero | Subtract the minimum | Sample values |
| Z-score | Subtract the mean, divide by the population standard deviation | Denominator uses `cols`, not `cols-1` |

An all-zero row remains zero. Range and z-score map constant rows to zero. A
non-zero row with an exactly zero signed sum or area returns `ITA_NUMERIC`;
cancellation has not erased the original signal. Very small non-zero divisors
remain scientifically meaningful but can amplify measurement errors. Numerical
overflow returns `ITA_NUMERIC`. Floating-point cancellation near zero is not
silently replaced by a fabricated divisor.

## Resampling, differences and Savitzky–Golay filtering

`ita_resample` linearly interpolates on a finite strictly increasing physical
axis. The requested axis must also increase and lie entirely inside the measured
domain. Extrapolation and duplicated coordinates return `ITA_INVALID`.
`ita_difference` returns adjacent differences with `cols-1` columns. Values retain
the original amplitude units; they are not divided by time or wavelength spacing.
The natural output coordinates, when needed, are the interval midpoints.

`ita_savgol` fits a local polynomial by pivoted Householder QR. The window is odd,
at least three samples and no longer than the row. The polynomial degree is less
than the window size and the derivative order does not exceed the degree. At the
edges, the nearest complete window is fitted and evaluated at the requested
sample. This is the interpolation edge convention, rather than zero-padding.
The local variable is scaled before fitting to reduce Vandermonde conditioning.

The physical axis must be uniformly spaced: successive intervals must agree to
relative tolerance `1e-7`. If the fitted polynomial coefficient at derivative
order `d` is `c_d`, the derivative is `d! c_d / h^d`, with `h` the scaled window
unit in physical coordinates. Thus a first derivative has units of amplitude per
axis unit. Resample explicitly if the original axis is uneven. High-degree local
fits may be rank deficient and return `ITA_RANK`.

## Baselines

`ita_baseline` returns the estimated baseline, while `ita_baseline_correct`
returns the signed difference `X-baseline`. Pass a null axis to use sample
indices. A supplied axis must be finite and strictly increasing. Both calls use
`ita_baseline_options`; `ita_baseline_default()` selects AsLS with `lambda=1e5`,
`asymmetry=.01`, and a maximum of 100 iterations. Reports, if requested, have
one entry per input row.

### Penalised baselines

#### Asymmetric least squares

For a row `y`, AsLS minimises

\[
 Q(b)=\sum_j \rho_p(y_j-b_j)+\lambda\sum_{j=0}^{n-3}
 (b_j-2b_{j+1}+b_{j+2})^2,\qquad
 \rho_p(r)=\begin{cases}p r^2&r>0\\(1-p)r^2&r\leq0.\end{cases}
\]

The second differences are on **channel indices**, as in the supported Specimage
implementation. Supplying an uneven physical axis does not change this penalty.
Resample first if physical curvature rather than index curvature is intended.
No boundary anchoring or implicit zero endpoint is added. Positive observation
weights make the system invertible even though the penalty has a two-dimensional
null space. Equal residuals receive weight `1-p`, including constant signals.

Starting with all observation weights equal to one, each iteration solves
`(W + lambda D' D)b = Wy` and updates the sign-dependent weights. The system is
pentadiagonal; a band-two `LDL'` factorisation uses linear storage and linear time
per iteration. No general sparse package or dense inverse is used.

`report.objective` is the full asymmetric sum of squares plus the roughness
penalty, in squared amplitude units. `control.abs_tol > 0` stops when that
objective is at most `abs_tol`. `control.rel_tol > 0` stops when the maximum
baseline change is at most `rel_tol` times the preceding baseline's maximum
absolute magnitude. A full iteration is performed before either check. The
relative check starts after the second iteration. A detected objective increase
larger than `1e-8*max(1, previous objective)` reports `ITA_INCREASE`, never
convergence. Extreme `lambda` values can cause finite-precision factorisation
failure; `ITA_NUMERIC` reports this rather than silently changing the penalty.

#### Adaptive reweighting
arPLS and airPLS reuse the banded Whittaker solve with weights that depend on residual magnitude. Start with unit weights. Both use the same channel-index second differences as AsLS. For a penalised baseline, the smoothness parameter must be positive. `ita_baseline_options_for(ITA_BASELINE_ARPLS)` and `ita_baseline_options_for(ITA_BASELINE_AIRPLS)` initialise `lambda=1e5` and `control={50,0,1e-3}`.

arPLS estimates the mean $m$ and sample standard deviation $s$ of the strictly negative residuals $r=y-b$. For positive spread the new weight is $1/[1+\exp(2(r+m)/s-4)]$. Residuals above the noise scale contribute progressively less to the baseline. If the spread is zero, the implementation uses the limiting step with the logistic's value at equality. With no negative residuals it keeps the weights. The absolute tolerance bounds the Euclidean norm of the change in weights and the relative tolerance scales that bound by the preceding weight norm. The report records the weighted sum of squared residuals plus the curvature penalty for the last solved weights.

airPLS calculates the negative-residual mass $a$, the sum of $-r$ for strictly negative residuals. It stops if $a=0$, if the absolute tolerance is met, or when $a$ divided by the input row's L1 norm meets the relative tolerance. Otherwise at iteration $t$, negative residuals receive weight $\exp(t(-r)/a)$ and other weights are zero. Both endpoints receive $\exp(-t q/a)$, where $q$ is the smallest magnitude among the negative residuals. This uses the authors' correction for the exponent sign on interior weights and the endpoint convention in their reference implementation. Itauba rescales the entire next weighted system, including its penalty, to avoid overflow. The report objective is $a$, in amplitude units.

Both adaptive methods return an exactly affine row directly. An iteration limit returns the last solved baseline or signed correction with `ITA_CONVERGENCE`. If an updated weight system becomes numerically unusable after a successful solve, the same status retains the previous solved row with reason `ITA_STOP_NUMERIC`. An initial solve without any usable row returns `ITA_NUMERIC`. Adaptive objectives depend on the latest weights or residuals. Inspect the per-row stopping reason and the corrected spectra when tuning smoothness. See [the spectral tutorial](spectral-tutorial.md) for an arPLS fit with known synthetic baseline. [Baek et al.](https://doi.org/10.1039/C4AN01061B) · [Zhang et al.](https://doi.org/10.1039/B922045C) · [Authors' airPLS correction and endpoint convention](https://github.com/zmzhang/airPLS/issues/8)

### Iterative polynomial clipping

A polynomial is fitted by pivoted QR on a physical axis scaled to `[-1,1]`.
Initially the target is the original row. After each fit, the target for the next
fit is `min(original, fitted baseline)` point by point. This is an iterative
clipping heuristic for positive peaks, not a probabilistic baseline model or a
global optimiser of a stated residual loss. A degree at least `cols` is invalid;
a numerically rank-deficient design returns `ITA_RANK`.

Its absolute stopping tolerance is the maximum baseline change in amplitude
units. Its relative tolerance divides that quantity by the preceding baseline's
maximum absolute magnitude. `report.objective` records the ordinary residual
sum of squares against the original row for interpretation; this quantity need
not decrease as peaks are removed and is not used to claim convergence.

### Lower-hull rubberband and morphological opening

Rubberband forms the lower convex hull in `(physical coordinate, intensity)` and
linearly interpolates between its vertices. It includes the two endpoints. A
positive peak above a straight baseline is removed; a genuine concave background
need not be recovered by a convex envelope.

Opening takes a sliding minimum followed by a sliding maximum, with an odd
window between three samples and the full row length. The window is in sample
indices. End neighbourhoods are truncated, equivalent to extending endpoint
values for these flat min/max operations. Subtracting this opening is a white
top-hat transformation. The implementation is direct `O(cols*window)` per row;
very wide windows are a possible target for a deque implementation.

Both methods are direct calculations and report `ITA_STOP_DIRECT`, zero
iterations and the residual sum of squares. For iterative methods a finite
`max_iter` is mandatory. Zero tolerances disable those stopping tests. An
iteration limit returns `ITA_CONVERGENCE` with the last allocated result and
`ITA_STOP_LIMIT`. An unacceptable AsLS increase similarly retains the result.
Across several rows, any increase takes precedence over a limit in the aggregate
status; row-specific reports retain the details. Numerical/allocation errors
discard the entire matrix. Other allocating transformations return no partial
output on failure.

## Spike detection and repair

`ita_despike` returns both an independently allocated corrected matrix and a
`rows*cols` byte mask. Destroy the mask with `ita_free`. It detects positive
outliers above a local running median. The robust noise scale is

\[
 \max\{1.4826\,\operatorname{MAD}(\Delta y)/\sqrt2,
       10^{-10}\max(1,\max_j|y_j|)\}.
\]

Candidates exceed `threshold` times this scale. Only contiguous candidate runs
of at most `max_width` samples, bracketed by unflagged samples, are repaired.
Endpoint candidates remain unchanged. Linear interpolation uses physical
coordinates when supplied. The mask marks repaired locations, not every
candidate. The running median uses endpoint repetition. This deterministic
detector can mistake narrow genuine peaks for spikes; inspect its mask. Negative
spikes and acquisition-specific detectors remain future work.

## Background correction

`ita_subtract_percentile` subtracts a separately estimated across-observation
quantile at each variable. Its probability `q` lies in `[0,1]`; `q=0` subtracts
the minimum. Quantiles linearly interpolate sorted order statistics at position
`q*(rows-1)`. The estimate is acquisition dependent: the minimum is not inherently
a pure physical background, and negative residuals are preserved.

`ita_emsc` fits each row as

\[
 y_j = a r_j + \sum_{h=0}^{d} c_h u_j^h + e_j,
 \qquad u_j=2(t_j-t_0)/(t_{n-1}-t_0)-1,
\]

and returns `(y-polynomial)/a`. The reference has `cols` entries; a null
reference selects the across-observation mean. A null axis uses indices. The
reference and polynomial must be linearly distinguishable: pivoted QR detects
rank deficiency without fitting normal equations. A fitted reference amplitude
with magnitude at most `64*DBL_EPSILON` returns `ITA_NUMERIC`. A signed amplitude
is allowed; its scientific interpretation is the caller's responsibility.

`ita_median_polish` alternately removes row and column medians. The owned
`ita_polish` result contains `row_effects[rows]`, `column_effects[cols]`, a
residual matrix, and a stopping report. At every completed iteration,

\[
 X_{ij}=\text{row\_effects}_i+\text{column\_effects}_j+\text{residual}_{ij}.
\]

The overall level is absorbed in the effects; no intercept is lost. Effects
are not uniquely identified without an additional centring convention. Its
objective is the residual absolute sum in amplitude units. `abs_tol` bounds
the largest median removed in one iteration; `rel_tol` bounds the non-negative
relative reduction in that objective. An increase greater than
`1e-10*max(1, preceding objective)` reports `ITA_INCREASE`. A limit retains the
reconstructible output and returns `ITA_CONVERGENCE`. Destroy it with
`ita_polish_free`.

`ita_local_background` accepts arbitrary per-observation neighbour indices and
non-negative weights. Each row's weights are normalised internally, and the
weighted mean of its neighbour signals is subtracted with explicit non-negative
`strength`. A null weight array uses equal weights. Every row needs positive
total weight. Neighbours index the original input matrix; corrected values are
never reused as backgrounds for subsequent rows.

`ita_local_background_coords` constructs these lists from a finite
`rows*dimensions` Euclidean coordinate matrix and an explicit background mask.
One coordinate may represent time; several may represent a spatial or other
metric domain. It chooses `k` marked observations by distance with deterministic
index tie-breaking. Weighting is equal or inverse-distance. If selected
neighbours are coincident, they share all weight and non-coincident neighbours
receive zero weight. Self-neighbours are allowed when the observation is marked
as background. The search is brute-force and suitable for modest row counts;
large applications should supply externally calculated neighbours. Coordinate
units and scale determine the Euclidean metric, so mixed physical units must
be scaled deliberately.

## Mathematical references and provenance

These routines are original C implementations from the mathematical definitions.
Specimage's supported functions and migration notes were inspected as behavioural
references; their source was not copied. Curupixa's current module conventions
informed the header layout, ownership and status interface. The numerical core
links the Curupixa foundation.

- Savitzky, A. and Golay, M.J.E. (1964). Smoothing and differentiation of data by
  simplified least squares procedures. *Analytical Chemistry* 36, 1627–1639.
  [doi:10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
- Eilers, P.H.C. and Boelens, H.F.M. (2005). *Baseline correction with asymmetric
  least squares smoothing*. Leiden University technical report. The second
  differences and asymmetric quadratic criterion are the relevant definitions.
- Baek, S.-J., Park, A., Ahn, Y.-J. and Choo, J. (2015). Baseline correction using asymmetrically reweighted penalized least squares smoothing. *Analyst* **140**, 250–257. [DOI 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B)
- Zhang, Z.-M., Chen, S. and Liang, Y.-Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. *Analyst* **135**, 1138–1146. [DOI 10.1039/B922045C](https://doi.org/10.1039/B922045C)
- Lieber, C.A. and Mahadevan-Jansen, A. (2003). Automated method for subtraction of
  fluorescence from biological Raman spectra. *Applied Spectroscopy* 57,
  1363–1367. [doi:10.1366/000370203322554518](https://doi.org/10.1366/000370203322554518).
  The clipping routine here is a simple explicitly documented iteration; it does
  not claim to reproduce every variant in that literature.
- Andrew, A.M. (1979). Another efficient algorithm for convex hulls in two
  dimensions. *Information Processing Letters* 9, 216–219.
  [doi:10.1016/0020-0190(79)90072-3](https://doi.org/10.1016/0020-0190(79)90072-3).
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
  Only the one-dimensional flat opening definition is required here.
- Martens, H. and Stark, E. (1991). Extended multiplicative signal correction and
  spectral interference subtraction. *Journal of Pharmaceutical and Biomedical
  Analysis* 9, 625–635.
  [doi:10.1016/0731-7085(91)80188-F](https://doi.org/10.1016/0731-7085(91)80188-F).
- Tukey, J.W. (1977). *Exploratory Data Analysis*. Addison-Wesley. Median polish.

The numerical primitives are shared with Curupixa's MIT foundation. These citations
attribute mathematical methods and do not imply permission to copy unrelated
software implementations.
