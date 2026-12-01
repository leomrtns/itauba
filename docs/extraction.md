# Vertex component analysis and iterative purity extraction

`include/itauba/analysis.h` declares all five matrix-general extractors. This
guide describes VCA and iterative FIPPI alongside the methods covered in
[analysis.md](analysis.md). Inputs are ordinary row-major `n*p` arrays with
observations in rows. Selected signals are independently owned copies of
original observed rows, with zero-based observation indices. They can therefore
be used as initial references without an image object or spatial coordinates.

Both calls return `ita_extract_result`, destroyed with `ita_extract_free`.
VCA returns exactly the requested number of distinct indices. The iterative
purity method returns a candidate set whose size can exceed its initial
component count; inspect `result->signals->rows` before reading its indices.
Neither method establishes that its selected observations are physically pure
or that the requested dimension is scientifically correct. Outliers, noise and
baseline artefacts can all be extreme observations.

## Vertex component analysis

`ita_vca` implements the linear-subspace and projective geometry of Nascimento
and Bioucas-Dias (2005). Its usual model is

\[
x_i=\gamma_i M a_i+\epsilon_i,
\qquad a_i\geq0,\quad \mathbf1^Ta_i=1,\quad \gamma_i>0,
\]

with `k` linearly independent source signals in the columns of `M`. The
illumination factor \(\gamma_i\) is optional scientifically, but motivates the
high-SNR projective normalisation. The pure-observation assumption requires
some observations to contain a single source. Identifying a vertex when that
assumption fails does not recover an absent pure source.

The public options contain a local seed, an automatic/low/high branch selector
and independent SVD stopping controls. Defaults are seed zero, automatic branch
selection and at most 100 Jacobi SVD sweeps at relative orthogonality tolerance
`8*DBL_EPSILON`. `ita_vca_diagnostics` reports the estimated SNR, branch
threshold, selected branch and final inner-decomposition report. The routines
do not consult the process-global random state.

### SNR estimate and branch choice

The implementation first divides all entries by a common positive scale to
avoid overflow. This does not affect the selected observations or SNR. Let
\(\mu\) be the observation mean, let \(s_r\) be the singular values of the
centred scaled matrix, and let `p` be the channel count. The power estimates
are

\[
P_y=\frac1n\sum_i\|x_i\|^2,
\qquad P_x=\|\mu\|^2+\frac1n\sum_{r=1}^{k}s_r^2,
\]

\[
\widehat{\mathrm{SNR}}=10\log_{10}
\frac{P_x-(k/p)P_y}{P_y-P_x}.
\]

The automatic branch threshold is \(15+10\log_{10}(k)\) dB. This estimate assumes
the signal-subspace/noise picture underlying VCA; it is not a general
likelihood-based estimate of an arbitrary noise process. When the projection
residual is within `128*DBL_EPSILON` of the total power scale, the estimate is
positive infinity and the high-SNR branch is selected. This includes retaining
the full channel subspace: no orthogonal noise dimension is then available to
estimate noise, so infinity must not be interpreted as proof of noise-free
measurements. A non-positive estimated signal power with positive noise gives
negative infinity and the low-SNR branch. A materially negative noise estimate
is a numerical error.

Explicit branch selection is available for sensitivity checks. It does not
make the model assumptions true. Diagnostics still provide the automatic SNR
estimate so that the override is visible to the caller.

### Low-SNR affine projection

Let \(z_i\in\mathbb R^{k-1}\) be centred PCA scores. This branch constructs

\[
y_i=\begin{bmatrix}z_i/c\\1\end{bmatrix},
\qquad c=\max_i\|z_i\|.
\]

The affine lift represents a `k`-vertex simplex in `k` dimensions while
preserving its projected affine geometry. It requires numerical affine rank
at least `k-1`. Retained singular values at most `1e-12` times the leading
singular value are treated as absent. Its fixed last coordinate supplies the
initial auxiliary direction in the vertex search.

### High-SNR projective projection

This branch takes the leading `k` right singular vectors of the **uncentred**
matrix and projects observations into that linear subspace. Calling the
projected rows \(z_i\) and their mean \(u\), it constructs

\[
y_i=\frac{z_i}{u^Tz_i}.
\]

This puts positive rays on the common affine hyperplane \(u^Ty_i=1\), removing
positive illumination factors in the ideal conic mixture model. The matrix
must have numerical linear rank at least `k`. Every denominator must exceed
`128*DBL_EPSILON*||u||*||z_i||`; crossing or approaching the projection pole,
including a zero row, returns `ITA_NUMERIC`. An arbitrary signed matrix may
violate this condition even if it has full rank. Use the affine branch only
when that branch's own affine model is appropriate. No clipping or shifting
is used to manufacture a valid geometry.

The projective coordinates are finally divided by a common maximum magnitude
to avoid overflow in subsequent calculations. This common scaling does not
change vertex selection.

### Orthogonal vertex selection

For the first vertex, a Gaussian direction is projected orthogonally to the
auxiliary last-coordinate unit vector. For subsequent vertices, it is
projected orthogonally to the span of previously selected projected vertices.
The row with greatest absolute projection is selected. Its original index
must differ from every previously selected index. Ties use the smaller row
index.

The implementation builds an orthonormal basis with two orthogonalisation
passes, avoiding a repeatedly calculated pseudoinverse. A direction with
numerically zero orthogonal part is redrawn, with a hard limit of 64 attempts
per vertex. Failure to obtain a finite direction returns `ITA_NUMERIC`;
insufficient independent projected geometry returns `ITA_RANK`. This finite
retry bound is an internal numerical safeguard, not an iterative optimiser
or MCMC convergence criterion.

For `k=1`, there is no simplex direction to find; the call selects the
non-zero observation with greatest Euclidean norm directly. This explicit
single-component convention is shared with the other extractors. A zero
matrix returns `ITA_RANK`.

The result report has `ITA_STOP_DIRECT`, `k` selection steps and the absolute
projection magnitude at the final step on the internally scaled projected
coordinates. That dimensionless objective describes the final geometric
selection, not an optimisation residual. The SVD report in the diagnostics
has its own dimensionless orthogonality objective and finite sweep bound.
An exhausted inner SVD returns `ITA_CONVERGENCE` and a `NULL` extraction
result; it has not completed vertex selection.

## Deterministic iterative pixel purity variant

`ita_fippi` implements an explicitly specified ATGP-seeded, deterministic
skewer-closure variant of the fast iterative pixel purity approach of Chang
and Plaza (2006). The name "pixel" is historical: rows may be time-series
observations, spectra or any other ordinary vectors. This is an iterative
data-derived-skewer algorithm; it is not random PPI with a different name.

The full published workflow discusses dimension estimation and data
preparation. Itauba leaves these scientific decisions explicit: the caller
supplies `initial_components`, and no HFC virtual-dimension estimate, noise
covariance estimate or implicit noise whitening is imposed. If a noise model
justifies whitening or a reduced signal subspace, prepare that ordinary
matrix explicitly, while retaining the map to the original observations.
The following precise variant is what the C call implements and tests.

1. Apply ATGP to choose `initial_components` linearly independent observed
   rows, establishing the initial candidate set \(C_0\). ATGP controls and
   its `1e-12` relative residual-norm rank threshold are described in
   [analysis.md](analysis.md). For one seed, use the greatest-energy row.
2. At iteration \(h\), treat each row indexed by \(C_h\) as a projection
   skewer. Project **all** observations onto each skewer and count the
   observation attaining its minimum and maximum. Equal projections choose
   the lowest index. Unit skewer normalisation is unnecessary because it
   cannot change these extremes.
3. Form \(E_h\), the observations attaining at least one extreme, and set
   \(C_{h+1}=C_h\cup E_h\). Append newly discovered indices in increasing
   observation order. New candidates become skewers in the following sweep,
   keeping each sweep well-defined.
4. Continue until the candidate set stops changing, a configured tolerance
   applies, or the finite outer iteration limit is reached.

For example, the four rows `(3,0)`, `(0,2.5)`, `(-1,1)` and `(1,1)` start
with the first row as the greatest-energy skewer. Its projection discovers
the third row. In the second sweep, the third row's direction discovers the
second row. The third sweep adds no candidates. This produces three
candidates from one initial seed, a genuinely iterative outcome with no
random directions.

The candidate union grows monotonically and can contain an initial ATGP row
that is not subsequently extreme. Consequently this API returns a **candidate
set**, not a promise of exactly `initial_components` pure sources. A final
count greater than the seed count is expected. Further pruning or constrained
fitting is a separate scientific decision. Dot products use a common scaling
of the input, preserving extrema while limiting overflow. Amplitude and
preprocessing choices affect skewer geometry; FIPPI is not generally invariant
to independently rescaling observations.

### Stopping and returned state

The default outer bound is 1000 complete sweeps, with both tolerances zero.
Zero tolerances disable approximate stopping, but an unchanged candidate set
still establishes the exact discrete fixed point. As at least one candidate
is added by every nonterminal default sweep, the candidate set also gives a
finite bound in terms of the observation count.

`control.abs_tol` bounds the number of newly added candidates per sweep,
in units of observations. `control.rel_tol` bounds this count divided by
the number of candidates at the start of the sweep. Positive tolerances can
stop before exact closure and should be chosen with that interpretation.
The report distinguishes `ITA_STOP_ABSOLUTE`, `ITA_STOP_RELATIVE` and
`ITA_STOP_LIMIT`; an exact unchanged set uses `ITA_STOP_RELATIVE` even when
the approximate relative threshold is disabled. The objective is the final
candidate count, a discrete set-size diagnostic rather than RSS.

An outer limit returns `ITA_CONVERGENCE` and an allocated current candidate
set. The associated `counts` array has `n` entries from the final completed
sweep. Its sum is twice the number of skewers at that sweep's start; after
a sweep that discovered new rows, this can be smaller than twice the final
candidate count. Other failures return a `NULL` result. Input and returned
signals remain independently owned throughout.

## Validation and provenance

The C tests use a triangle with known barycentric interior points to check
both VCA branches, a positively illuminated cone to check projective
invariance, and isotropic variation with independently calculated SNR
`10*log10(24)` to exercise automatic low-SNR selection. They check exact
original-row ownership, unique indices, seeded reproducibility, rank errors,
projection poles, dimensions and SVD iteration limits. FIPPI is checked
against the hand-calculated three-sweep example above, including its
candidate-count change, final extreme counts and intermediate iteration-limit
state. Independent Python checks exercise the geometry separately.

The source is an original C implementation of the equations and algorithms
described here. The supported Specimage package and migration notes were
inspected for current semantics; its archived VCA routines and third-party
FIPPI implementation were not translated or incorporated. In particular,
there is no copied GPL implementation or dependency. No statement of
scientific validation is inferred from the archived experiments.

- Nascimento, J. M. P. and Bioucas-Dias, J. M. (2005). Vertex component
  analysis: a fast algorithm to unmix hyperspectral data. *IEEE Transactions
  on Geoscience and Remote Sensing*, 43(4), 898–910.
  DOI: [10.1109/TGRS.2005.844293](https://doi.org/10.1109/TGRS.2005.844293).
- Chang, C.-I. and Plaza, A. (2006). A fast iterative algorithm for
  implementation of pixel purity index. *IEEE Geoscience and Remote Sensing
  Letters*, 3(1), 63–67.
  DOI: [10.1109/LGRS.2005.856701](https://doi.org/10.1109/LGRS.2005.856701).

These bibliographic records identify the mathematical methods. Publisher-link
verification during this cloud session was blocked by the network policy
(HTTP 403), including the permitted retry; the documentation does not claim
that a publisher full text was retrieved or that this specified FIPPI variant
duplicates every preprocessing and dimension-selection step of that paper.
