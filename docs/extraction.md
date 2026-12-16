# Vertex component analysis and iterative purity extraction
VCA returns exactly the requested number of observed rows. FIPPI grows a candidate set from a starting count. Both use the same result type and release function as the other selectors. [Observed components](analysis.md#observed-components) · [Model catalogue](models.md)

## Vertex component analysis
For $k$ linearly independent source spectra in the columns of $M$, VCA uses the model
$$
x_i=\gamma_i M a_i+\epsilon_i,
\qquad a_i\geq0,\quad \mathbf1^Ta_i=1,\quad \gamma_i>0.
$$
The high-SNR projection accounts for positive illumination factors $\gamma_i$. Recovering the actual sources requires pure observations at the vertices. The caller can choose either projection or use automatic selection. Defaults use seed zero and at most 100 SVD sweeps with relative tolerance `8*DBL_EPSILON`.

### SNR estimate and branch choice
After scaling the data by the maximum absolute entry, let $\mu$ be the column means and $s_r$ the centred singular values. With $p$ variables, the power estimates and estimated SNR are
$$
P_y=\frac1n\sum_i\lVert x_i\rVert^2,
\qquad P_x=\lVert\mu\rVert^2+\frac1n\sum_{r=1}^{k}s_r^2,
\qquad \widehat{\mathrm{SNR}}=10\log_{10}\frac{P_x-(k/p)P_y}{P_y-P_x}.
$$
The automatic branch is low below $15+10\log_{10}(k)$ dB and high otherwise. A projection residual within `128*DBL_EPSILON` of the power scale gives infinite SNR. This includes a full channel subspace, which leaves no orthogonal dimension for estimating noise. Non-positive signal power with positive noise gives negative infinity. A materially negative noise power gives `ITA_NUMERIC`. Diagnostics give the estimate, threshold, selected branch and last SVD report even when the branch is supplied explicitly.

### Low-SNR affine projection
The low-SNR branch uses the first $k-1$ centred PCA scores $z_i$ and lifts the simplex into $k$ dimensions.
$$
y_i=\begin{bmatrix}z_i/c\\1\end{bmatrix},
\qquad c=\max_i\lVert z_i\rVert.
$$
It needs affine rank $k-1$. A singular value at most `1e-12` times the largest counts as zero.

### High-SNR projective projection
The high-SNR branch takes the first $k$ uncentred scores $z_i$ with mean $u$. The projection sends positive rays to the hyperplane $u^Ty_i=1$.
$$
y_i=\frac{z_i}{u^Tz_i}.
$$
It needs linear rank $k$ and each denominator must exceed `128*DBL_EPSILON*||u||*||z_i||`. A projection near or beyond the pole returns `ITA_NUMERIC`. VCA scales the projected coordinates by their common maximum magnitude before selecting vertices.

### Orthogonal vertex selection
VCA projects a Gaussian direction orthogonally to the selected vertices, starting with the last coordinate axis as an auxiliary constraint. It selects the unused row with the greatest absolute projection and breaks ties by row order. It uses two orthogonalisation passes and up to 64 attempts per direction. Numerically unresolved vertices return `ITA_RANK` and failure to obtain a finite search direction returns `ITA_NUMERIC`.

The successful report gives the selection count, `ITA_STOP_DIRECT` and the last absolute projection magnitude in scaled coordinates. A one-component selection reports the squared norm of the chosen row on scaled data. An inner SVD limit returns `ITA_CONVERGENCE` with null output.

## Deterministic iterative pixel purity variant
`ita_fippi` uses an ATGP-seeded variant of Chang and Plaza's iterative purity approach. Choose `initial_components` and any whitening or dimension reduction before calling it.

1. Select the initial rows with ATGP.
2. Project all observations onto each current candidate row. Count both extremes for each direction, breaking ties by row order.
3. Append newly found rows in increasing index order. Use them as directions in the next sweep.

With input rows `(3,0)`, `(0,2.5)`, `(-1,1)` and `(1,1)`, one seed selects the first row. Its direction finds the third row. That direction finds the second row in sweep two. Sweep three adds no rows. The final candidate set can exceed the seed count, as in this example. Common scaling limits arithmetic overflow and preserves extrema. Rescaling rows individually can change the geometry.

### Stopping and returned state
The default stops when the set stops growing or after 1000 sweeps. Positive absolute tolerance bounds new candidates per sweep. Relative tolerance divides new candidates by the count at the start of the sweep. The report gives the sweep count and final candidate count, with `ITA_STOP_RELATIVE` at the exact fixed point. A sweep limit returns `ITA_CONVERGENCE` and the current set. The `n` extreme counts come from the final completed sweep and sum to twice the number of directions it used.

## Validation and provenance
Tests cover both VCA branches, positive illumination, known low SNR and projection poles. The FIPPI tests check the example above, including the intermediate state at a sweep limit. See [validation](validation.md) and [provenance](provenance.md).

- Nascimento, J. M. P. and Bioucas-Dias, J. M. (2005). Vertex component
  analysis: a fast algorithm to unmix hyperspectral data. *IEEE Transactions
  on Geoscience and Remote Sensing*, 43(4), 898–910.
  DOI: [10.1109/TGRS.2005.844293](https://doi.org/10.1109/TGRS.2005.844293).
- Chang, C.-I. and Plaza, A. (2006). A fast iterative algorithm for
  implementation of pixel purity index. *IEEE Geoscience and Remote Sensing
  Letters*, 3(1), 63–67.
  DOI: [10.1109/LGRS.2005.856701](https://doi.org/10.1109/LGRS.2005.856701).
