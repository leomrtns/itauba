# Matrix analysis and component extraction
See the [model catalogue](models.md) for the common C and Python entry points. Examples on this page use the typed functions in `<itauba/analysis.h>`.

## Principal components
`ita_pca` fits a thin singular-value decomposition after subtracting the column means $\mu$.
$$
X-\mathbf 1\mu^T=U\operatorname{diag}(s)V^T.
$$
For $k$ components, scores are the first $k$ columns of $U\operatorname{diag}(s)$, and loadings are the first $k$ rows of $V^T$. The explained variance ratio $s_i^2/\sum_j s_j^2$ uses the full singular spectrum. Constant inputs give zero ratios. Rank-deficient inputs are valid. Component signs are arbitrary, and repeated singular values permit more than one basis.

`ita_pca_transform` projects new observations using the training mean and loadings. `ita_pca_reconstruct` multiplies scores by loadings and adds the training mean. Pass `NULL` scores to reconstruct the training data. Keeping all thin components reconstructs the input up to round-off. Interpret the physical sources or background separately from the retained or discarded variation.

The scaled Jacobi SVD reports the maximum absolute normalised column correlation. Columns with norm at most `4*DBL_EPSILON*||scaled_input||_F` are deflated and have zero singular values. The default control allows 100 sweeps and uses relative tolerance `8*DBL_EPSILON`. Absolute and relative tolerances bound the reported correlation, subject to a round-off floor. A sweep limit returns `ITA_CONVERGENCE` with a null result.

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
All selectors return copies of observed rows and their distinct, zero-based indices. Read the count from `result->signals->rows` and release the result with `ita_extract_free`. Extreme rows can represent artefacts, outliers or mixtures. For a single component the methods select the row with the largest Euclidean norm, breaking ties by row order. VCA and FIPPI require a nonzero input for this shortcut. [VCA and FIPPI](extraction.md)

### N-FINDR
For each start, N-FINDR chooses $k$ rows in the first $k-1$ centred PCA directions. If the seeded random start is degenerate, it greedily adds independent affine residual directions from the first vertex. Each sweep tests replacements one vertex at a time, accepting increases beyond round-off. For projected rows $z_i$, the volume is
$$
V=\frac{\left|\det\begin{bmatrix}
1&z_{i_1}^T\\\vdots&\vdots\\1&z_{i_k}^T
\end{bmatrix}\right|}{(k-1)!}.
$$
The search compares log determinants after scaling each score column by its singular value. The report restores the original PCA-space scale and factorial. It records the winning start's sweep count and log volume. Multiple starts reduce sensitivity to initialisation.

The method accepts $1\le k\le\min(n,p+1)$ and requires affine rank $k-1$. A singular value at most `1e-12` times the largest counts as zero. Defaults are four starts, 100 sweeps per start and relative volume tolerance `1e-12`. Absolute tolerance bounds log-volume gain. Relative tolerance bounds fractional volume gain. A sweep without exchanges ends the search even with both tolerances disabled. An exchange limit returns a usable simplex with `ITA_CONVERGENCE` and `ITA_STOP_LIMIT`. An inner SVD limit returns `ITA_CONVERGENCE` with null output.

### ATGP
ATGP is deterministic. It starts with the greatest-energy row, then chooses rows with the largest energy outside the selected linear span. It requires $k\le\min(n,p)$ and linear rank $k$. Candidate energy at or below `1e-24` times the initial maximum counts as zero. The report records selection steps and residual energy after scaling the input by its maximum absolute entry.

### PPI
For $k>1$, PPI centres the input and uses thin PCA coordinates. It requires nonconstant data. Each seeded Gaussian direction gives one count to the row at each projection extreme. The `n` counts sum to twice `options.projections`. PPI returns the $k$ rows with the largest counts, breaking ties by row order. Zero-count rows can appear when fewer than $k$ rows received a count. The report gives the number of projections and largest count.

## Band integration and distances
`ita_band_integral` integrates each piecewise-linear row between the requested band endpoints inside a strictly increasing axis. It supports uneven spacing. Set `subtract_line` to remove the straight line joining the interpolated endpoints. Output units are signal amplitude times axis units.

`ita_distance` compares two vectors. Euclidean distance uses signal units. Spectral angle (SAM) uses radians. Cosine distance is $1-a^Tb/(\lVert a\rVert\lVert b\rVert)$ and requires nonzero norms. Correlation distance applies the same formula after centring each vector and requires nonconstant inputs.

Spectral information divergence (SID) uses the sum of the two directed Kullback–Leibler divergences after normalising non-negative vectors with positive totals. A positive probability opposite an exact zero gives infinity. `ita_entropy` gives Shannon entropy in nats for each row of non-negative contributions. A zero-total row has undefined composition and gives `NaN`.

## Ordered observations
`ita_block_average` averages consecutive rows in complete blocks. The caller chooses whether to drop an incomplete last block or return an error. `ita_autocorrelation` returns the biased sample autocorrelation for lags zero through `max_lag` in each column.
$$
\widehat\rho_j(h)=
\frac{\sum_{i=0}^{n-h-1}(X_{ij}-\bar X_j)(X_{i+h,j}-\bar X_j)}
{\sum_{i=0}^{n-1}(X_{ij}-\bar X_j)^2}.
$$
Constant columns return `NaN`. `ita_lag_distances` averages Euclidean, cosine or correlation distances between pairs of rows for lags one through `max_lag`. Lags count rows, so use a regularly sampled sequence.

## References and provenance
Itauba implements these methods in C and uses the Curupixa foundation for SVD. See [validation](validation.md) for analytic and independent comparisons, and [provenance](provenance.md) for source and licence details.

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
