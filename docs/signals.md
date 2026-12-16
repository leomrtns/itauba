# Signal transformations and correction
Use [the model request](models.md) to switch methods, or call the typed functions in `itauba/signal.h`. Pass finite row-major data with one signal per row and one sample per column. A single time series has one row. Release each returned matrix with `ita_matrix_free`. Signed corrections preserve negative residuals.

For local smoothing on an uneven axis, see [LOWESS and splines](smoothing.md). For an example of baseline correction before unmixing, see [the spectral tutorial](spectral-tutorial.md).

## Normalisation
`ita_normalise` allocates a result. Use `ita_normalise_into` with a separate `rows*cols` output buffer to reuse storage. The buffer may hold partial results on failure.

| Method | Operation on each row |
|---|---|
| Area | Divide by the signed trapezoidal integral on a strictly increasing axis of at least two samples |
| Sum | Divide by the signed sum |
| Mean | Divide by the signed arithmetic mean |
| Vector | Divide by the Euclidean norm |
| Range | Subtract the minimum and divide by the range |
| Zero | Subtract the minimum |
| Z-score | Subtract the mean and divide by the population standard deviation |

Constant rows become zero under range and z-score normalisation. An all-zero row stays zero. If signed values in a non-zero row cancel to an area, sum or mean of zero, the call returns `ITA_NUMERIC`. A small non-zero divisor can amplify measurement errors.

## Resampling, differences and Savitzky–Golay filtering
`ita_resample` linearly interpolates on a finite strictly increasing axis. Keep the requested grid strictly increasing and inside the measured interval.

`ita_difference` returns the `cols-1` adjacent differences in amplitude units. Use interval midpoints when you need coordinates for the differences.

`ita_savgol` smooths or differentiates a signal on a uniform physical grid. Successive intervals must agree to relative tolerance `1e-7`. The window must be odd, between three and `cols`. Use a polynomial degree below the window size and a derivative order at most the degree.

The fit uses pivoted QR on a scaled coordinate. At each edge, evaluate the polynomial from the nearest complete window at the requested sample. The derivative of order $d$ has units of amplitude per axis unit to the power $d$. For coefficient $c_d$ in the scaled window coordinate and scale $h$, its value is $d!c_d/h^d$. A rank-deficient fit returns `ITA_RANK`.

## Baselines
Call `ita_baseline` for the estimated baseline or `ita_baseline_correct` for the signed difference $X-b$. Use `ita_baseline_options_for(method)` to initialise method settings. The axis may be null to use sample indices, otherwise it must be finite and strictly increasing. Only polynomial clipping and rubberband use physical spacing.

The optional reports have one entry per row. Iterative methods require a positive pass limit. Zero disables a tolerance test. A limit returns `ITA_CONVERGENCE` with reason `ITA_STOP_LIMIT` and the last solved result. The same status with `ITA_STOP_NUMERIC` can accompany a usable adaptive result. An AsLS increase takes precedence over both retained non-convergence statuses. Other failures, including an unrepresentable signed subtraction, discard the matrix.

### Penalised baselines
For all three penalised methods, start with unit weights and solve $(W+\lambda D^\mathsf{T}D)b=Wy$ before updating the weights. Here $D$ takes second differences in channel indices and $\lambda>0$. The banded factorisation uses linear storage and linear work per pass. If physical spacing matters for the penalty, resample to a uniform grid first.

#### Asymmetric least squares
AsLS minimises
$$
Q(b)=\sum_j \rho_p(y_j-b_j)+\lambda\sum_{j=0}^{n-3}(b_j-2b_{j+1}+b_{j+2})^2,\qquad
\rho_p(r)=\begin{cases}p r^2&r>0\\(1-p)r^2&r\leq0.\end{cases}
$$
The weights are $p$ above the baseline and $1-p$ at or below it. Positive weights anchor the affine null space of the penalty. The defaults are `lambda=1e5`, `asymmetry=.01` and `control={100,0,1e-8}`.

The report records $Q(b)$ in squared amplitude units. The absolute tolerance bounds $Q(b)$. Starting at the second pass, the relative tolerance bounds the largest fitted change divided by the previous maximum absolute fit. An objective increase above `1e-8*max(1, previous objective)` returns the last result with `ITA_INCREASE`.

#### Adaptive reweighting
arPLS and airPLS default to `lambda=1e5` and `control={50,0,1e-3}`. They return exactly affine rows directly. If new weights make a solve unusable, they retain the previous solved baseline with `ITA_CONVERGENCE` and reason `ITA_STOP_NUMERIC`. If the first solve fails, the call returns `ITA_NUMERIC`.

**arPLS.** Let $m$ and $s$ be the mean and sample standard deviation of the strictly negative residuals $r=y-b$. The next weight is $1/[1+\exp(2(r+m)/s-4)]$. At $s=0$, use the limiting step with the logistic value at equality. With no negative residuals, keep the current weights.

The absolute tolerance bounds the Euclidean change in weights. The relative tolerance divides that change by the previous weight norm. The objective is the weighted squared residual plus the curvature penalty for the solved weights.

**airPLS.** Let $a$ be the sum of $-r$ over strictly negative residuals. At iteration $t$, a negative residual gets weight $\exp(t(-r)/a)$ and other interior weights are zero. Both ends receive $\exp(-tq/a)$, where $q$ is the smallest magnitude among negative residuals. The solve rescales all weights and the penalty together to avoid overflow. [Authors' exponent correction and endpoint convention](https://github.com/zmzhang/airPLS/issues/8)

The report records $a$ in amplitude units. Stop when $a=0$, when $a$ meets the absolute tolerance, or when $a$ divided by the input row's L1 norm meets the relative tolerance.

### Iterative polynomial clipping
Fit the chosen degree by pivoted QR on an axis scaled to $[-1,1]$. Fit the original row first. For each subsequent fit, use the pointwise minimum of the original row and the fitted baseline as the target. The degree must be below `cols`. Rank failure returns `ITA_RANK`.

The absolute tolerance bounds the largest fitted change in amplitude units. The relative tolerance divides that change by the previous maximum absolute fit. The report gives the residual sum of squares against the original row. That sum can increase as clipping excludes peaks.

### Lower-hull rubberband and morphological opening
Rubberband interpolates the lower convex hull in physical axis and intensity coordinates, including the two ends. It can remove peaks above a straight baseline. A concave background may be missed by the hull.

Opening applies a sliding minimum and then a sliding maximum. Choose an odd window between three and `cols` in sample units. End windows truncate at the input boundary. Subtracting this curve gives the white top-hat transform. The direct calculation takes $O(\text{cols}\times\text{window})$ work per row.

Rubberband and opening report `ITA_STOP_DIRECT`, zero iterations and the residual sum of squares.

## Spike detection and repair
`ita_despike` detects positive outliers above a running median with repeated end samples. It scales the detection threshold by
$$
\max\{1.4826\,\operatorname{MAD}(\Delta y)/\sqrt2,\ 10^{-10}\max(1,\max_j|y_j|)\}.
$$
It repairs runs of at most `max_width` samples bracketed by unflagged values. The repair interpolates linearly, using physical coordinates if supplied. The returned byte mask marks repairs. Inspect it for narrow genuine peaks and free it with `ita_free`.

## Background correction
`ita_subtract_percentile` subtracts a quantile across observations at each variable. It interpolates the sorted observations at position `q*(rows-1)` for a probability `q` in `[0,1]`. At `q=0` it subtracts the minimum. Whether that minimum represents background depends on the acquisition.

`ita_emsc` fits each row to a reference $r$ and an additive polynomial on scaled coordinates $u_j$,
$$
y_j=a r_j+\sum_{h=0}^{d}c_hu_j^h+e_j,\qquad u_j=2(t_j-t_0)/(t_{n-1}-t_0)-1.
$$
It returns $(y-\mathrm{polynomial})/a$. Supply a `cols`-element reference or pass null for the across-observation mean. A null axis uses sample indices. Pivoted QR detects confounding between the reference and the polynomial. Reference amplitudes with magnitude at most `64*DBL_EPSILON` return `ITA_NUMERIC`.

`ita_median_polish` alternately removes row and column medians. The `ita_polish` result reconstructs the data at every completed pass,
$$
X_{ij}=\text{row\_effects}_i+\text{column\_effects}_j+\text{residual}_{ij}.
$$
The effects include the overall level. An additional centring constraint would be needed to identify the two sets of effects separately. The objective is the L1 norm of the residual. The absolute tolerance bounds the largest removed median in a pass. The relative tolerance bounds the non-negative relative reduction in the objective. A limit or an increase above `1e-10*max(1, preceding objective)` retains the decomposition. Release it with `ita_polish_free`.

`ita_local_background` subtracts `strength` times a weighted mean of explicitly chosen neighbours. Neighbour indices refer to the original rows. Each row needs positive total weight. Pass null weights for an equal mean.

`ita_local_background_coords` constructs the neighbour lists from your coordinates and background mask. It finds the `k` nearest marked rows by Euclidean distance, breaking ties by index. A marked row can select itself. In inverse-distance mode, any coincident selected rows share all the weight. The search scans the candidate rows, so supply precomputed neighbours for large inputs. Scale coordinate dimensions to express the intended metric.

## Mathematical references and provenance
Itauba implements these methods in C from their mathematical definitions. Specimage's supported functions and migration notes were used to check behaviour. Itauba links Curupixa for the numerical foundation.

- Savitzky, A. and Golay, M.J.E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry* 36, 1627–1639. [DOI 10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047)
- Eilers, P.H.C. and Boelens, H.F.M. (2005). *Baseline correction with asymmetric least squares smoothing*. Leiden University technical report.
- Baek, S.-J., Park, A., Ahn, Y.-J. and Choo, J. (2015). Baseline correction using asymmetrically reweighted penalized least squares smoothing. *Analyst* **140**, 250–257. [DOI 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B)
- Zhang, Z.-M., Chen, S. and Liang, Y.-Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. *Analyst* **135**, 1138–1146. [DOI 10.1039/B922045C](https://doi.org/10.1039/B922045C)
- Lieber, C.A. and Mahadevan-Jansen, A. (2003). Automated method for subtraction of fluorescence from biological Raman spectra. *Applied Spectroscopy* 57, 1363–1367. [DOI 10.1366/000370203322554518](https://doi.org/10.1366/000370203322554518)
- Andrew, A.M. (1979). Another efficient algorithm for convex hulls in two dimensions. *Information Processing Letters* 9, 216–219. [DOI 10.1016/0020-0190(79)90072-3](https://doi.org/10.1016/0020-0190(79)90072-3)
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
- Martens, H. and Stark, E. (1991). Extended multiplicative signal correction and spectral interference subtraction. *Journal of Pharmaceutical and Biomedical Analysis* 9, 625–635. [DOI 10.1016/0731-7085(91)80188-F](https://doi.org/10.1016/0731-7085(91)80188-F)
- Tukey, J.W. (1977). *Exploratory Data Analysis*. Addison-Wesley. Median polish.
