# Fixed-reference fitting and factorisation
The mixture model uses $n$ observations, $p$ variables and $k$ components. It writes the data as contributions $A$ multiplied by spectra $S$, plus signed residuals $R$.
$$
X=AS+R,\qquad \mathrm{RSS}=\sum_{ij}R_{ij}^2.
$$
Use the selectors in the [model catalogue](models.md), or the typed functions in `<itauba/unmix.h>`. A typed `ita_unmix_result` owns the matrices and history. Release it with `ita_unmix_result_free`.

For known references, `ita_fit` holds $S$ fixed and estimates $A$. UCLS allows signed contributions. NNLS requires non-negative contributions, and FCLS also imposes a unit row sum during optimisation. For $S=[[1,0],[0,2]]$ and $x=[2,2]$, FCLS gives $[0.4,0.6]$. Normalised NNLS gives $[2/3,1/3]$, since it solves a different problem. NNLS and FCLS both accept signed data and reference ordinates.

Fixed fitting requires $k\le p$ and numerical full row rank of $S$. A dependent design returns `ITA_RANK`. All residual sums of squares must be representable in `double`, and constrained solves additionally require representable reference squared norms. `ita_fit_into` writes contributions to a separate caller-owned array, which can contain partial work on failure.

## Solvers and stopping
UCLS uses pivoted QR. NNLS adds the inactive coefficient with greatest positive residual correlation and uses QR to solve on the active set. When stepping towards that solution would make a coefficient negative, the step stops at the boundary and removes that coefficient. FCLS starts at the closest simplex vertex and solves on each face by expressing one coefficient as one minus the rest.

For a constrained fit, `max_iter` counts additions per row. Positive `abs_tol` bounds the row RSS. Positive `rel_tol` stops after a non-negative improvement at most `rel_tol*current_RSS`. The solver can also stop at stationarity, including after the last permitted addition. A matrix report gives the maximum row iteration count and total RSS. If any row reaches the limit, the call returns `ITA_CONVERGENCE` and the final feasible fit. Fixed fitting records one history entry.

## Alternating factorisation
`ita_mcr` alternates between fitting the contributions and the free spectra. With `nonnegative=1`, data and spectra must be non-negative. With `nonnegative=0`, both factors may be signed. With `closure=1`, the contributions use FCLS and the spectra use NNLS. Closure is appropriate for fractions on a common scale.

`fixed_count` holds a prefix of supplied spectra fixed. `initial_s` starts the free spectra. If omitted, a local seeded generator starts them. The free spectra fit uses the data after subtracting the fixed contribution.

The outer control counts complete alternations. Its absolute tolerance bounds total RSS, and its relative tolerance bounds non-negative improvement divided by the preceding RSS. An outer increase beyond `1e-10*previous_RSS` (with a scale floor) returns `ITA_INCREASE` with diagnostic factors. The history starts with the initial objective and adds one entry per complete update. The inner controls apply to individual least-squares responses. An inner limit returns `ITA_CONVERGENCE` and restores the last complete fit, or returns the feasible initial fit if the limit occurs during initialisation. `inner_report` describes the most recent nested solve. Unregularised rank failure can occur in either factor update.

Scale, permutation and rotation can change the factors while preserving the fit. Compare starts, residual structure and independent reference measurements when interpreting components.

## Ridge-regularised MCR-ALS
`ita_ridge_mcr` adds independent penalties for the contributions and free spectra. Each penalised least-squares update adds $\sqrt{\lambda}I$ to the design and matching zeros to the response. The constraints and fixed prefix stay in force.
$$
\lVert X-AS\rVert_F^2 + \lambda_A\lVert A\rVert_F^2 + \lambda_S\lVert S_{\mathrm{free}}\rVert_F^2
$$
The defaults `lambda_a=lambda_s=1e-3` are starting values for unit-scale data. Two zero weights recover classical MCR. Positive weights can restore rank in the augmented subproblems. Reports, history and tolerance tests use the penalised objective of the corresponding solve. The residual matrix still gives $X-AS$.

When a free component's scale can move between factors, penalising only one side can shrink it while the other grows. Two-sided penalties limit that trade-off. Judge reconstruction with the data residuals and inspect repeated starts. [Worked spectral example](spectral-tutorial.md#fit-a-mixture)

## Huber MCR-ALS
Use `huber_mcr` when a few unmasked measurements may have large errors. The fit replaces squared residuals with a Huber loss while retaining the fixed spectra and any sign or closure constraints. If channel $j$ has weight $w_j$ and $\mathcal O$ is the set of included cells, its objective is
$$
J=\sum_{(i,j)\in\mathcal O} w_j\,\rho_\delta(X_{ij}-(AS)_{ij}),\qquad
\rho_\delta(r)=
\begin{cases}
r^2 & |r|\leq \delta,\\
2\delta |r|-\delta^2 & |r|>\delta.
\end{cases}
$$
The default threshold $\delta=1$ is in the units of the signal. Choose it relative to the residuals you expect in uncontaminated channels. Each outer cycle computes a cell weight proportional to $\min(1,\delta/|r|)$ and holds it through one contribution update and one spectral update. The reported objective and history use the weighted Huber loss. [Huber (1964)](https://doi.org/10.1214/aoms/1177703732)

Use optional `weights` for one non-negative weight per channel and `observed` for an observation-by-channel mask. Cells with zero channel weight or a zero mask entry are excluded. They can contain non-finite values. Their output residuals are NaN. Included cells need enough information to identify the active regression. If a row is entirely excluded, its contributions are zero or uniform under closure. An entirely excluded channel keeps the initial free spectral ordinates. In C, initialise `ita_huber_mcr_options` with `ita_huber_mcr_options_default()`. The embedded `mcr` field supplies the usual initialisation, constraints and controls.

## Smooth MCR-ALS
Use `smooth_mcr` if the free spectra should vary smoothly across channels. The fit estimates those spectra subject to a second-difference penalty, while two ridge terms regularise factor scales.
$$
J=\lVert X-AS\rVert_F^2
 +\gamma\lVert S_{\mathrm{free}}D_2^\mathsf T\rVert_F^2
 +\lambda_A\lVert A\rVert_F^2
 +\lambda_S\lVert S_{\mathrm{free}}\rVert_F^2.
$$
$D_2$ acts on channel indices. For strongly uneven physical spacing, consider resampling to a uniform grid before the fit. The default `smoothness` is 1 and the two ridge penalties default to $10^{-3}$. Use positive ridge penalties when smoothness is positive and spectra are free. The two ridge terms control scale even for affine spectra, whose second differences are zero. The fixed prefix is excluded from the spectral penalties. The objective history includes all penalties. The signed residual still gives $X-AS$. [Whittaker (1922)](https://doi.org/10.1017/S0013091500077853)

In C, initialise `ita_smooth_mcr_options` with `ita_smooth_mcr_options_default()`. Inspect fitted peak shapes while selecting smoothness. Excessive smoothing can erase narrow bands.

## Poisson non-negative factorisation
Use `poisson_nmf` for count data when the conditional variance grows with the mean. Estimate non-negative contributions and spectra with optional known background $B\geq0$. With $\mu=AS+B$, the objective is the generalised Kullback–Leibler divergence, which is half the Poisson deviance.
$$
D(X\|\mu)=\sum_{i,j}\left[\mu_{ij}-X_{ij}+X_{ij}\log\!\left(\frac{X_{ij}}{\mu_{ij}}\right)\right].
$$
For a zero observation the term is $\mu_{ij}$. The solver alternates multiplicative updates for the contributions and free spectra. It accepts fractional non-negative input values for the divergence calculation. The count likelihood interpretation applies to integer counts. Report and history values use $D$, and the residual is $X-\mu$. [Lee and Seung (2001)](https://proceedings.neurips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html) · [Shepp and Vardi (1982)](https://doi.org/10.1109/TMI.1982.4307558)

Supply the raw counts and put any independently known background into the model. A zero background stride shares one spectrum across observations. A nonzero stride gives the distance in elements between successive rows and must be at least the channel count. Fix known spectra by assigning a prefix with `fixed_count` and `fixed`. Zero entries in supplied free starting spectra stay zero during multiplicative updating. Use positive entries where the fit should be able to assign signal. In C, use `ita_poisson_options_default()` to initialise `ita_poisson_options`.

Compare these choices on known simulated signals in [fitting noisy measurements](noisy-measurements.md).

## References and provenance
See [validation](validation.md) for numerical comparisons and [provenance](provenance.md) for source and licence details.

- Lawson, C. L. and Hanson, R. J. (1974). *Solving Least Squares Problems*. Prentice-Hall. SIAM reprint, 1995. [DOI 10.1137/1.9781611971217](https://doi.org/10.1137/1.9781611971217)
- Tauler, R. (1995). Multivariate curve resolution applied to second order data. *Chemometrics and Intelligent Laboratory Systems*, 30, 133–146. [DOI 10.1016/0169-7439(95)00047-X](https://doi.org/10.1016/0169-7439(95)00047-X)
- Heinz, D. C. and Chang, C.-I. (2001). Fully constrained least squares linear spectral mixture analysis method for material quantification in hyperspectral imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 39, 529–545. [DOI 10.1109/36.911111](https://doi.org/10.1109/36.911111)
- Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression. Biased estimation for nonorthogonal problems. *Technometrics*, 12, 55–67. [DOI 10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
