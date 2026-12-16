# Fixed-reference fitting and MCR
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

## References and provenance
See [validation](validation.md) for numerical comparisons and [provenance](provenance.md) for source and licence details.

- Lawson, C. L. and Hanson, R. J. (1974). *Solving Least Squares Problems*. Prentice-Hall. SIAM reprint, 1995. [DOI 10.1137/1.9781611971217](https://doi.org/10.1137/1.9781611971217)
- Tauler, R. (1995). Multivariate curve resolution applied to second order data. *Chemometrics and Intelligent Laboratory Systems*, 30, 133–146. [DOI 10.1016/0169-7439(95)00047-X](https://doi.org/10.1016/0169-7439(95)00047-X)
- Heinz, D. C. and Chang, C.-I. (2001). Fully constrained least squares linear spectral mixture analysis method for material quantification in hyperspectral imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 39, 529–545. [DOI 10.1109/36.911111](https://doi.org/10.1109/36.911111)
- Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression. Biased estimation for nonorthogonal problems. *Technometrics*, 12, 55–67. [DOI 10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
