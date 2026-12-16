# Coverage of the supported Specimage package

This comparison uses the supported package under `src/specimage/` at revision `2bac0e2a49d90874cd85f0031c2f96fde02798a0`, its tests and migration guide. The archived script provides historical context; experimental routines in that script do not establish an algorithm or a validation target. Itauba's C interfaces use independent arrays and do not reproduce `SpecImage`'s image object or mutate-and-return-self convention.

| Specimage family or function | Itauba interface and coverage | Material differences |
| --- | --- | --- |
| `preprocessing.normalise` | `ita_normalise`, `ita_normalise_into`: area, sum, mean, vector norm, range, zero-shifting, z-score | Row-major arrays; explicit handling of zero divisors; area accepts a physical axis. |
| `resample` | `ita_resample`: linear interpolation | Strictly increasing finite axes; no extrapolation. |
| `savgol`; image `diff` | `ita_savgol`, `ita_difference` | SG derivatives use physical axis units; differences are adjacent unscaled values. |
| Optional `LOWESS`; archived interpolation/spline experiments | `ita_lowess`, `ita_spline_fit`, `ita_spline_evaluate`, `ita_spline_smooth` | Original local-linear tricube LOWESS and natural cubic smoothing/interpolation splines with explicit physical axes and boundary conditions; no compatibility claim for legacy experimental code. |
| `estimate_baseline` | `ita_baseline`, `ita_baseline_correct`: AsLS, arPLS, airPLS, iterative polynomial, lower-hull rubberband, opening/top-hat | Signed corrected values; per-row reports; AsLS, arPLS and airPLS share an index-based second-difference penalty and a pentadiagonal solve. |
| `despike` | `ita_despike`: local median/MAD detection, interpolation repair, byte mask | Narrow positive interior spikes; threshold and width remain acquisition-dependent. |
| Image percentile/minimum subtraction | `ita_subtract_percentile` | Percentile over explicit matrix rows, with q in [0,1]; no hidden pixel multiplicity. |
| `emsc` | `ita_emsc` | Reference plus polynomial design, pivoted QR and rank checks; explicit reference or row mean. |
| `median_polish` | `ita_median_polish` | Returns row and column effects plus residuals that reconstruct the input; stopping report. |
| `subtract_local_background` | `ita_local_background`, `ita_local_background_coords` | General supplied neighbours/weights or coordinates of arbitrary dimension; explicit background mask, no image geometry. |
| `analysis.pca`, image `denoise_pca` | `ita_pca`, `ita_pca_transform`, `ita_pca_reconstruct` | Centred SVD; truncation is denoising/reconstruction, without a physical-background claim. |
| `fit_abundances` | `ita_fit`, `ita_fit_into`: UCLS, NNLS, FCLS | True simplex-constrained FCLS; bounded iterative controls and status reports. |
| `mcr_als` | `ita_mcr`, `ita_ridge_mcr`: non-negative or signed ALS, optional closure, fixed prefix of signals | Exposes inner controls and owned factors/residual/history. No threaded solver or automatic factor normalisation. |
| Supervised spectral calibration | `ita_pls1`, `ita_pls1_predict` | Centred one-response partial least-squares regression with retained coefficients and prediction. [Calibration](calibration.md) |
| `extract_endmembers` | `ita_extract`: N-FINDR, ATGP, PPI | Ordinary observed rows; N-FINDR has rank checks, log-volume comparisons, multiple starts and a local seed. |
| Experimental archived VCA/FIPPI variants | `ita_vca`, `ita_fippi` | Fresh mathematical implementations with documented rank/SNR branches and a precisely specified ATGP-seeded iterative FIPPI variant. No legacy implementation is copied or treated as a reference oracle. |
| `band_area` | `ita_band_integral` | Piecewise-linear endpoint interpolation; optional endpoint-line subtraction. |
| `spectral_distance` | `ita_distance`: Euclidean, SAM, cosine, correlation and SID | Single vector pair per call; SAM in radians, correlation distance is 1-r. |
| `abundance_entropy` | `ita_entropy` | Normalises each non-negative composition; zero-total rows have undefined entropy (NaN). |
| `timeseries.block_average` | `ita_block_average` | Explicit drop/reject choice for an incomplete block. |
| `timeseries.autocorrelation` | `ita_autocorrelation` | Biased ACF by direct summation; constant variables have NaN ACF. |
| `timeseries.lag_distances` | `ita_lag_distances` | Mean Euclidean, cosine or correlation lag curve; quantile bands and shuffled reference curves are not implemented. |
| Bayesian fitting/factorisation | `ita_bayes_fit`, `ita_bayes_diagnose` | An Itauba addition: Gibbs posterior draws for fixed/free/partially fixed non-negative factors, optional proper smooth signed baseline, noise inference and chain diagnostics. |
| [Bayesian smoothing](bayesian-smoothing.md) | `ita_bayes_smooth` | Proper Gaussian or asymmetric two-piece-normal baseline likelihood; index or physical natural-cubic roughness prior with proper null-space treatment. |
| [Uncertain references, acquisition effects and robust observations](bayesian-extensions.md) | `ita_bayes_extended_fit`, `ita_bayes_extended_predict` | Separate signed-Gaussian reference/hierarchical model with non-negative contributions and optional Student-t errors; draws and same-design predictions retained. |
| State estimation | `ita_kalman_filter`, `ita_kalman_smooth`, `ita_kalman_sample` | Linear Gaussian filtering, RTS smoothing, masked missing measurements and posterior paths; fixed supplied model matrices. |
| Propagation and summaries of draws | `ita_draw_propagate`, `ita_draw_summarise`, `ita_extract_ensemble` | Generic callbacks and extraction selection ensembles; no implicit posterior law, factor alignment or purity-probability claim. |
| Spectral clustering, compression, regional summaries | Not implemented | These are separate analysis features; callers can use existing clustering software on the matrices. |
| Noise screening and protocol ranking | Not implemented | No claimed replacement for top-hat/Ljung–Box screening or rank summaries. |
| Grouped supervised classification | Not implemented | Scikit-learn workflows are outside this C core. |
| Image registration, segmentation, directional maps, plotting | Not implemented | Image-dependent tasks are outside this C core. |
| Dataset storage, recipes, metadata/history, acquisition importers | Not implemented | The library is format-independent. Example programs use the simple text format documented in the README. |

## Features left for later work

The supported VCA, iterative FIPPI, LOWESS and spline methods are specified in
their module guides and tested independently; the archived implementations are
not used. A [native Python package](python.md) now exposes the numerical API;
Python ownership replaces C destructor calls, and allocating Python operations
cover the numerical functionality of `_into` variants. Possible additions include
a LAPACK backend, reusable decomposition workspaces, more general caller-owned
transformation outputs, rank-normalised diagnostics and factor-alignment tools.
The C core shares its numerical primitives with Curupixa, and Bayesian sampler
modules can be omitted at build time.

The original non-negative Gibbs model is unchanged. The extended model adds uncertain signed-Gaussian signals, acquisition hierarchy and Student-t errors under its own assumptions. Neither model implements closure, automatic relevance determination or discrete inclusion indicators. Kalman state dynamics are supplied explicitly and are not a non-negative temporal factor model. An exponential prior has no atom at zero; probabilities of scientifically negligible contribution should use a stated positive threshold. Unimplemented extensions require a model definition and additional validation, rather than an extra flag on the existing sampler.
