# Coverage of the supported Specimage package

This comparison uses the supported package under `src/specimage/` at revision `2bac0e2a49d90874cd85f0031c2f96fde02798a0`, its tests and migration guide. The archived script provides historical context; experimental routines in that script do not establish an algorithm or a validation target. Itauba's C interfaces use independent arrays and do not reproduce `SpecImage`'s image object or mutate-and-return-self convention.

| Specimage family or function | Itauba interface and coverage | Material differences |
| --- | --- | --- |
| `preprocessing.normalise` | `ita_normalise`, `ita_normalise_into`: area, sum, mean, vector norm, range, zero-shifting, z-score | Row-major arrays; explicit handling of zero divisors; area accepts a physical axis. |
| `resample` | `ita_resample`: linear interpolation | Strictly increasing finite axes; no extrapolation. |
| `savgol`; image `diff` | `ita_savgol`, `ita_difference` | SG derivatives use physical axis units; differences are adjacent unscaled values. |
| `estimate_baseline` | `ita_baseline`, `ita_baseline_correct`: AsLS, iterative polynomial, lower-hull rubberband, opening/top-hat | Signed corrected values; per-row reports; AsLS uses an index-based second-difference penalty and a pentadiagonal solve. |
| `despike` | `ita_despike`: local median/MAD detection, interpolation repair, byte mask | Narrow positive interior spikes; threshold and width remain acquisition-dependent. |
| Image percentile/minimum subtraction | `ita_subtract_percentile` | Percentile over explicit matrix rows, with q in [0,1]; no hidden pixel multiplicity. |
| `emsc` | `ita_emsc` | Reference plus polynomial design, pivoted QR and rank checks; explicit reference or row mean. |
| `median_polish` | `ita_median_polish` | Returns row and column effects plus residuals that reconstruct the input; stopping report. |
| `subtract_local_background` | `ita_local_background`, `ita_local_background_coords` | General supplied neighbours/weights or coordinates of arbitrary dimension; explicit background mask, no image geometry. |
| `analysis.pca`, image `denoise_pca` | `ita_pca`, `ita_pca_transform`, `ita_pca_reconstruct` | Centred SVD; truncation is denoising/reconstruction, without a physical-background claim. |
| `fit_abundances` | `ita_fit`, `ita_fit_into`: UCLS, NNLS, FCLS | True simplex-constrained FCLS; bounded iterative controls and status reports. |
| `mcr_als` | `ita_mcr`: non-negative or signed ALS, optional closure, fixed prefix of signals | Exposes inner controls and owned factors/residual/history. No threaded solver or automatic factor normalisation. |
| `extract_endmembers` | `ita_extract`: N-FINDR, ATGP, PPI | Ordinary observed rows; N-FINDR has rank checks, log-volume comparisons, multiple starts and a local seed. |
| `band_area` | `ita_band_integral` | Piecewise-linear endpoint interpolation; optional endpoint-line subtraction. |
| `spectral_distance` | `ita_distance`: Euclidean, SAM, cosine, correlation and SID | Single vector pair per call; SAM in radians, correlation distance is 1-r. |
| `abundance_entropy` | `ita_entropy` | Normalises each non-negative composition; zero-total rows have undefined entropy (NaN). |
| `timeseries.block_average` | `ita_block_average` | Explicit drop/reject choice for an incomplete block. |
| `timeseries.autocorrelation` | `ita_autocorrelation` | Biased ACF by direct summation; constant variables have NaN ACF. |
| `timeseries.lag_distances` | `ita_lag_distances` | Mean Euclidean, cosine or correlation lag curve; quantile bands and shuffled reference curves are not implemented. |
| Bayesian fitting/factorisation | `ita_bayes_fit`, `ita_bayes_diagnose` | An Itauba addition: Gibbs posterior draws for fixed/free/partially fixed non-negative factors, optional proper smooth signed baseline, noise inference and chain diagnostics. |
| Spectral clustering, compression, regional summaries | Not implemented | These are separate analysis features; callers can use existing clustering software on the matrices. |
| Noise screening and protocol ranking | Not implemented | No claimed replacement for top-hat/Ljung–Box screening or rank summaries. |
| Grouped supervised classification | Not implemented | Scikit-learn workflows are outside this C core. |
| Image registration, segmentation, directional maps, plotting | Not implemented | Image-dependent tasks are outside this C core. |
| Dataset storage, recipes, metadata/history, acquisition importers | Not implemented | The library is format-independent. Example programs use the simple text format documented in the README. |

## Features left for later work

VCA, FIPPI, LOWESS and smoothing splines are not implemented or claimed as validated. The archived implementations are not used. Other possible additions include a LAPACK backend, reusable decomposition workspaces, more general caller-owned transformation outputs, rank-normalised diagnostic variants, factor-alignment utilities and a packaged Python extension.

The Bayesian model does not implement closure, uncertain reference signals, robust likelihoods, hierarchical acquisition effects, automatic relevance determination, discrete inclusion indicators or temporal factor models. An exponential prior has no atom at zero; probabilities of scientifically negligible contribution should use a stated positive threshold. These extensions require a model definition and additional validation, rather than an extra flag on the existing sampler.
