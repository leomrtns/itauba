# Moving from Specimage
This guide maps supported Specimage operations at revision `2bac0e2a49d90874cd85f0031c2f96fde02798a0` to Itauba. Extract the observations you want to analyse into rows of a dense matrix and pass axes or neighbourhoods explicitly. Use the [model catalogue](models.md) to choose a new method.

| Specimage operation | Itauba entry points |
| --- | --- |
| `preprocessing.normalise`, `resample`, `savgol`, image `diff` | `ita_normalise`, `ita_resample`, `ita_savgol`, `ita_difference`. [Signal transforms](signals.md) |
| `estimate_baseline`, `despike` | `ita_baseline`, `ita_baseline_correct`, `ita_despike`. [Signal correction](signals.md) |
| Percentile subtraction, `emsc`, `median_polish`, `subtract_local_background` | `ita_subtract_percentile`, `ita_emsc`, `ita_median_polish`, `ita_local_background` or `ita_local_background_coords`. [Background correction](signals.md#background-correction) |
| `analysis.pca`, `denoise_pca` | `ita_pca`, `ita_pca_transform`, `ita_pca_reconstruct`. [PCA](analysis.md) |
| `fit_abundances`, `mcr_als`, `extract_endmembers` | `ita_fit`, `ita_mcr`, `ita_extract`. [Unmixing](unmixing.md) · [Extraction](extraction.md) |
| `band_area`, `spectral_distance`, `abundance_entropy` | `ita_band_integral`, `ita_distance`, `ita_entropy`. [Signal analysis](analysis.md) |
| `timeseries.block_average`, `autocorrelation`, `lag_distances` | `ita_block_average`, `ita_autocorrelation`, `ita_lag_distances`. [Ordered observations](analysis.md#ordered-observations) |

For LOWESS, splines, VCA and FIPPI, use Itauba's documented definitions and settings. Those methods have independent numerical checks. [Smoothing](smoothing.md) · [Extraction](extraction.md)

Itauba handles numerical operations on arrays. Image registration, segmentation, plotting, acquisition import and dataset metadata remain responsibilities of the calling application. The lag-distance API returns mean curves. It does not include Specimage's quantile bands or shuffled reference curves. See [provenance](provenance.md) for the scope of the comparison.
