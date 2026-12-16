# A spectral correction, mixture and calibration workflow
The example uses 44 simulated spectra measured on 161 equally spaced wavenumbers from 400 to 1,200 cm⁻¹. Each observation contains two overlapping component spectra, a curved additive baseline and Gaussian noise. The component amounts and baselines vary among rows. The true spectra and concentrations are known from the simulation, so we can compare the fitted curves with their generating values.

![Four panels show a noisy spectrum with its estimated baseline, the corrected spectrum, the ridge MCR reconstruction, and predictions against simulated concentrations on 12 held-out rows.](figures/spectral_workflow.png)

*Figure 1. Panels A–C show one training spectrum. A compares the baseline from arPLS with the simulated baseline. B compares the signed corrected spectrum with the noiseless mixture. C shows the in-sample reconstruction of that corrected row from ridge MCR with one fixed spectrum and one free spectrum. D compares PLS1 predictions against simulated concentrations for 12 rows excluded from both factorisation and calibration. RMSEP is the root mean squared error of prediction in simulated response units.*

## Estimate and subtract a baseline
Choose `ITA_MODEL_ARPLS` and its method-specific defaults. The synthetic background is smooth across the narrower component peaks. Here we use a curvature penalty of 50,000 on channel second differences and a relative weight-change tolerance of 0.005. In C, `request.axis` is the physical coordinate vector and is available for plotting. The arPLS penalty is calculated in channel indices.

```c
ita_baseline_options baseline = ita_baseline_options_for(ITA_BASELINE_ARPLS);
baseline.lambda = 5e4;
baseline.control.max_iter = 200;
baseline.control.rel_tol = 0.005;

ita_model_request request = ita_model_request_default(ITA_MODEL_ARPLS);
request.x = spectra;
request.rows = rows;
request.cols = channels;
request.axis = axis;
request.options.baseline.parameters = &baseline;
ita_model_result *corrected = NULL;
ita_status status = ita_model_run(&request, &corrected);
```

Set `request.options.baseline.estimate = 1` and run the request again when the baseline itself is needed. Compare the resulting curves, especially across broad peaks and at the spectrum ends. The corrected result retains signed values around zero. Keep these values in residuals and document any subsequent non-negativity treatment. For method settings and stopping rules, see [penalised baselines](signals.md#penalised-baselines).

## Fit a mixture
One reference spectrum is held fixed in this example. A shifted peak shape initialises the second component. The signed ridge MCR fit uses the first 32 corrected spectra and non-negative ridge weights of 0.03 on each fitted factor. The C caller sets `request.options.ridge_mcr` to an `ita_ridge_mcr_options` object and the selector to `ITA_MODEL_RIDGE_MCR`. The result in `value.unmix` contains matrices for contributions, spectra and residuals. Subtracting the residual from the corrected observation gives the reconstruction shown in Figure 1C.

If both reference spectra were measured, `ITA_MODEL_UCLS`, `ITA_MODEL_NNLS` and `ITA_MODEL_FCLS` could instead fit contributions against those fixed spectra. FCLS requires a unit-sum interpretation for the abundances on the scale of the supplied references. The same C request fields provide the input matrix and component count. The reference pointer goes in `request.options.fit.references`. To compare the outputs, examine the signed residuals across channels and any systematic change with mixture composition. Assess the factors separately from their reconstruction accuracy. [Fixed-reference fitting and MCR](unmixing.md)

## Predict a concentration
Fit `ITA_MODEL_PLS1` on the same 32 corrected spectra with the known first-component amounts in `request.options.pls1_response`. With two latent components, the fitted model relates spectral variation to this single response. Pass the held-out corrected rows to `ita_pls1_predict` while the calibration result is alive. Baseline fitting here uses each row individually with fixed settings. In applications that learn preprocessing parameters from collections of rows, learn those parameters using the training data.

The simulated peaks, baseline family, and noise law are shared by the training and test sets. The small prediction error in Figure 1D therefore describes interpolation in this simulation. Real applications need independent acquisitions and checks for matrix effects, instrumental shifts and concentration ranges outside the training data. [PLS1 calibration and validation](calibration.md)

## Reproduce the figure
Build a shared Itauba installation as described in the [dynamic-library guide](dynamic-library.md). From the repository root, set `prefix` to the absolute installation prefix. The workflow runs through the shared C library. The plot script needs Python and Matplotlib.

```sh
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c99 docs/figures/spectral_workflow.c $(pkg-config --cflags --libs itauba) \
  -lm -Wl,-rpath,"$prefix/lib" -o build/spectral-workflow
build/spectral-workflow > build/spectral-workflow.csv
python3 docs/figures/plot_spectral_workflow.py \
  build/spectral-workflow.csv docs/figures/spectral_workflow.png
```

The complete example checks each status and frees both successful and retained diagnostic results with the relevant library destructor. [C workflow](figures/spectral_workflow.c) · [Plot script](figures/plot_spectral_workflow.py)
