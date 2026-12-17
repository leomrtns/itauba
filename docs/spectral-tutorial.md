# A spectral correction, mixture and calibration workflow
The example simulates 44 spectra on 161 equally spaced wavenumbers from 400 to 1,200 cm⁻¹. Each combines two overlapping components, a curved baseline and Gaussian noise. We use 32 rows for fitting and 12 to measure prediction error.

![Four panels show a noisy spectrum with its estimated baseline, the corrected spectrum, the ridge MCR reconstruction, and predictions against simulated concentrations on 12 held-out rows.](figures/spectral_workflow.png)

*Figure 1. A–C show one training spectrum, its arPLS correction and its ridge MCR reconstruction. D compares PLS1 predictions with concentrations for the 12 held-out spectra. RMSEP is the root mean squared error of prediction in response units.*

## Estimate and subtract a baseline
Use `ITA_MODEL_ARPLS` to estimate the smooth background between the peaks. This example penalises channel second differences with a weight of 50,000. The axis gives the physical coordinates for plotting.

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

The corrected matrix is `corrected->value.matrix`. Subtract it from the original data to recover the estimated background, or set `request.options.baseline.estimate = 1` to return the background directly. Inspect the correction near broad peaks and spectrum ends. [Penalised baselines](signals.md#penalised-baselines)

## Fit a mixture
Run `ITA_MODEL_RIDGE_MCR` on the first 32 corrected rows. In `request.options.ridge_mcr`, fix one reference, initialise the free spectrum with shifted peaks, and use ridge weights of 0.03 for both factors. Signed updates retain the corrected data on their original scale. Read the contributions, spectra and residuals from `value.unmix`. The reconstruction in panel C is the corrected observation minus the residual.

With both spectra supplied as `request.options.fit.references`, use UCLS or NNLS for fixed-reference fitting, or FCLS if the abundances sum to one on the reference scale. Compare the residuals across channels and mixture compositions. Validate the factors separately from reconstruction accuracy. [Fixed-reference fitting and MCR](unmixing.md)

## Predict a concentration
Fit `ITA_MODEL_PLS1` on the 32 training rows with two latent components and the first component's concentrations in `request.options.pls1_response`. Predict the held-out corrected rows with `ita_pls1_predict`, passing the fitted result's `value.pls1`. The baseline fit here uses fixed settings and works on each spectrum independently. Fit any preprocessing parameters shared across spectra using training rows alone.

Figure 1D measures interpolation within the simulated conditions. Use independent acquisitions to assess instrument shifts, matrix effects and predictions outside the training concentration range. [PLS1 calibration and validation](calibration.md)

[Compare fits for isolated errors, smooth spectra and counts](noisy-measurements.md).

## Reproduce the figure
Build the shared installation, then run these commands from the repository root. Set `prefix` to your install path if it differs from the one below. The C program writes the data for the figure and the Python script renders it with Matplotlib. [Dynamic library installation](dynamic-library.md)

```sh
prefix="$PWD/build/shared-install"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cc -std=c99 docs/figures/spectral_workflow.c $(pkg-config --cflags --libs itauba) \
  -lm -Wl,-rpath,"$prefix/lib" -o build/spectral-workflow
build/spectral-workflow > build/spectral-workflow.csv
python3 docs/figures/plot_spectral_workflow.py \
  build/spectral-workflow.csv docs/figures/spectral_workflow.png
```

The source includes the simulation, status checks and cleanup. [C workflow](figures/spectral_workflow.c) · [Plot script](figures/plot_spectral_workflow.py)
