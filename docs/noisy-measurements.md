# Fitting noisy measurements
Choose the loss and constraints according to how the measurements were acquired. The four examples below hold the simulated signals fixed so the differences between fits can be inspected directly.

![Four comparisons show Huber MCR and NNLS after a spectral spike, smooth and ridge MCR on a noisy spectrum, a Poisson fit to counts, and Student-t and Gaussian filter means after two transient errors.](figures/noisy_measurement_models.png)

*Figure 1. A uses two fixed reference spectra. The single contaminated channel pulls the neighbouring part of the NNLS fit upwards, while Huber MCR limits its influence. B shows a jointly estimated spectrum from 12 noisy observations. The curves in this panel were divided by their peaks for visual comparison. C shows the measured counts and fitted mean for one observation with a fixed reference and known background. D shows the filtered means when the two filters use the same state dynamics and numerical measurement scale.*

## Mixtures and counts
For isolated large residuals, choose Huber MCR. Refit across plausible thresholds and inspect the residuals around the affected channels. In A the options fix both reference spectra and use a threshold of 0.05 intensity units. [Huber MCR](unmixing.md#huber-mcr-als)

```python
fit = itauba.run_model(
    "huber_mcr", observations, components=2,
    options={"fixed": references, "delta": 0.05},
)
```

If a free spectrum should be smooth, set a second-difference penalty. In B both fits use the same starting spectrum and ridge weights, and the smooth fit adds `smoothness=16`. When a narrow band carries information, inspect how the penalty changes its height and width. [Smooth MCR](unmixing.md#smooth-mcr-als)

For detector counts, pass the counts and supply any known background directly. In C the Poisson model fits a single amplitude. The predicted intensity is `counts - fit["residual"]` and includes the expected background. [Poisson factorisation](unmixing.md#poisson-non-negative-factorisation)

## Ordered observations
The Student-t filter treats the two transient errors in D as relatively plausible under the measurement model, so they shift the estimated state less. The comparison uses 4,096 particles and four degrees of freedom. Inspect results across seeds and increase the particle count if the estimates vary materially. At four degrees of freedom the measurement covariance in the Student-t model is twice its scale matrix. [Student-t filtering](kalman.md#student-t-particle-filtering)

## Reproduce the figure
With Itauba, NumPy and Matplotlib installed, run the script from the source directory.

```sh
python3 docs/figures/noisy_measurement_models.py docs/figures/noisy_measurement_models.png
```

The [plot script](figures/noisy_measurement_models.py) generates the observations using a fixed seed and calls the same model selectors exposed to Python applications. The figure uses simulated data and illustrates the behaviour of these specific settings.
