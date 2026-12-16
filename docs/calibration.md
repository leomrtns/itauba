# Partial least-squares calibration
## Choose the scientific task
PLS1 predicts one measured response from a spectrum, for example an analyte concentration established by an independent assay. Collect labelled observations over the relevant concentration range and include representative interferents. For several analytes, fit and validate one PLS1 model per response. If the component spectra are known and abundances are the quantities of interest, compare the calibration against a fixed-reference fit. To estimate unknown spectra and contributions jointly, use MCR and examine the identifiability of its factors. See [fitting and MCR](unmixing.md).

The name PLS also appears in other contexts. In baseline correction, AsLS, arPLS and airPLS repeatedly fit a smooth background by weighted least squares. They have no calibration response. MCR-ALS updates abundance and spectral matrices in alternation. The linked `plspy` project implements PLS correlation for neuroimaging tasks, behaviour and multiblock study designs, including group-aware resampling for inference. Itauba's supervised implementation concerns spectral calibration with a scalar label. [McIntosh-Lab/plspy](https://github.com/McIntosh-Lab/plspy)

## Fit and predict
`ita_pls1` receives a finite row-major matrix with $n$ observations and $p$ variables, plus $n$ response values. The shared selector `ITA_MODEL_PLS1` uses the same matrix and borrows the response through `request.options.pls1_response`. Request between one and the smaller of $n-1$ and $p$ components. The training columns and response are mean-centred. Each channel retains its original scale.

PLS1 starts with the centred predictor matrix and response. Each step forms a unit weight vector from their current covariance, projects the predictors onto that direction to obtain a score, then regresses both the predictor columns and response on the score. Subtracting those fitted values gives the residuals for the next step. The retained coefficients express this sequence as a single linear prediction in the original channel order. Insufficient usable covariance for the requested component count returns `ITA_RANK`.

`ita_pls1_predict` takes new rows with the same channel count and returns an $n_{\mathrm{new}}$-by-one matrix. It subtracts the retained training means, applies the coefficients and adds the training response mean. The intercept exposed on the fitted object is the equivalent constant for predictions on uncentred rows. Prediction uses the training means even when the new observations have a different mean.

## Validate a calibration
Keep acquisitions or replicates from the same physical sample together when splitting data. Fit any learned preprocessing within each training fold and apply it to the corresponding held-out fold. Compare component counts in validation folds and reserve an independent test set for the final error estimate. Report the root mean squared error of prediction in response units, examine signed residuals against measured concentrations and inspect performance at the ends of the calibration range. The fit report contains training RSS, which measures in-sample error.

Coefficients depend on the channel scale and can change when adjacent channels are collinear. Interpret them with the spectral physics and confirm predictions on independent samples. The [spectral tutorial](spectral-tutorial.md) shows a synthetic held-out prediction figure and the common API sequence.

## References
- Geladi, P. and Kowalski, B. R. (1986). Partial least-squares regression. A tutorial. *Analytica Chimica Acta* **185**, 1–17. [DOI 10.1016/0003-2670(86)80028-9](https://doi.org/10.1016/0003-2670(86)80028-9)
- Wold, S., Sjöström, M. and Eriksson, L. (2001). PLS-regression. A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems* **58**, 109–130. [DOI 10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439(01)00155-1)
