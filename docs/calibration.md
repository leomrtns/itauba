# Partial least-squares calibration
## Choose the scientific task
PLS1 predicts one measured response from a spectrum, such as a concentration established by an independent assay. For several analytes, fit and validate one calibration per response. With measured component spectra, you can also fit contributions directly. With unknown components, MCR estimates spectra and contributions together. [Fitting and MCR](unmixing.md)

AsLS, arPLS and airPLS estimate a smooth baseline by weighted least squares. PLS1 uses measured labels to estimate a calibration. `plspy` implements PLS correlation for neuroimaging task, behavioural and multiblock study designs, with group-aware resampling. [McIntosh-Lab/plspy](https://github.com/McIntosh-Lab/plspy)

## Fit and predict
`ita_pls1` receives a finite row-major matrix with $n$ observations and $p$ variables, plus $n$ response values. The shared selector `ITA_MODEL_PLS1` uses the same matrix and borrows the response through `request.options.pls1_response`. Request between one and the smaller of $n-1$ and $p$ components. The training columns and response are mean-centred. Each channel retains its original scale.

Each NIPALS step projects the current predictor matrix onto the direction of its covariance with the response. Regressing the predictors and response on that score and subtracting the fitted values gives the residuals for the next step. The final slopes combine all retained steps in the original channel order. If the score or covariance falls within numerical round-off for the requested component count, the fit returns `ITA_RANK`.

`ita_pls1_predict` subtracts the training means from new rows, applies the slopes and adds the training response mean. The result has one column. Supply channels in the training order. The fitted intercept is the equivalent constant for uncentred rows. The [spectral tutorial](spectral-tutorial.md#predict-a-concentration) shows the common C request and held-out prediction.

## Validate a calibration
Keep acquisitions or replicates from the same physical sample together when splitting data. Fit any learned preprocessing within each training fold and apply it to the corresponding held-out fold. Compare component counts in validation folds and reserve an independent test set for the final error estimate. Report the root mean squared error of prediction in response units, examine signed residuals against measured concentrations and inspect performance at the ends of the calibration range. The fit report contains training RSS, which measures in-sample error.

Coefficients depend on the channel scale and can change when adjacent channels are collinear. Interpret them with the spectral physics and confirm predictions on independent samples. The [spectral tutorial](spectral-tutorial.md) shows a synthetic held-out prediction figure and the common API sequence.

## References
- Geladi, P. and Kowalski, B. R. (1986). Partial least-squares regression. A tutorial. *Analytica Chimica Acta* **185**, 1–17. [DOI 10.1016/0003-2670(86)80028-9](https://doi.org/10.1016/0003-2670(86)80028-9)
- Wold, S., Sjöström, M. and Eriksson, L. (2001). PLS-regression. A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems* **58**, 109–130. [DOI 10.1016/S0169-7439(01)00155-1](https://doi.org/10.1016/S0169-7439(01)00155-1)
