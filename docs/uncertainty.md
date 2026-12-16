# Propagating uncertainty
Pass complete draws through the calculation you want to report. Each draw keeps its factors and variables together, so their correlations carry through to the output. Draws can come from a posterior, a bootstrap or a specified perturbation model. Their source determines how to interpret the result. [Monte Carlo propagation reference](#references)

## Transform complete draws
`ita_draw_propagate` receives a contiguous `[draw][row][variable]` array and calls your function once per matrix. The callback reads one borrowed matrix and writes into a temporary output vector. Its context pointer belongs to the caller. Callbacks run serially. An error, a solver limit or a non-finite output aborts the call and releases the partial result.

For example, calculate a band area or a ratio from each complete posterior spectrum. In the Bayesian uncertainty example, a second calculation applies NNLS to the original data minus each sampled baseline. That calculation describes the variation in a conditional optimum. Use the joint posterior contribution draws for inference about contributions under the Bayesian mixture model. [C example](../examples/bayes_uncertainty.c) · [Bayesian unmixing](bayesian.md)

## Intervals and meaningful thresholds
`ita_draw_summarise` takes at least two finite draws in a row-major `draws × variables` matrix. Each column yields a mean, sample standard deviation with denominator `draws-1`, and quantiles at the median and two supplied probabilities that bracket it. The quantile at probability $q$ interpolates the two adjacent sorted draws at zero-based position $q(\mathrm{draws}-1)$. Pass one finite threshold per column for the empirical fraction strictly above it, or pass null to omit the fractions. Thresholds can be signed.

An exceedance fraction estimates the probability under the supplied model, or the frequency under the supplied resampling law. Standard deviation describes variation across draws. Use chain diagnostics before combining posterior chains, and align free factors before summarising their components when the labels can exchange. [Posterior diagnostics](bayesian.md)

## N-FINDR and uncertain observed components
`ita_extract_ensemble` repeats N-FINDR, ATGP or PPI on each draw, keeping the same row identities and matrix shape. The result contains the selected original row indices and spectra, a report per draw, and the fraction of draws selecting each row. Every row can be selected at most once in a draw. The frequencies therefore sum to the requested component count up to rounding.

Each draw uses the same extraction settings and random seed. Repeat the calculation with different seeds or more starts to assess sensitivity to the search. Frequencies measure how often candidates were selected under the supplied draw law. Evaluate physical purity independently. Bootstrap samples that change row identity need explicit mapping to the original observations. To use VCA or FIPPI, supply a callback that produces a fixed-size summary. [Component extraction](extraction.md)

## Initialisation and model complexity
VCA, N-FINDR or ATGP can supply candidates for the initial spectra. MCR can refine them. The Bayesian unmixing model accepts the resulting `k × p` matrix as starting values for the free spectra. Compare independent starts and check how the inferred factors depend on the component count and constraints. Factor scale and permutation can remain ambiguous even when predictive error is small.

Posterior uncertainty in references or robust errors requires an explicit likelihood and prior. Gaussian states provide another option for ordered measurements when transition and noise matrices are supplied. [Extended Bayesian models](bayesian-extensions.md) · [Gaussian state-space signals](kalman.md)

## References
- Joint Committee for Guides in Metrology (2008). *Evaluation of measurement data. Supplement 1 to the Guide to the expression of uncertainty in measurement. Propagation of distributions using a Monte Carlo method*. JCGM 101:2008. [JCGM publications](https://www.bipm.org/en/committees/jc/jcgm/publications)
- Hyndman, R. J. and Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician* **50**, 361–365. [DOI 10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566)
