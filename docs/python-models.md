# Bayesian models and Kalman filtering in Python
Posterior arrays begin with `(chains, samples)`. The shapes below use `c` chains, `s` retained samples per chain, `n` observations, `p` variables and `k` components. Each result keeps the complete retained draws. Sampling finishes when the requested schedule completes. Assess mixing before interpreting the draws. [Python array conventions](python.md#arrays-and-options)

## Sample factors with fixed references
```python
import itauba

posterior = itauba.run_model(
    "bayes", [[1.2, 0.8, 0.3]], components=1,
    references=[[1.0, 0.5, 0.1]],
    options={"warmup": 1000, "samples": 2000, "chains": 4, "seed": 7},
)
print(posterior["a"].shape)  # (4, 2000, 1, 1)
```

With `bayes`, each row of `references` fixes one spectrum, starting from the first component. Omit references to estimate all spectra. Optional `initial_s[k,p]` starts the free spectra. The typed function is `bayes_fit`.

Use `bayes_options_default()` to see the full options dictionary. Its schedule counts discarded sweeps in `warmup` and retained draws per chain in `samples`. `thin` sets sweeps per retained draw. `seed` sets a local stream, including zero. `rate_a` and `rate_s` set the exponential priors on contributions and spectra. The sampler draws Gaussian noise variance using the inverse-gamma prior, or holds it at a positive `fixed_variance`. A positive `baseline_lambda` adds a signed baseline with precision anchored by `baseline_ridge`.

The result contains `a[c,s,n,k]`, `s[c,s,k,p]`, `noise_variance[c,s]`, the optional `baseline[c,s,n,p]` and the total `sweeps` per chain. Free factors may need alignment across draws before averaging. [Priors, defaults and interpretation](bayesian.md)

## Check a scalar chain
Pass one scalar series of shape `(chains,samples)` to `itauba.bayes_diagnose(values)`. Use at least two chains and four samples per chain. The result includes ordinary split `split_rhat`, `effective_sample_size`, `monte_carlo_se`, `mean`, `standard_deviation` and `used_samples`. A constant or numerically unusable series can raise `itauba.Error` with the available summaries in `error.result`. [Diagnostic limitations](bayesian.md)

## Sample a baseline on its own
Call `itauba.run_model("bayes_smooth", x, options=options)` for a posterior over the baseline of each row. It returns `draws[c,s,n,p]` and `sweeps`. Supply `prior_mean[n,p]` to replace the default zero function.

Use `bayes_smooth_default()` to inspect the schedule and priors. `penalty="index_second"` uses channel indices. `penalty="cubic_spline"` needs an increasing physical `axis`. Set `lambda` for curvature precision and `ridge` for the positive prior anchor. At `asymmetry=.5`, the model gives independent Gaussian draws. Other values use a two-piece likelihood and Gibbs sampling. [Prior and variance units](bayesian-smoothing.md)

## Allow reference and acquisition uncertainty
Call `itauba.run_model("bayes_extended", x, reference_mean=reference_mean, options=options)` with `reference_mean[k,p]`. This model uses signed Gaussian spectra and nonnegative contributions. For several acquisitions, pass `groups` and `group_ids[n]` with integer labels from zero through `groups-1`. Include observations from each group. `fixed_count` fixes the first component spectra. Optional `fixed_a[n,k]` holds contributions fixed for calibration.

Use `bayes_extended_options_default()` to get the nested `sampler` options and the separate variances. Zero `reference_variance` fixes shared means. Zero `group_variance` pools the groups. A positive `student_df` enables Student-t noise. The corresponding `noise_variance` stores scale squared. For `df > 2`, the marginal variance is `scale_squared*df/(df-2)`. [Hierarchical model and priors](bayesian-extensions.md)

The result contains `a[c,s,n,k]`, `group_signals[c,s,groups,k,p]`, `global_signals[c,s,k,p]`, `noise_variance[c,s]`, `group_ids`, `student_df` and `sweeps`. `baseline[c,s,n,p]` and Student-t `precision[c,s,n,p]` are present when enabled, otherwise their values are `None`.

Keep the result dictionary for `bayes_extended_predict(posterior, add_noise=False, seed=1)`. It returns `[c,s,n,p]` reconstructions of the fitted rows. Set `add_noise=True` for replications with fresh noise. The dictionary's private native object supplies prediction. It retains the original arrays alongside the public copies, so memory use is roughly twice the public draw storage.

## Filter and smooth ordered observations
```python
model = {
    "initial_mean": [0.],
    "initial_covariance": [[1.]],
    "transition": [[1.]],
    "process_covariance": [[.1]],
    "observation": [[1.]],
    "measurement_covariance": [[.25]],
}
filtered = itauba.run_model("kalman", [[1.], [1.4], [1.3]], model=model)
smoothed = itauba.kalman_smooth(filtered)
paths = itauba.kalman_sample(filtered, draws=10, seed=2)
```

Each row is one time step. The supplied model gives the initial distribution, dynamics and observation model. With `d` states and `p` measured variables, the transition and state covariance blocks are `[d,d]`. The observation block is `[p,d]` and the measurement covariance is `[p,p]`. Initial and process covariances may be positive semidefinite. Measurement covariance must be positive definite.

For time-varying blocks, set the corresponding `transition_stride`, `observation_stride`, `process_stride` or `measurement_stride` to the number of doubles between blocks. The default zero reuses one block. There are `T-1` transitions and `T` observations for `T` rows. Supply `observed` as a zero/one mask to mark which measurements to use.

The filter returns predicted and filtered means `[T,d]`, covariances `[T,d,d]`, innovations, observed counts and log likelihood. Keep the filter dictionary for smoothing and sampling. Smoothing conditions on the whole series and returns marginal means and covariances. Sampling returns entire correlated trajectories with shape `[draw,T,d]`. The typed entry point is `kalman_filter`. [State-space equations and shape table](kalman.md)

## Filter ordered observations with heavy-tailed measurement errors
```python
robust = itauba.run_model(
    "student_t_filter", [[1.], [15.], [1.3]], model=model,
    options={"particles": 4096, "degrees_of_freedom": 4, "seed": 2},
)
```

The Student-t filter uses the same model blocks and observation mask as the Gaussian filter. Here `measurement_covariance` supplies the Student-t scale matrix. The `resample_fraction` option sets the effective sample size threshold as a fraction of the particle count. Its default is .5. The typed `student_t_filter` function takes the same inputs.

Predicted and filtered moment arrays have the same shapes as the Gaussian filter. The output also contains `particles`, `observed_count` and the estimated `log_likelihood`. The `effective_sample_size`, `log_likelihood_increment` and `resampled` arrays have one column and one row per step. [Student-t likelihood and diagnostics](kalman.md)
