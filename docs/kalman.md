# Gaussian state-space signals

The Kalman API describes ordered observations without image or acquisition
objects. A row is one observation time or position; columns are simultaneous
measurement variables. The latent state may have a different dimension. The
model is

\[
z_0\sim N(m_0,P_0),\qquad
z_t=F_{t-1}z_{t-1}+u_{t-1},\quad u_{t-1}\sim N(0,Q_{t-1}),
\]
\[
y_t=H_tz_t+e_t,\qquad e_t\sim N(0,R_t).
\]

The initial state and all innovations are mutually independent. The filter
computes exact Gaussian conditional distributions for these supplied matrices;
it does not estimate their entries or hyperparameters. State and observation
variables may be signed. There are no non-negativity or closure constraints.
Conditioning a Gaussian result afterwards by clipping it would change the model.

The API provides filtering, Rauch–Tung–Striebel smoothing and complete posterior
trajectory draws. The trajectory draws permit propagation of uncertainty through
later signal processing. They include temporal covariance, which cannot be
reconstructed by independently sampling marginal error bars.

## Dimensions, coordinates and ownership

`ita_kalman_filter(y,n,p,mask,&model,&result)` accepts a row-major `n*p` observation
matrix. The model's `states=d` specifies the latent dimension. `F` and `Q` are
`d*d`, `H` is `p*d`, `R` is `p*p`, `initial_mean` has `d` entries and
`initial_covariance` has `d*d`. Matrices use row-major order throughout.

Each matrix pointer may describe a constant matrix or an array of matrices.
Its stride is measured in **double elements**, with zero meaning constant.
A non-zero stride must be at least the corresponding matrix's element count.
`H` and `R` have blocks indexed by observation row, `t=0,...,n-1`.
`F` and `Q` have `n-1` blocks: block `t-1` maps the previous state into state `t`.
The first measurement updates the supplied `z_0` prior directly; it does not
apply a transition first. For `n=1`, `F` and `Q` may be NULL. Caller-provided
storage must contain the complete blocks implied by its dimensions and strides.

There is no implicit physical spacing. Callers translate their time or distance
increments into `F` and `Q`, including irregular increments if needed. For a
continuous-time local-linear state `(level,slope)` driven by white acceleration
with intensity `q`, an interval `delta` gives

\[
F=\begin{bmatrix}1&\delta\\0&1\end{bmatrix},\qquad
Q=q\begin{bmatrix}\delta^3/3&\delta^2/2\\\delta^2/2&\delta\end{bmatrix}.
\]

This is a particular stochastic model, rather than a universal way to convert
an arbitrary process variance into physical units.

The optional mask is an `unsigned char` array of `n*p` entries, each zero or one.
Zero excludes that scalar measurement; its `y` entry is ignored and may be NaN.
NULL means every measurement is observed. Partly observed rows use only the
selected rows of `H` and the matching principal submatrix of `R`; a wholly
missing row performs prediction without a measurement update.

Filter results own independent arrays. Predicted and filtered means have `n*d`
entries; state covariances have `n*d*d`. Innovation vectors have `n*p` and
innovation covariances `n*p*p`. Missing innovation entries and covariance pairs
are NaN. `observed_count[t]` records the number of measurements used.
`log_likelihood` is the log marginal likelihood of the observed scalar entries.
The result also owns copies of all `F` and `Q` blocks required for later backward
calculations. It can therefore outlive the input arrays and model.

`ita_kalman_result_free` destroys a filter result. A smoother result separately
owns its `n*d` means and `n*d*d` covariances and is destroyed with
`ita_kalman_smooth_result_free`. `ita_kalman_sample` returns an ordinary
`ita_matrix` of `draws` rows and `n*d` columns; each row is one time-major complete
trajectory. Destroy it with `ita_matrix_free`. All errors leave the requested
allocated output NULL. Inputs are read-only, and destructor functions accept
NULL.

## Filtering and numerical treatment

The prediction and update equations are

\[
m_t^-=F_{t-1}m_{t-1},\quad
P_t^-=F_{t-1}P_{t-1}F_{t-1}^{T}+Q_{t-1},
\]
\[
v_t=y_t-H_tm_t^-,\quad V_t=H_tP_t^-H_t^T+R_t,\quad
K_t=P_t^-H_t^TV_t^{-1},\quad m_t=m_t^-+K_tv_t.
\]

The expression involving an inverse specifies the mathematics. The code solves
SPD systems by scaled Cholesky factorisation and triangular substitution;
it does not form that inverse. Covariances use the Joseph update

\[
P_t=(I-K_tH_t)P_t^-(I-K_tH_t)^T+K_tR_tK_t^T,
\]

which avoids subtracting nearly equal covariance matrices. Symmetry is restored
after arithmetic. Each observed-row likelihood contribution is

\[
-\tfrac12\{p_t\log(2\pi)+\log|V_t|+v_t^TV_t^{-1}v_t\},
\]

where `p_t` is the number of observed entries in that row. A wholly missing row
contributes zero.

`P_0` and `Q` may be positive semidefinite, including deterministic states and
zero process noise. `R` must be positive definite, including on wholly missing
rows; this API does not implement exact noiseless measurements. Covariances
must be finite and symmetric to a relative roundoff tolerance. A local cyclic
symmetric Jacobi eigensolver validates semidefinite matrices and supplies roots
for degenerate Gaussian draws. It has a finite limit of 100 sweeps. Eigenvalues
negative by more than `256*DBL_EPSILON*d` times the spectral scale reject a
covariance; smaller negative values are treated as roundoff. Invalid covariance
or stride specifications return `ITA_INVALID`, exhaustion of the internal sweep
bound returns `ITA_CONVERGENCE`, and unrepresentable arithmetic returns
`ITA_NUMERIC`.

There is no iterative optimisation or fitted objective tolerance in this API:
filtering is one finite forward recursion; smoothing is one finite backward
recursion. These operations should not be confused with learning state-space
hyperparameters by an iterative optimiser or MCMC.

## Smoothing and posterior trajectories

For the smoother, define

\[
J_t=P_tF_t^T(P_{t+1}^-)^{+},
\]
\[
m_t^s=m_t+J_t(m_{t+1}^s-m_{t+1}^-),\qquad
P_t^s=P_t+J_t(P_{t+1}^s-P_{t+1}^-)J_t^T.
\]

The superscript `+` denotes the PSD pseudoinverse when a prediction is
degenerate. The code solves in eigen coordinates rather than constructing an
inverse matrix. Modes no larger than `256*DBL_EPSILON*d` times the largest
eigenvalue are treated as numerical null directions. This permits exact
deterministic transitions, but badly mismatched state units can suppress
scientifically relevant small-variance modes. Rescale state variables when
necessary; an ill-conditioned model is not made informative by filtering.

Forward-filter backward-sampling first draws `z_(n-1)` from its filtered
Gaussian distribution, then draws

\[
z_t\mid z_{t+1},y\sim
N\{m_t+J_t(z_{t+1}-m_{t+1}^-),\;P_t-J_tP_{t+1}^-J_t^T\}.
\]

The conditional covariance is evaluated in the equivalent Joseph form
`(I-JF)P(I-JF)' + JQJ'`, retaining stability for deterministic transitions.
Semidefinite covariance roots preserve deterministic directions. Each path
uses fresh local Gaussian variates from the supplied `ita_rng`; reseeding it
reproduces paths. With fixed matrices these are direct posterior draws, not a
Markov chain that requires warm-up or an MCMC convergence diagnostic.

The intervals depend on the chosen Gaussian likelihood, process model and
initial prior. They exclude uncertainty in matrices and hyperparameters.
Innovation standardisation, residual structure, held-out prediction and
sensitivity to process/noise scales help assess model adequacy. A high
likelihood alone does not validate the physical model, nor does a small residual
establish that noise variances are correctly specified.

## Ordered contributions and baseline models

For fixed reference signals `S` with `k` rows and `p` variables, choose `d=k`
and `H=S'`. A state is then the vector of contributions at one observation time.
`F=I` and an explicit `Q` describe evolving contributions, with uncertainty shared
through time. Unlike the exponential-prior Bayesian unmixing sampler, this model
uses signed Gaussian contributions. It must not be presented as a non-negative
abundance model. Closure is also absent.

Additional state columns can represent an intercept, a slope or known baseline
basis functions. Their columns enter `H`, and appropriate transitions/prior
covariances determine how they vary between observations. This is a modelling
choice: signal/baseline confounding and identifiability still require attention.
The proper Gaussian initial distribution provides an explicit treatment of
constant and linear state directions; the filter does not use an improper
second-difference prior or infer missing prior scales.

## C example and command-line program

```c
double f=1, h=1, q=0.1, r=1, m0=0, p0=1;
double y[]={1,2,3};
ita_kalman_model model={1,&f,&h,&q,&r,&m0,&p0,0,0,0,0};
ita_kalman_result *filter=NULL;
ita_kalman_smooth_result *smooth=NULL;
ita_matrix *paths=NULL;
ita_rng rng;
ita_rng_seed(&rng,42);
if (ita_kalman_filter(y,3,1,NULL,&model,&filter)==ITA_OK &&
    ita_kalman_smooth(filter,&smooth)==ITA_OK)
  ita_kalman_sample(filter,1000,&rng,&paths);
ita_matrix_free(paths);
ita_kalman_smooth_result_free(smooth);
ita_kalman_result_free(filter);
```

`itauba-kalman` reads the same finite rectangular text matrices as the other
examples:

```sh
build/itauba-kalman input.txt mean.txt variance.txt 1.0 0.1 smooth
```

Rows are ordered observations, and each column is an independent Gaussian
random walk (`F=H=I`, diagonal `Q` and `R`). The initial mean is zero and initial
covariance equals `R`. The two numeric arguments specify measurement variance
and per-row process variance, respectively; the latter may be zero. The optional
`smooth` requests all-data marginal estimates; otherwise the program writes
filtered estimates. `variance.txt` contains marginal variances, not standard
deviations or cross-time covariance. The C API supports general mixing,
correlated covariances, partial missing measurements and complete path draws.

## Validation and references

The C suite checks a scalar posterior by hand calculation, including likelihood,
smoothed moments and posterior cross-time covariance; seeded trajectory
reproducibility; zero process noise; deterministic latent coordinates;
time-varying matrices; missing measurements; and invalid covariances/strides.
Independent Python tests condition a complete multivariate Gaussian trajectory
using a batch calculation rather than the filtering recursions.

The code is original MIT C derived from linear Gaussian conditioning identities.
No external Kalman or GPL implementation was incorporated.

* Kalman, R. E. (1960), A New Approach to Linear Filtering and Prediction
  Problems, *Journal of Basic Engineering* 82, 35–45,
  doi:10.1115/1.3662552.
* Rauch, H. E., Tung, F. and Striebel, C. T. (1965), Maximum likelihood estimates
  of linear dynamic systems, *AIAA Journal* 3, 1445–1450,
  doi:10.2514/3.3166.
* Carter, C. K. and Kohn, R. (1994), On Gibbs sampling for state space models,
  *Biometrika* 81, 541–553, doi:10.1093/biomet/81.3.541.
* Frühwirth-Schnatter, S. (1994), Data augmentation and dynamic linear models,
  *Journal of Time Series Analysis* 15, 183–202,
  doi:10.1111/j.1467-9892.1994.tb00184.x.
