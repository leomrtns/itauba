# Gaussian and Student-t state-space signals
Use the Kalman API when rows are ordered observations and the state evolves according to a specified linear Gaussian model. A row contains the simultaneous measurements. The state can have a different dimension and can take signed values. Filtering conditions on observations up to each row, smoothing conditions on all rows, and trajectory sampling preserves correlations between times.

## C example and command-line program
Save this as `kalman-demo.c`. It filters three measurements under a scalar random-walk model with process variance 0.1 per step and measurement variance 1. The example prints the first smoothed state mean and draws 1,000 complete paths. [Build and link the C library](dynamic-library.md)

```c
#include <itauba/kalman.h>
#include <stdio.h>

int main(void)
{
  const double y[] = {1, 2, 3};
  const double f = 1, h = 1, q = 0.1, r = 1, m0 = 0, p0 = 1;
  const ita_kalman_model model = {
    .states = 1, .transition = &f, .observation = &h,
    .process_covariance = &q, .measurement_covariance = &r,
    .initial_mean = &m0, .initial_covariance = &p0
  };
  ita_kalman_result *filter = NULL;
  ita_kalman_smooth_result *smooth = NULL;
  ita_matrix *paths = NULL;
  ita_rng rng;
  ita_rng_seed(&rng, 42);

  ita_status status = ita_kalman_filter(y, 3, 1, NULL, &model, &filter);
  if (status == ITA_OK) status = ita_kalman_smooth(filter, &smooth);
  if (status == ITA_OK) status = ita_kalman_sample(filter, 1000, &rng, &paths);
  if (status == ITA_OK)
    printf("first smoothed mean %.6f, paths %zu\n", smooth->mean[0], paths->rows);
  else
    fprintf(stderr, "%s\n", ita_status_string(status));

  ita_matrix_free(paths);
  ita_kalman_smooth_result_free(smooth);
  ita_kalman_result_free(filter);
  return status == ITA_OK ? 0 : 1;
}
```

The command-line example treats columns of a rectangular text matrix as independent Gaussian random walks. Its arguments give the observation variance followed by the per-row process variance. A zero process variance is valid. Omit `smooth` to write filtered estimates. The variance file contains marginal variances.

```sh
build/itauba-kalman input.txt mean.txt variance.txt 1.0 0.1 smooth
```

## Dimensions, coordinates and ownership
The model uses the independent initial state and innovations
$$
\begin{aligned}
z_0&\sim N(m_0,P_0),\\
z_t&=F_{t-1}z_{t-1}+u_{t-1}, & u_{t-1}&\sim N(0,Q_{t-1}),\\
y_t&=H_tz_t+e_t, & e_t&\sim N(0,R_t).
\end{aligned}
$$
The caller supplies the matrices and their noise scales. For `n` observations with `p` variables and `d` latent states, the row-major shapes are as follows.

| Input | Shape per block | Blocks with a non-zero stride |
| --- | --- | --- |
| `transition` and `process_covariance` | `d × d` | `n-1`, from row `t` to `t+1` |
| `observation` | `p × d` | `n`, one per row |
| `measurement_covariance` | `p × p` | `n`, one per row |
| `initial_mean` and `initial_covariance` | `d` and `d × d` | One prior before the first measurement |

A zero stride reuses the first block. Other strides are measured in double elements and must be at least the block size. For one observation, the transition and process covariance pointers may be null. The optional mask has one byte per measurement. A zero byte excludes that measurement and its value may be NaN. The filter selects the matching rows of $H$ and principal submatrix of $R$. A wholly missing row carries the predicted distribution forward.

The filter owns copies of the transition and process covariance blocks. Its predicted and filtered means have shape `n × d`, and the corresponding covariances have shape `n × d × d`. Innovation vectors have shape `n × p` and innovation covariances have shape `n × p × p`, with NaN for missing coordinates or pairs. The filter also records observed counts and the log marginal likelihood. Later smoothers and path draws own independent storage. Each path occupies one row of the draw matrix, with the state vectors in time order.

## Filtering and numerical treatment
For rows after the initial measurement, the filter predicts the moments and updates them using the innovation.
$$
\begin{aligned}
m_t^-&=F_{t-1}m_{t-1}, & P_t^-&=F_{t-1}P_{t-1}F_{t-1}^T+Q_{t-1},\\
v_t&=y_t-H_tm_t^-, & V_t&=H_tP_t^-H_t^T+R_t,\\
K_t&=P_t^-H_t^TV_t^{-1}, & m_t&=m_t^-+K_tv_t.
\end{aligned}
$$
Itauba evaluates the gain and innovation likelihood with scaled Cholesky solves. The covariance update uses the Joseph form, which avoids subtracting nearly equal covariance matrices.
$$
P_t=(I-K_tH_t)P_t^-(I-K_tH_t)^T+K_tR_tK_t^T.
$$
Each row with $p_t$ observed coordinates contributes $-\tfrac12\{p_t\log(2\pi)+\log|V_t|+v_t^T V_t^{-1}v_t\}$ to the log marginal likelihood. Wholly missing rows contribute zero.

The initial and process covariances may be positive semidefinite, including zero process noise. Every measurement covariance must be positive definite. A symmetric Jacobi eigensolver validates semidefinite covariances and supplies square roots. It allows up to 100 sweeps and rounds negative eigenvalues within $256\epsilon d$ of the spectral scale to zero, where $\epsilon$ is double-precision machine epsilon. Invalid covariances or strides return `ITA_INVALID`. An exhausted eigensolver returns `ITA_CONVERGENCE`, and unrepresentable arithmetic returns `ITA_NUMERIC`. Failed operations return null outputs.

## Smoothing and posterior trajectories
The Rauch–Tung–Striebel smoother works backwards from the final filtered distribution. Define $J_t=P_tF_t^T(P_{t+1}^-)^{+}$. The superscript $+$ denotes a pseudoinverse, evaluated in eigen coordinates. Modes at or below $256\epsilon d$ times the largest eigenvalue are treated as numerical null directions.
$$
\begin{aligned}
m_t^s&=m_t+J_t(m_{t+1}^s-m_{t+1}^-),\\
P_t^s&=P_t+J_t(P_{t+1}^s-P_{t+1}^-)J_t^T.
\end{aligned}
$$
For a complete trajectory, draw the final state from its filtered distribution. Then sample each preceding state conditionally on the next.
$$
z_t\mid z_{t+1},y\sim N\!\left(m_t+J_t(z_{t+1}-m_{t+1}^-),\; P_t-J_tP_{t+1}^-J_t^T\right).
$$
The sampler evaluates that conditional covariance as $(I-J_tF_t)P_t(I-J_tF_t)^T+J_tQ_tJ_t^T$. Semidefinite roots preserve deterministic directions. A seeded `ita_rng` produces reproducible paths, each drawn directly from the posterior for the supplied matrices. Assess innovation structure, held-out predictions and sensitivity to the noise scales when interpreting those paths. [Uncertainty propagation](uncertainty.md)

## Ordered contributions and baseline models
For fixed reference spectra in the rows of $S$, choose $H=S^T$ and use a latent state with one contribution per reference. With $F=I$, the process noise describes contribution changes from row to row. Further columns of $H$ can represent an intercept or known baseline basis functions. Choose initial variances and process noise that reflect the expected contributions and baseline changes. Inspect whether the references and baseline functions can be distinguished.

For irregular coordinates, specify interval-dependent transition and process covariance blocks. For a continuous-time local-linear state with level and slope driven by white acceleration of intensity $q$, an interval $\delta$ gives
$$
F=\begin{bmatrix}1&\delta\\0&1\end{bmatrix},\qquad
Q=q\begin{bmatrix}\delta^3/3&\delta^2/2\\\delta^2/2&\delta\end{bmatrix}.
$$

## Student-t particle filtering
Use `student_t_filter` for ordered measurements with occasional large observation errors. The state has the same initial Gaussian distribution and Gaussian dynamics as in the Kalman model. The likelihood uses a multivariate Student-t distribution with degrees of freedom $\nu$ and scale matrix $R_t$. When $\nu>2$, its covariance is $\nu R_t/(\nu-2)$. Supply $R_t$ in the `measurement_covariance` field. The likelihood selects the observed rows of $H_t$ and the corresponding principal submatrix of $R_t$.

For a particle state $z$ and residual $e=y_t-H_tz$ on the $m$ observed coordinates, the state-dependent part of the log likelihood is
$$
-\frac{\nu+m}{2}\log\!\left(1+\frac{e^\mathsf T R_t^{-1}e}{\nu}\right).
$$
Large residuals change this log likelihood less than under a Gaussian model with the same scale. A shared scale acts on the observed coordinates together.

The bootstrap filter propagates particles with the supplied state dynamics and updates their weights with the likelihood. It estimates weighted predicted and filtered moments and the marginal log likelihood. An entirely missing row contributes zero to the marginal log likelihood. With normalised weights $w_l$, the effective sample size is $1/\sum_l w_l^2$. If it falls below `resample_fraction` times the particle count, the filter uses systematic resampling before the next row. Check the per-row effective sample sizes and the sensitivity of results to particle count and seed. Release the C result with `ita_student_t_filter_result_free`. [Gordon et al. (1993)](https://doi.org/10.1049/ip-f-2.1993.0015) · [Kitagawa (1996)](https://doi.org/10.1080/10618600.1996.10474692)

Initialise the C options with `ita_student_t_filter_default()`. It uses 2,048 particles, $\nu=4$, a resampling fraction of 0.5 and seed 1. The [noisy measurements tutorial](noisy-measurements.md) compares filtered means from the two likelihoods on the same simulated trajectory.

## Validation and references
The C tests check scalar and multivariate cases, seeded path reproducibility, singular state directions, missing measurements and validation failures. The independent Python checks condition the full multivariate Gaussian trajectory in one batch. [Numerical validation](validation-extensions.md)

- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering* **82**, 35–45. [DOI 10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
- Rauch, H. E., Tung, F. and Striebel, C. T. (1965). Maximum likelihood estimates of linear dynamic systems. *AIAA Journal* **3**, 1445–1450. [DOI 10.2514/3.3166](https://doi.org/10.2514/3.3166)
- Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. *Biometrika* **81**, 541–553. [DOI 10.1093/biomet/81.3.541](https://doi.org/10.1093/biomet/81.3.541)
- Frühwirth-Schnatter, S. (1994). Data augmentation and dynamic linear models. *Journal of Time Series Analysis* **15**, 183–202. [DOI 10.1111/j.1467-9892.1994.tb00184.x](https://doi.org/10.1111/j.1467-9892.1994.tb00184.x)
