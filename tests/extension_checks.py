#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins
# SPDX-License-Identifier: MIT
"""Independent extension checks; NumPy/SciPy are validation-only dependencies.

    python3 tests/extension_checks.py build/libitauba.so
"""
import ctypes as c
import numpy as np
from numpy.testing import assert_allclose
from scipy import integrate, interpolate, linalg, optimize, stats

from reference_checks import (abi, array, ptr, take_matrix, lib, Control, Report,
                              Matrix, DP, MP, MPP, SZ, RP, CP, BayesOptions)


class RNG(c.Structure):
    _fields_ = [("state", c.c_uint64)]


class KalmanModel(c.Structure):
    _fields_ = [("states", SZ)] + [(name, DP) for name in (
        "transition", "observation", "process_covariance", "measurement_covariance",
        "initial_mean", "initial_covariance")] + [(name, SZ) for name in (
            "transition_stride", "observation_stride", "process_stride", "measurement_stride")]


class KalmanResult(c.Structure):
    _fields_ = [(name, SZ) for name in ("steps", "variables", "states")] + [
        (name, DP) for name in ("predicted_mean", "predicted_covariance", "filtered_mean",
                               "filtered_covariance", "innovation", "innovation_covariance")] + [
        ("observed_count", c.POINTER(SZ)), ("log_likelihood", c.c_double), ("transition", DP)]


class SmoothResult(c.Structure):
    _fields_ = [("steps", SZ), ("states", SZ), ("mean", DP), ("covariance", DP)]


class LowessOptions(c.Structure):
    _fields_ = [("neighbours", SZ), ("robust", c.c_int), ("control", Control)]


class Spline(c.Structure):
    _fields_ = [("rows", SZ), ("cols", SZ)] + [(name, DP) for name in (
        "axis", "fitted", "second_derivatives", "objective")]


class ExtractResult(c.Structure):
    _fields_ = [("signals", MP), ("indices", c.POINTER(SZ)), ("counts", c.POINTER(SZ)),
                ("report", Report)]


class VCAOptions(c.Structure):
    _fields_ = [("seed", c.c_uint64), ("branch", c.c_int), ("svd_control", Control)]


class VCADiagnostics(c.Structure):
    _fields_ = [("snr_db", c.c_double), ("threshold_db", c.c_double),
                ("branch", c.c_int), ("svd_report", Report)]


class FIPPIOptions(c.Structure):
    _fields_ = [("control", Control)]


class ExtendedOptions(c.Structure):
    _fields_ = [("sampler", BayesOptions), ("reference_variance", c.c_double),
                ("group_variance", c.c_double), ("student_df", c.c_double)]


class ExtendedResult(c.Structure):
    _fields_ = [(name, SZ) for name in ("observations", "variables", "components",
        "groups", "samples", "chains", "sweeps")] + [(name, DP) for name in (
            "a", "group_signals", "global_signals", "baseline", "noise_variance", "precision")] + [
                ("group_ids", c.POINTER(SZ)), ("student_df", c.c_double)]


class BayesSmoothOptions(c.Structure):
    _fields_ = [("penalty", c.c_int)] + [(name, c.c_double) for name in (
        "lambda_", "ridge", "variance", "asymmetry")] + [(name, SZ) for name in (
            "warmup", "samples", "thin", "chains")] + [("seed", c.c_uint64)]


class BayesSmoothResult(c.Structure):
    _fields_ = [(name, SZ) for name in ("rows", "cols", "samples", "chains", "sweeps")] + [("draws", DP)]


def check_bayesian_smoothing():
    resultp = c.POINTER(BayesSmoothResult)
    fitting = abi("ita_bayes_smooth", [DP, SZ, SZ, DP, DP,
        c.POINTER(BayesSmoothOptions), c.POINTER(resultp)])
    destroy = abi("ita_bayes_smooth_free", [resultp], None)
    t = array([0., .2, .8, 1.5, 2.7])
    x = array([[1, -.3, .5, 2, .2]])
    mu = array([[.1, .2, 0, -.2, .3]])
    options = BayesSmoothOptions(1, .6, 1.3, .8, .5, 10, 50000, 1, 2, 911)
    cardinal = interpolate.CubicSpline(t, np.eye(len(t)), axis=0, bc_type="natural")
    k = np.zeros((len(t), len(t)))
    for left, right in zip(t[:-1], t[1:]):
        for z in [-1/np.sqrt(3), 1/np.sqrt(3)]:
            value = cardinal((left+right)/2 + (right-left)*z/2, nu=2)
            k += np.outer(value, value)*(right-left)/2
    q = options.lambda_*k + options.ridge*np.eye(len(t))
    covariance = np.linalg.inv(q+np.eye(len(t))/options.variance)
    mean = covariance @ (x[0]/options.variance+q@mu[0])
    out = resultp()
    assert fitting(ptr(x), 1, len(t), ptr(t), ptr(mu), c.byref(options), c.byref(out)) == 0
    draws = np.ctypeslib.as_array(out.contents.draws,
        shape=(options.chains*options.samples*len(t),)).copy().reshape(-1, len(t))
    assert_allclose(draws.mean(axis=0), mean, atol=.015)
    assert_allclose(np.cov(draws, rowvar=False), covariance, atol=.015)
    destroy(out)
    # lambda=0 decouples coordinates. A proper asymmetric likelihood can
    # therefore be checked using one-dimensional quadrature, including its
    # asymmetric posterior tails rather than only its MAP or residual.
    options.penalty, options.lambda_, options.ridge = 0, 0, .7
    options.asymmetry, options.warmup, options.seed = .1, 100, 717
    x = array([[1., 1., 1.]])
    def density(b):
        w = 2*(options.asymmetry if b < 1 else 1-options.asymmetry)
        return np.exp(-.5*options.ridge*b*b-.5*w*(1-b)**2/options.variance)
    normalisation = integrate.quad(density, -np.inf, 1)[0] + integrate.quad(density, 1, np.inf)[0]
    expected_mean = integrate.quad(lambda b: b*density(b), -np.inf, np.inf, points=None)[0]/normalisation
    expected_second = integrate.quad(lambda b: b*b*density(b), -np.inf, np.inf)[0]/normalisation
    def cdf(b):
        return integrate.quad(density, -np.inf, b, epsabs=1e-10)[0]/normalisation
    expected_quantiles = [optimize.brentq(lambda b: cdf(b)-probability, -15, 15)
                          for probability in [.1, .5, .9]]
    out = resultp()
    assert fitting(ptr(x), 1, 3, None, None, c.byref(options), c.byref(out)) == 0
    draws = np.ctypeslib.as_array(out.contents.draws,
        shape=(options.chains*options.samples*3,)).copy().reshape(-1, 3)
    assert_allclose(draws.mean(axis=0), expected_mean, atol=.018)
    assert_allclose(draws.var(axis=0), expected_second-expected_mean**2, atol=.025)
    assert_allclose(np.quantile(draws, [.1, .5, .9], axis=0), np.tile(expected_quantiles, (3, 1)).T, atol=.03)
    destroy(out)
    print("Bayesian smoothing: Gaussian physical curvature posterior and proper asymmetric scalar posterior quadrature passed")


class DrawSummary(c.Structure):
    _fields_ = [("draws", SZ), ("variables", SZ)] + [(name, DP) for name in (
        "mean", "standard_deviation", "lower", "median", "upper", "exceedance")]


def check_uncertainty():
    summaryp = c.POINTER(DrawSummary)
    summarise = abi("ita_draw_summarise", [DP, SZ, SZ, c.c_double, c.c_double, DP, c.POINTER(summaryp)])
    destroy = abi("ita_draw_summary_free", [summaryp], None)
    callback_type = c.CFUNCTYPE(c.c_int, DP, SZ, SZ, c.c_void_p, DP, SZ)
    propagation = abi("ita_draw_propagate", [DP, SZ, SZ, SZ, SZ, callback_type, c.c_void_p, MPP])
    rng = np.random.default_rng(929)
    x, thresholds = array(rng.normal(size=(51, 4))), array([0, .1, .5, -.2])
    out = summaryp()
    assert summarise(ptr(x), len(x), 4, .025, .975, ptr(thresholds), c.byref(out)) == 0
    for field, target in [("mean", x.mean(axis=0)), ("standard_deviation", x.std(axis=0, ddof=1)),
                          ("lower", np.quantile(x, .025, axis=0)), ("median", np.median(x, axis=0)),
                          ("upper", np.quantile(x, .975, axis=0)), ("exceedance", (x>thresholds).mean(axis=0))]:
        assert_allclose(np.ctypeslib.as_array(getattr(out.contents, field), shape=(4,)), target, atol=2e-14)
    destroy(out)
    @callback_type
    def transform(draw, rows, cols, context, output, count):
        values = np.ctypeslib.as_array(draw, shape=(rows*cols,))
        output[0], output[1] = np.sum(values**2), np.prod(values)
        return 0
    transformed = MP()
    assert propagation(ptr(x), len(x), 2, 2, 2, transform, None, c.byref(transformed)) == 0
    assert_allclose(take_matrix(transformed), np.column_stack(((x*x).sum(axis=1), x.prod(axis=1))), atol=3e-14)
    @callback_type
    def failure(draw, rows, cols, context, output, count):
        return 5
    transformed = MP()
    assert propagation(ptr(x), len(x), 2, 2, 2, failure, None, c.byref(transformed)) == 5
    assert not transformed
    print("Uncertainty: exact draw summaries, nonlinear per-draw propagation and fail-closed callbacks passed")


def check_extended_bayes():
    resultp = c.POINTER(ExtendedResult)
    fitting = abi("ita_bayes_extended_fit", [DP, SZ, SZ, SZ, c.POINTER(SZ), SZ,
        DP, SZ, DP, c.POINTER(ExtendedOptions), c.POINTER(resultp)])
    prediction = abi("ita_bayes_extended_predict", [resultp, c.c_int, c.c_uint64, MPP])
    destroy = abi("ita_bayes_extended_result_free", [resultp], None)
    base = BayesOptions(1500, 40000, 1, 2, 1291, 1, 1, 2, 1, .3, 0, .5)
    options = ExtendedOptions(base, .7, .4, 0)
    groups = np.ascontiguousarray([0, 0, 1, 1], dtype=np.uintp)
    a = array([[1.], [2.], [.5], [1.5]])
    x = array([[1.1, 2.3], [2.4, 4.1], [.8, .7], [2.1, 2.5]])
    references = array([[1.2, 2.]])
    out = resultp()
    assert fitting(ptr(x), 4, 2, 1, groups.ctypes.data_as(c.POINTER(SZ)), 2, ptr(references), 0,
                   ptr(a), c.byref(options), c.byref(out)) == 0
    count = base.samples*base.chains
    global_draws = np.ctypeslib.as_array(out.contents.global_signals, shape=(count*2,)).copy().reshape(count, 2)
    group_draws = np.ctypeslib.as_array(out.contents.group_signals, shape=(count*4,)).copy().reshape(count, 2, 2)
    # Joint vector per channel is [M, S_group0, S_group1]. The prior
    # precision is constructed directly from (M-m)^2/vM + sum(Sg-M)^2/vG.
    precision = np.array([[1/.7+2/.4, -1/.4, -1/.4],
                          [-1/.4, 1/.4, 0], [-1/.4, 0, 1/.4]])
    for g in range(2):
        ids = groups == g
        precision[g+1, g+1] += np.sum(a[ids, 0]**2)/base.fixed_variance
    covariance = np.linalg.inv(precision)
    for j in range(2):
        rhs = np.array([references[0, j]/.7, 0., 0.])
        for g in range(2):
            ids = groups == g
            rhs[g+1] = np.sum(a[ids, 0]*x[ids, j])/base.fixed_variance
        expected_mean = covariance @ rhs
        draws = np.column_stack((global_draws[:, j], group_draws[:, :, j]))
        assert_allclose(draws.mean(axis=0), expected_mean, atol=.02)
        assert_allclose(np.cov(draws, rowvar=False), covariance, atol=.02)
    # Propagating the same posterior draws must retain group identity and
    # reproduce each row's own contribution rather than a pooled signal.
    predicted = MP()
    assert prediction(out, 0, 93, c.byref(predicted)) == 0
    actual = take_matrix(predicted).reshape(count, 4, 2)
    assert_allclose(actual, a[None, :, :]*group_draws[:, groups, :], atol=2e-14)
    destroy(out)
    # With fixed A and S, each Student-t mixing precision has a known Gamma
    # posterior; this checks the robust likelihood's exact scale convention.
    options = ExtendedOptions(base, 0, 0, 4.)
    options.sampler.warmup = 10
    options.sampler.seed = 115
    out = resultp()
    assert fitting(ptr(x), 4, 2, 1, groups.ctypes.data_as(c.POINTER(SZ)), 2, ptr(references), 1,
                   ptr(a), c.byref(options), c.byref(out)) == 0
    omega = np.ctypeslib.as_array(out.contents.precision, shape=(count*8,)).copy().reshape(count, 4, 2)
    residual = x-a*references
    shape = (options.student_df+1)/2
    rate = (options.student_df+residual**2/base.fixed_variance)/2
    assert_allclose(omega.mean(axis=0), shape/rate, atol=.02, rtol=.015)
    assert_allclose(omega.var(axis=0), shape/rate**2, atol=.025, rtol=.025)
    for i, j in [(0, 0), (2, 1)]:
        assert_allclose(np.quantile(omega[:, i, j], [.1, .5, .9]),
                        stats.gamma.ppf([.1, .5, .9], shape, scale=1/rate[i, j]), atol=.025)
    destroy(out)
    # Marginalise the latent precisions numerically to test robust amplitude
    # inference, rather than just the independent precision conditionals.
    options.sampler.rate_a, options.sampler.fixed_variance = .7, .6
    options.sampler.warmup = 1500
    options.sampler.seed = 1088
    robust_y, robust_s = array([[.8, 1.5, 4.]]), array([[1., .5, 2.]])
    def density(amplitude):
        return np.exp(-options.sampler.rate_a*amplitude + np.sum(stats.t.logpdf(
            (robust_y[0]-amplitude*robust_s[0])/np.sqrt(options.sampler.fixed_variance),
            options.student_df)))
    mass = integrate.quad(density, 0, np.inf, epsabs=1e-11)[0]
    expected_mean = integrate.quad(lambda z: z*density(z), 0, np.inf)[0]/mass
    expected_second = integrate.quad(lambda z: z*z*density(z), 0, np.inf)[0]/mass
    quantiles = [optimize.brentq(lambda z: integrate.quad(density, 0, z)[0]/mass-probability,
                              0, 30) for probability in [.1, .5, .9]]
    out = resultp()
    assert fitting(ptr(robust_y), 1, 3, 1, None, 1, ptr(robust_s), 1,
                   None, c.byref(options), c.byref(out)) == 0
    draws = np.ctypeslib.as_array(out.contents.a, shape=(count,)).copy()
    assert abs(draws.mean()-expected_mean) < .02
    assert abs(draws.var()-(expected_second-expected_mean**2)) < .025
    assert_allclose(np.quantile(draws, [.1, .5, .9]), quantiles, atol=.03)
    # Training precision draws must not become replicated-noise precisions.
    replicated = MP()
    assert prediction(out, 1, 911, c.byref(replicated)) == 0
    first = take_matrix(replicated)
    training_precision = np.ctypeslib.as_array(out.contents.precision, shape=(count*3,))
    training_precision[:] = 1e6
    assert prediction(out, 1, 911, c.byref(replicated)) == 0
    assert np.array_equal(take_matrix(replicated), first)
    destroy(out)
    print("Bayesian extensions: hierarchical Gaussian posterior, robust Gamma conditionals and Student-t amplitude quadrature passed")


def check_extraction():
    resultp = c.POINTER(ExtractResult)
    vca = abi("ita_vca", [DP, SZ, SZ, SZ, c.POINTER(VCAOptions),
                          c.POINTER(resultp), c.POINTER(VCADiagnostics)])
    fippi = abi("ita_fippi", [DP, SZ, SZ, SZ, c.POINTER(FIPPIOptions), c.POINTER(resultp)])
    destroy = abi("ita_extract_free", [resultp], None)
    rng = np.random.default_rng(8021)
    references = array([[3, 1, 0, 0], [0, 4, 1, 0], [1, 0, 3, 1]])
    mixtures = np.vstack((np.eye(3), rng.dirichlet([2, 2, 2], size=40)))
    x = array(mixtures @ references)
    options = VCAOptions(14, 0, Control(200, 0, 1e-14))
    for branch in [0, 1, 2]:
        options.branch = branch
        out, diagnostic = resultp(), VCADiagnostics()
        assert vca(ptr(x), len(x), 4, 3, c.byref(options), c.byref(out), c.byref(diagnostic)) == 0
        indices = np.ctypeslib.as_array(out.contents.indices, shape=(3,)).copy()
        assert set(indices) == {0, 1, 2}
        if branch == 0:
            assert diagnostic.branch == 2 and diagnostic.snr_db > diagnostic.threshold_db
        selected = np.ctypeslib.as_array(out.contents.signals.contents.data, shape=(12,)).copy().reshape(3, 4)
        assert_allclose(selected, x[indices], atol=0)
        destroy(out)
        again = resultp()
        assert vca(ptr(x), len(x), 4, 3, c.byref(options), c.byref(again), None) == 0
        assert np.array_equal(np.ctypeslib.as_array(again.contents.indices, shape=(3,)), indices)
        destroy(again)
    # AUTO's low-SNR branch is exercised on strongly noisy data. Selected
    # rows must remain distinct observations; purity is not asserted.
    noisy = array(x+rng.normal(0, 1.5, x.shape))
    options.branch = 0
    out, diagnostic = resultp(), VCADiagnostics()
    assert vca(ptr(noisy), len(noisy), 4, 3, c.byref(options), c.byref(out), c.byref(diagnostic)) == 0
    assert diagnostic.branch == 1
    assert len(set(np.ctypeslib.as_array(out.contents.indices, shape=(3,)))) == 3
    destroy(out)
    # Deterministic purity iteration should be invariant under uniform
    # amplitude scaling and orthogonal coordinate permutation.
    options_f = FIPPIOptions(Control(100, 0, 0))
    selected_sets = []
    for values in [x, array(x*1e7), array(x[:, [3, 1, 0, 2]])]:
        out = resultp()
        assert fippi(ptr(values), len(x), 4, 3, c.byref(options_f), c.byref(out)) == 0
        count = out.contents.signals.contents.rows
        ids = np.ctypeslib.as_array(out.contents.indices, shape=(count,)).copy()
        assert count >= 3 and len(set(ids)) == count
        selected_sets.append(set(ids))
        destroy(out)
    assert selected_sets[0] == selected_sets[1] == selected_sets[2]
    print("Extraction: VCA high/low-SNR geometry and distinct reproducible rows; FIPPI scale/permutation invariance passed")


def check_smoothing():
    splinep = c.POINTER(Spline)
    lowess = abi("ita_lowess", [DP, SZ, SZ, DP, c.POINTER(LowessOptions), MPP, RP])
    fitting = abi("ita_spline_fit", [DP, SZ, SZ, DP, DP, c.c_double, c.POINTER(splinep)])
    evaluation = abi("ita_spline_evaluate", [splinep, DP, SZ, SZ, MPP])
    penalty = abi("ita_spline_penalty", [DP, SZ, MPP])
    destroy = abi("ita_spline_free", [splinep], None)
    rng = np.random.default_rng(891)
    axis = array([0, .1, .4, 1, 1.5, 2.8, 4])
    x = array(rng.normal(size=(3, len(axis))))
    weights = array(rng.uniform(.5, 2, size=len(axis)))
    evaluation_axis = array(np.linspace(axis[0], axis[-1], 41))
    for lam in [0, .01, 1, 1000]:
        out = splinep()
        assert fitting(ptr(x), len(x), len(axis), ptr(axis), ptr(weights), lam, c.byref(out)) == 0
        fit_values = np.ctypeslib.as_array(out.contents.fitted, shape=(x.size,)).copy().reshape(x.shape)
        objects = [(interpolate.CubicSpline(axis, row, bc_type="natural") if lam == 0 else
                    interpolate.make_smoothing_spline(axis, row, w=weights, lam=lam)) for row in x]
        assert_allclose(fit_values, [f(axis) for f in objects], atol=2e-9, rtol=2e-9)
        for derivative in range(4):
            values = MP()
            assert evaluation(out, ptr(evaluation_axis), len(evaluation_axis), derivative, c.byref(values)) == 0
            assert_allclose(take_matrix(values), [f(evaluation_axis, nu=derivative) for f in objects],
                            atol=2e-8, rtol=2e-8)
        destroy(out)
    out = MP()
    assert penalty(ptr(axis), len(axis), c.byref(out)) == 0
    k = take_matrix(out)
    # Integrate products of second derivatives of natural cubic cardinal
    # functions. On each interval these derivatives are linear; a two-point
    # Gauss-Legendre rule is therefore exact for their quadratic products.
    cardinal = interpolate.CubicSpline(axis, np.eye(len(axis)), axis=0, bc_type="natural")
    expected_k = np.zeros_like(k)
    for left, right in zip(axis[:-1], axis[1:]):
        for z in [-1/np.sqrt(3), 1/np.sqrt(3)]:
            value = cardinal((left+right)/2 + (right-left)*z/2, nu=2)
            expected_k += np.outer(value, value)*(right-left)/2
    assert_allclose(k, expected_k, atol=2e-10, rtol=2e-11)
    assert_allclose(k@np.ones(len(axis)), 0, atol=1e-10)
    assert_allclose(k@axis, 0, atol=1e-10)
    # A single LOWESS pass has a closed weighted-linear-regression target.
    # Choose irregular coordinates to avoid ambiguous equal-distance ties.
    axis = array(np.cumsum(rng.uniform(.1, 1, size=31)))
    x = array(rng.normal(size=(3, len(axis))) + np.sin(axis))
    options = LowessOptions(11, 0, Control(20, 0, 1e-9))
    out = MP()
    assert lowess(ptr(x), len(x), len(axis), ptr(axis), c.byref(options), c.byref(out), None) == 0
    expected = np.empty_like(x)
    for j, centre in enumerate(axis):
        ids = np.argsort(np.abs(axis-centre))[:options.neighbours]
        width = np.max(np.abs(axis[ids]-centre))
        weights = (1-(np.abs(axis[ids]-centre)/width)**3)**3
        design = np.column_stack((np.ones(len(ids)), axis[ids]-centre))
        for row, y in enumerate(x):
            expected[row, j] = np.linalg.lstsq(design*np.sqrt(weights[:, None]),
                                              y[ids]*np.sqrt(weights), rcond=None)[0][0]
    assert_allclose(take_matrix(out), expected, atol=2e-12, rtol=2e-12)
    print("Smoothing: physical natural/smoothing splines and derivatives vs SciPy, exact curvature, LOWESS WLS passed")


def gaussian_condition(mean, covariance, observation, h, noise):
    if len(observation) == 0:
        return mean.copy(), covariance.copy()
    predictive = h @ covariance @ h.T + noise
    gain = np.linalg.solve(predictive, h @ covariance).T
    return (mean+gain@(observation-h@mean),
            covariance-gain@h@covariance)


def check_kalman():
    kp, sp = c.POINTER(KalmanResult), c.POINTER(SmoothResult)
    bytep = c.POINTER(c.c_ubyte)
    filtering = abi("ita_kalman_filter", [DP, SZ, SZ, bytep, c.POINTER(KalmanModel), c.POINTER(kp)])
    smoothing = abi("ita_kalman_smooth", [kp, c.POINTER(sp)])
    sampling = abi("ita_kalman_sample", [kp, SZ, c.POINTER(RNG), MPP])
    free_filter = abi("ita_kalman_result_free", [kp], None)
    free_smooth = abi("ita_kalman_smooth_result_free", [sp], None)
    seed = abi("ita_rng_seed", [c.POINTER(RNG), c.c_uint64], None)
    n, d, p = 6, 2, 2
    transitions = array([[[.8+.02*t, .2], [0, .9-.01*t]] for t in range(n-1)])
    h = array([[1, .3], [-.2, 1]])
    q = array([[.12, .02], [.02, .1]])
    r = array([[.4, .1], [.1, .6]])
    initial_mean = array([.4, -.1])
    initial_covariance = array([[1, .2], [.2, .6]])
    y = array([[.2, 1], [.4, .6], [np.nan, np.nan], [1.2, .8], [.5, np.nan], [.9, .2]])
    mask = np.ascontiguousarray(np.isfinite(y), dtype=np.uint8)
    model = KalmanModel(d, ptr(transitions), ptr(h), ptr(q), ptr(r), ptr(initial_mean),
                        ptr(initial_covariance), d*d, 0, 0, 0)
    # Construct the full latent prior by block covariances, then condition it
    # in one dense Gaussian solve. No Kalman recursions are used by this oracle.
    prior_mean = np.empty(n*d)
    prior_covariance = np.zeros((n*d, n*d))
    prior_mean[:d] = initial_mean
    prior_covariance[:d, :d] = initial_covariance
    for t in range(1, n):
        current, previous = slice(t*d, (t+1)*d), slice((t-1)*d, t*d)
        f = transitions[t-1]
        prior_mean[current] = f @ prior_mean[previous]
        prior_covariance[current, :t*d] = f @ prior_covariance[previous, :t*d]
        prior_covariance[:t*d, current] = prior_covariance[current, :t*d].T
        prior_covariance[current, current] = f @ prior_covariance[previous, previous] @ f.T + q
    full_h = linalg.block_diag(*[h]*n)
    full_r = linalg.block_diag(*[r]*n)
    present = mask.ravel().astype(bool)
    observed_y = y.ravel()[present]
    observed_h = full_h[present]
    observed_r = full_r[np.ix_(present, present)]
    posterior_mean, posterior_covariance = gaussian_condition(
        prior_mean, prior_covariance, observed_y, observed_h, observed_r)
    out = kp()
    assert filtering(ptr(y), n, p, mask.ctypes.data_as(bytep), c.byref(model), c.byref(out)) == 0
    smooth = sp()
    assert smoothing(out, c.byref(smooth)) == 0
    actual_mean = np.ctypeslib.as_array(smooth.contents.mean, shape=(n*d,)).copy()
    actual_covariance = np.ctypeslib.as_array(smooth.contents.covariance,
                                             shape=(n*d*d,)).copy().reshape(n, d, d)
    assert_allclose(actual_mean, posterior_mean, atol=2e-12, rtol=2e-12)
    for t in range(n):
        assert_allclose(actual_covariance[t], posterior_covariance[t*d:(t+1)*d, t*d:(t+1)*d], atol=2e-12)
    filtered_mean = np.ctypeslib.as_array(out.contents.filtered_mean, shape=(n*d,)).copy()
    filtered_covariance = np.ctypeslib.as_array(out.contents.filtered_covariance,
                                               shape=(n*d*d,)).copy().reshape(n, d, d)
    for t in range(n):
        prefix = mask.ravel().astype(bool).copy()
        prefix[(t+1)*p:] = False
        mean, covariance = gaussian_condition(prior_mean, prior_covariance,
            y.ravel()[prefix], full_h[prefix], full_r[np.ix_(prefix, prefix)])
        sl = slice(t*d, (t+1)*d)
        assert_allclose(filtered_mean[sl], mean[sl], atol=2e-12)
        assert_allclose(filtered_covariance[t], covariance[sl, sl], atol=2e-12)
    predictive_mean = observed_h @ prior_mean
    predictive_covariance = observed_h @ prior_covariance @ observed_h.T + observed_r
    assert_allclose(out.contents.log_likelihood,
                    stats.multivariate_normal.logpdf(observed_y, predictive_mean, predictive_covariance), atol=3e-12)
    rng = RNG()
    seed(c.byref(rng), 771)
    draws = MP()
    assert sampling(out, 50000, c.byref(rng), c.byref(draws)) == 0
    paths = take_matrix(draws)
    assert_allclose(paths.mean(axis=0), posterior_mean, atol=.015)
    assert_allclose(np.cov(paths, rowvar=False), posterior_covariance, atol=.015)
    free_smooth(smooth)
    free_filter(out)
    print("Kalman: missing-data multivariate filter/RTS/likelihood vs batch Gaussian; FFBS full path covariance passed")


def main():
    check_smoothing()
    check_extraction()
    check_kalman()
    check_extended_bayes()
    check_bayesian_smoothing()
    check_uncertainty()
    print("Independent extension checks passed")


if __name__ == "__main__":
    main()
