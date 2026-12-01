#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins
# SPDX-License-Identifier: MIT
"""Independent numerical checks using NumPy and SciPy (test dependencies only).

Run with an Itauba shared-library path, e.g.:
    python3 tests/reference_checks.py build/libitauba.so

These tests call the public C ABI through ctypes. They do not import Specimage.
"""
import ctypes as c
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy import ndimage, optimize, signal, sparse, stats
from scipy.sparse.linalg import spsolve


class Control(c.Structure):
    _fields_ = [("max_iter", c.c_size_t), ("abs_tol", c.c_double),
                ("rel_tol", c.c_double)]


class Report(c.Structure):
    _fields_ = [("reason", c.c_int), ("iterations", c.c_size_t),
                ("objective", c.c_double)]


class Matrix(c.Structure):
    _fields_ = [("rows", c.c_size_t), ("cols", c.c_size_t),
                ("data", c.POINTER(c.c_double))]


DP = c.POINTER(c.c_double)
MP = c.POINTER(Matrix)
MPP = c.POINTER(MP)
SZ = c.c_size_t
RP = c.POINTER(Report)
CP = c.POINTER(Control)
lib = c.CDLL(str(Path(sys.argv[1] if len(sys.argv) > 1 else
                      "build/libitauba.so").resolve()))
lib.ita_matrix_free.argtypes = [MP]
lib.ita_free.argtypes = [c.c_void_p]


def abi(name, args, result=c.c_int):
    function = getattr(lib, name)
    function.argtypes, function.restype = args, result
    return function


def ptr(array):
    assert array.dtype == np.float64 and array.flags.c_contiguous
    return array.ctypes.data_as(DP)


def array(values):
    return np.ascontiguousarray(values, dtype=np.float64)


def take_matrix(out):
    assert bool(out)
    m = out.contents
    values = np.ctypeslib.as_array(m.data, shape=(m.rows * m.cols,)).copy()
    values = values.reshape(m.rows, m.cols)
    lib.ita_matrix_free(out)
    return values


def check_qr():
    solve = abi("ita_lstsq", [DP, SZ, SZ, DP, DP])
    rng = np.random.default_rng(392)
    for m, n in [(7, 1), (20, 6), (6, 6), (100, 8)]:
        a = array(rng.normal(size=(m, n)))
        y = array(rng.normal(size=m))
        original = a.copy(), y.copy()
        actual = np.empty(n)
        assert solve(ptr(a), m, n, ptr(y), ptr(actual)) == 0
        expected = np.linalg.lstsq(a, y, rcond=None)[0]
        assert_allclose(actual, expected, rtol=3e-11, atol=3e-12)
        assert np.array_equal(a, original[0]) and np.array_equal(y, original[1])
    # Pivoting and a nearly collinear design should retain useful accuracy.
    t = np.linspace(-1, 1, 61)
    a = array(np.column_stack((t * 1e-4, np.ones(t.size), t + 1e-7*t*t)))
    y = array(a @ np.array([2., -3., 4.]))
    actual = np.empty(3)
    assert solve(ptr(a), len(t), 3, ptr(y), ptr(actual)) == 0
    assert_allclose(a @ actual, y, atol=2e-12)
    a = array([[1, 2], [2, 4], [3, 6]])
    y, actual = array([1, 2, 3]), np.empty(2)
    assert solve(ptr(a), 3, 2, ptr(y), ptr(actual)) == 4  # rank deficiency
    a[0, 0] = np.nan
    assert solve(ptr(a), 3, 2, ptr(y), ptr(actual)) == 1
    assert solve(ptr(a), 0, 2, ptr(y), ptr(actual)) == 1
    print("QR: random, pivoted/ill-conditioned, rank-deficient and invalid cases passed")


class UnmixResult(c.Structure):
    _fields_ = [("a", MP), ("s", MP), ("residual", MP), ("report", Report),
                ("history", DP), ("history_length", SZ)]


def check_fixed_fitting():
    resultp = c.POINTER(UnmixResult)
    fit = abi("ita_fit", [DP, SZ, SZ, DP, SZ, c.c_int, CP,
                           c.POINTER(resultp)])
    destroy = abi("ita_unmix_result_free", [resultp], None)
    rng = np.random.default_rng(4481)
    control = Control(2000, 1e-16, 1e-11)
    for k, p in [(1, 5), (3, 7), (5, 6)]:
        references = array(rng.uniform(.01, 2, size=(k, p)))
        x = array(rng.normal(size=(13, p)))
        before = x.copy(), references.copy()
        for method in range(3):
            out = resultp()
            assert fit(ptr(x), len(x), p, ptr(references), k, method,
                       c.byref(control), c.byref(out)) == 0
            result = out.contents
            a = np.ctypeslib.as_array(result.a.contents.data,
                                     shape=(len(x)*k,)).copy().reshape(len(x), k)
            residual = np.ctypeslib.as_array(result.residual.contents.data,
                                            shape=x.shape).copy()
            assert_allclose(residual, x - a @ references, atol=3e-12)
            if method == 0:
                expected = np.linalg.lstsq(references.T, x.T, rcond=None)[0].T
                assert_allclose(a, expected, atol=3e-10, rtol=3e-10)
            elif method == 1:
                expected = np.array([optimize.nnls(references.T, row)[0] for row in x])
                assert_allclose(a, expected, atol=3e-9, rtol=3e-9)
            else:
                assert np.min(a) >= -1e-12
                assert_allclose(a.sum(axis=1), 1, atol=3e-12)
                for row, answer in zip(x, a):
                    oracle = optimize.minimize(
                        lambda z: .5*np.sum((z @ references-row)**2),
                        np.full(k, 1/k),
                        jac=lambda z: (z @ references-row) @ references.T,
                        bounds=[(0, None)]*k,
                        constraints={"type": "eq", "fun": lambda z: z.sum()-1,
                                     "jac": lambda z: np.ones(k)},
                        method="SLSQP", options={"ftol": 1e-12, "maxiter": 2000})
                    assert oracle.success
                    expected_rss = np.sum((oracle.x @ references-row)**2)
                    actual_rss = np.sum((answer @ references-row)**2)
                    assert_allclose(actual_rss, expected_rss, atol=2e-9, rtol=2e-9)
                    assert_allclose(answer, oracle.x, atol=3e-6, rtol=3e-6)
            assert_allclose(result.report.objective, np.sum(residual**2), rtol=2e-12,
                            atol=2e-12)
            destroy(out)
        assert np.array_equal(x, before[0]) and np.array_equal(references, before[1])
    # The equality changes the optimum: rescaling NNLS is not FCLS.
    references = array([[1, 0], [0, 2]])
    x = array([[2, 2]])
    out = resultp()
    assert fit(ptr(x), 1, 2, ptr(references), 2, 2, c.byref(control), c.byref(out)) == 0
    actual = np.ctypeslib.as_array(out.contents.a.contents.data, shape=(2,)).copy()
    assert_allclose(actual, [.4, .6], atol=2e-10)
    assert np.linalg.norm(actual - np.array([2/3, 1/3])) > .1
    destroy(out)
    # A rank-deficient reference matrix must not silently produce unstable fits.
    references = array([[1, 2, 3], [2, 4, 6]])
    x = array([[1, 2, 3]])
    out = resultp()
    assert fit(ptr(x), 1, 3, ptr(references), 2, 0, c.byref(control), c.byref(out)) == 4
    assert not out
    print("Fixed fitting: NumPy UCLS, SciPy NNLS/SLSQP FCLS, boundary and rank cases passed")


class BayesOptions(c.Structure):
    _fields_ = [(name, SZ) for name in ("warmup", "samples", "thin", "chains")] + [
        ("seed", c.c_uint64)] + [(name, c.c_double) for name in (
            "rate_a", "rate_s", "noise_shape", "noise_scale", "fixed_variance",
            "baseline_lambda", "baseline_ridge")]


class BayesResult(c.Structure):
    _fields_ = [(name, SZ) for name in (
        "observations", "variables", "components", "samples", "chains", "sweeps"
    )] + [(name, DP) for name in ("a", "s", "baseline", "noise_variance")]


def check_bayesian_posteriors():
    resultp = c.POINTER(BayesResult)
    sample = abi("ita_bayes_fit", [DP, SZ, SZ, SZ, DP, SZ, DP,
                                   c.POINTER(BayesOptions), c.POINTER(resultp)])
    destroy = abi("ita_bayes_result_free", [resultp], None)
    options = BayesOptions(100, 30000, 1, 2, 1889, 1, 1, 2, 1, 1, 0, .5)
    # With fixed S=1, sigma^2=1, y=2, Exp(rate=1), the posterior is
    # N(1,1) conditioned on A>=0. Draws are independent conditional updates.
    x, reference = array([[2]]), array([[1]])
    out = resultp()
    assert sample(ptr(x), 1, 1, 1, ptr(reference), 1, None,
                  c.byref(options), c.byref(out)) == 0
    draw = np.ctypeslib.as_array(out.contents.a, shape=(60000,)).copy()
    expected_mean, expected_variance = stats.truncnorm.stats(-1, np.inf,
                                                            loc=1, scale=1,
                                                            moments="mv")
    assert abs(draw.mean()-expected_mean) < .018
    assert abs(draw.var()-expected_variance) < .025
    assert_allclose(np.quantile(draw, [.1, .5, .9]),
                    stats.truncnorm.ppf([.1, .5, .9], -1, np.inf, loc=1), atol=.025)
    assert np.all(draw >= 0)
    assert_allclose(np.ctypeslib.as_array(out.contents.s, shape=(60000,)), 1)
    destroy(out)
    # Zero reference removes A from the likelihood. The entire smooth
    # baseline posterior is a multivariate normal with known precision.
    p = 5
    x = array([[1., -2., .2, 3., 1.]])
    reference = array(np.zeros((1, p)))
    options.baseline_lambda, options.baseline_ridge = 3.5, .7
    options.fixed_variance = .8
    options.seed = 221
    out = resultp()
    assert sample(ptr(x), 1, p, 1, ptr(reference), 1, None,
                  c.byref(options), c.byref(out)) == 0
    baseline = np.ctypeslib.as_array(out.contents.baseline,
                                    shape=(60000*p,)).copy().reshape(-1, p)
    differences = np.diff(np.eye(p), n=2, axis=0)
    precision = (options.baseline_lambda*differences.T @ differences +
                 np.eye(p)*(options.baseline_ridge + 1/options.fixed_variance))
    covariance = np.linalg.inv(precision)
    mean = covariance @ x[0]/options.fixed_variance
    assert_allclose(baseline.mean(axis=0), mean, atol=.015)
    assert_allclose(np.cov(baseline, rowvar=False), covariance, atol=.015)
    destroy(out)
    # A nonzero reference couples amplitudes and baselines. Integrate B out
    # independently to calculate A's marginal truncated-normal posterior,
    # then use conditional-normal identities for the marginal B moments.
    reference = array([[0., .5, 2., 1., .1]])
    x = array(1.4*reference + np.array([[.2, .1, -.1, .2, .3]]))
    options.warmup, options.samples, options.chains = 1000, 60000, 2
    options.rate_a = .7
    options.baseline_lambda, options.baseline_ridge = 2., 3.
    options.seed = 8401
    prior_precision = options.baseline_lambda*differences.T @ differences + np.eye(p)*options.baseline_ridge
    observation_covariance = options.fixed_variance*np.eye(p) + np.linalg.inv(prior_precision)
    inverse_cs = np.linalg.solve(observation_covariance, reference[0])
    h = reference[0] @ inverse_cs
    marginal_location = (inverse_cs @ x[0] - options.rate_a)/h
    marginal_sd = np.sqrt(1/h)
    lower = -marginal_location/marginal_sd
    amplitude_mean, amplitude_variance = stats.truncnorm.stats(
        lower, np.inf, loc=marginal_location, scale=marginal_sd, moments="mv")
    conditional_covariance = np.linalg.inv(prior_precision + np.eye(p)/options.fixed_variance)
    g = conditional_covariance @ reference[0]/options.fixed_variance
    baseline_mean = conditional_covariance @ (x[0]-reference[0]*amplitude_mean)/options.fixed_variance
    baseline_covariance = conditional_covariance + np.outer(g, g)*amplitude_variance
    out = resultp()
    assert sample(ptr(x), 1, p, 1, ptr(reference), 1, None,
                  c.byref(options), c.byref(out)) == 0
    count = options.samples*options.chains
    amplitudes = np.ctypeslib.as_array(out.contents.a, shape=(count,)).copy()
    baselines = np.ctypeslib.as_array(out.contents.baseline,
                                     shape=(count*p,)).copy().reshape(count, p)
    assert abs(amplitudes.mean()-amplitude_mean) < .015
    assert abs(amplitudes.var()-amplitude_variance) < .015
    assert_allclose(np.quantile(amplitudes, [.1, .5, .9]), stats.truncnorm.ppf(
        [.1, .5, .9], lower, np.inf, loc=marginal_location, scale=marginal_sd), atol=.025)
    assert_allclose(baselines.mean(axis=0), baseline_mean, atol=.015)
    assert_allclose(np.cov(baselines, rowvar=False), baseline_covariance, atol=.015)
    # Negative posterior covariance of A and its fitted baseline is part of
    # the joint uncertainty and would be lost by independent factor draws.
    joint_covariance = np.cov(np.column_stack((amplitudes, baselines)), rowvar=False)
    assert_allclose(joint_covariance[0, 1:], -g*amplitude_variance, atol=.015)
    destroy(out)
    print("Bayesian: scalar and joint amplitude/smooth-baseline posterior moments and quantiles passed")


class BaselineOptions(c.Structure):
    _fields_ = [("method", c.c_int), ("lambda_", c.c_double),
                ("asymmetry", c.c_double), ("order", SZ), ("window", SZ),
                ("control", Control)]


def check_signals():
    normalise = abi("ita_normalise", [DP, SZ, SZ, c.c_int, DP, MPP])
    savgol = abi("ita_savgol", [DP, SZ, SZ, DP, SZ, SZ, SZ, MPP])
    resample = abi("ita_resample", [DP, SZ, SZ, DP, DP, SZ, MPP])
    baseline = abi("ita_baseline", [DP, SZ, SZ, DP,
                                     c.POINTER(BaselineOptions), MPP, RP])
    correction = abi("ita_baseline_correct", [DP, SZ, SZ, DP,
                                              c.POINTER(BaselineOptions), MPP, RP])
    emsc = abi("ita_emsc", [DP, SZ, SZ, DP, DP, SZ, MPP])
    percentile = abi("ita_subtract_percentile", [DP, SZ, SZ, c.c_double, MPP])
    rng = np.random.default_rng(714)
    t = array(np.linspace(12, 34, 81))
    x = array(rng.uniform(.1, 2, size=(4, len(t))))
    targets = [x/np.trapezoid(x, x=t, axis=1)[:, None],
               x/x.sum(axis=1)[:, None], x/x.mean(axis=1)[:, None],
               x/np.linalg.norm(x, axis=1)[:, None],
               (x-x.min(axis=1)[:, None])/np.ptp(x, axis=1)[:, None],
               x-x.min(axis=1)[:, None],
               (x-x.mean(axis=1)[:, None])/x.std(axis=1)[:, None]]
    for method, expected in enumerate(targets):
        out = MP()
        assert normalise(ptr(x), len(x), len(t), method, ptr(t), c.byref(out)) == 0
        assert_allclose(take_matrix(out), expected, atol=3e-13, rtol=3e-13)
    cancellation = array([[1., -1.]])
    out = MP()
    assert normalise(ptr(cancellation), 1, 2, 1, None, c.byref(out)) == 5
    assert not out
    for derivative in (0, 1, 2):
        out = MP()
        assert savgol(ptr(x), len(x), len(t), ptr(t), 9, 3, derivative, c.byref(out)) == 0
        expected = signal.savgol_filter(x, 9, 3, deriv=derivative,
                                        delta=t[1]-t[0], axis=1, mode="interp")
        assert_allclose(take_matrix(out), expected, atol=4e-11, rtol=4e-11)
    uneven = t.copy()
    uneven[40] += .02
    out = MP()
    assert savgol(ptr(x), len(x), len(t), ptr(uneven), 9, 3, 1, c.byref(out)) == 1
    new_t = array(np.linspace(t[0]+.1, t[-1]-.1, 53))
    out = MP()
    assert resample(ptr(x), len(x), len(t), ptr(t), ptr(new_t), len(new_t), c.byref(out)) == 0
    assert_allclose(take_matrix(out), [np.interp(new_t, t, row) for row in x], atol=3e-14)
    # Fixed iteration count, independently solved by a general sparse solver.
    options = BaselineOptions(0, 1e4, .03, 3, 9, Control(15, 0, 0))
    values = array(x + np.exp(-((t-23)/1.4)**2)[None, :]*6)
    out = MP()
    reports = (Report*len(x))()
    assert baseline(ptr(values), len(x), len(t), ptr(t), c.byref(options),
                    c.byref(out), reports) == 6
    actual = take_matrix(out)
    d = sparse.diags([np.ones(len(t)-2), -2*np.ones(len(t)-2), np.ones(len(t)-2)],
                     [0, 1, 2], shape=(len(t)-2, len(t)), format="csc")
    expected = []
    for row in values:
        weights = np.ones(len(t))
        for _ in range(15):
            answer = spsolve(sparse.diags(weights, format="csc") + options.lambda_*(d.T@d),
                             weights*row)
            weights = np.where(row > answer, options.asymmetry, 1-options.asymmetry)
        expected.append(answer)
    assert_allclose(actual, expected, atol=2e-9, rtol=2e-9)
    assert all(r.reason == 3 and r.iterations == 15 for r in reports)
    out = MP()
    assert correction(ptr(values), len(x), len(t), ptr(t), c.byref(options),
                      c.byref(out), None) == 6
    residual = take_matrix(out)
    assert_allclose(residual, values-actual, atol=2e-12)
    assert residual.min() < 0
    options.method = 3
    out = MP()
    assert baseline(ptr(values), len(x), len(t), ptr(t), c.byref(options), c.byref(out), None) == 0
    assert_allclose(take_matrix(out), ndimage.grey_opening(values, size=(1, 9), mode="nearest"), atol=1e-14)
    # The one-iteration polynomial target is ordinary least squares on a
    # scaled physical axis; later clipping is intentionally not an oracle.
    options.method = 1
    options.control = Control(1, 0, 0)
    out = MP()
    assert baseline(ptr(values), len(x), len(t), ptr(t), c.byref(options), c.byref(out), None) == 6
    vander = np.polynomial.polynomial.polyvander(2*(t-t[0])/(t[-1]-t[0])-1, 3)
    assert_allclose(take_matrix(out), (vander@np.linalg.lstsq(vander, values.T, rcond=None)[0]).T,
                    atol=3e-12)
    reference = array(np.exp(-((t-23)/1.4)**2))
    values = array(np.vstack((3*reference+2+.1*t, .4*reference-1+.3*t)))
    out = MP()
    assert emsc(ptr(values), 2, len(t), ptr(t), ptr(reference), 1, c.byref(out)) == 0
    assert_allclose(take_matrix(out), np.tile(reference, (2, 1)), atol=4e-13)
    bad_ref = array(t)
    out = MP()
    assert emsc(ptr(values), 2, len(t), ptr(t), ptr(bad_ref), 1, c.byref(out)) == 4
    assert not out
    for q in (0, .19, .5, 1):
        out = MP()
        assert percentile(ptr(x), len(x), len(t), q, c.byref(out)) == 0
        assert_allclose(take_matrix(out), x-np.quantile(x, q, axis=0), atol=3e-14)
    print("Signals: NumPy normalisation/interpolation, SciPy SG/opening/AsLS, polynomial and EMSC passed")


class PCAResult(c.Structure):
    _fields_ = [(name, SZ) for name in ("observations", "variables", "components")] + [
        (name, DP) for name in ("mean", "singular_values", "scores", "loadings", "variance_ratio")]


def check_pca():
    resultp = c.POINTER(PCAResult)
    pca = abi("ita_pca", [DP, SZ, SZ, SZ, CP, c.POINTER(resultp), RP])
    reconstruct = abi("ita_pca_reconstruct", [resultp, DP, SZ, MPP])
    destroy = abi("ita_pca_free", [resultp], None)
    rng = np.random.default_rng(611)
    control = Control(200, 0, 1e-13)
    for n, p in [(30, 7), (5, 15), (8, 8)]:
        x = array(rng.normal(size=(n, p)) + np.arange(p))
        centred = x-x.mean(axis=0)
        u, singular, vt = np.linalg.svd(centred, full_matrices=False)
        for k in (2, min(n, p)):
            out, report = resultp(), Report()
            assert pca(ptr(x), n, p, k, c.byref(control), c.byref(out), c.byref(report)) == 0
            actual_s = np.ctypeslib.as_array(out.contents.singular_values, shape=(k,)).copy()
            assert_allclose(actual_s, singular[:k], atol=2e-12, rtol=3e-11)
            reconstruction = MP()
            assert reconstruct(out, None, n, c.byref(reconstruction)) == 0
            expected = (u[:, :k]*singular[:k])@vt[:k] + x.mean(axis=0)
            assert_allclose(take_matrix(reconstruction), expected, atol=3e-11, rtol=3e-11)
            destroy(out)
    print("PCA: NumPy SVD values and low/full-rank reconstructions on tall, wide and square matrices passed")


def main():
    check_qr()
    check_signals()
    check_pca()
    check_fixed_fitting()
    check_bayesian_posteriors()
    print("Independent reference checks passed")


if __name__ == "__main__":
    main()
