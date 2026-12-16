"""Native signal-binding checks against exact polynomial/additive fixtures.

The numerical C suites have independent SciPy references. These checks focus on
Python conversion, ownership, option validation and physical-coordinate units;
all except the explicitly optional NumPy tests use the standard library only.
"""
import gc
import math
import statistics
import unittest

import itauba as it

try:
    import numpy as np
except ImportError:
    np = None


class SignalBindings(unittest.TestCase):
    """Check closed-form signal fixtures and recoverable numerical failures."""

    def assertVectorClose(self, actual, expected, places=11):
        self.assertEqual(len(actual), len(expected))
        for value, wanted in zip(actual, expected):
            self.assertAlmostEqual(value, wanted, places=places)

    def test_all_normalisations_and_constant_signals(self):
        values = [2., 4., 6.]
        norm = math.sqrt(sum(x * x for x in values))
        sd = statistics.pstdev(values)
        expected = dict(area=[.25, .5, .75], sum=[1/6, 1/3, .5],
                        mean=[.5, 1, 1.5], vector=[x/norm for x in values],
                        range=[0, .5, 1], zero=[0, 2, 4],
                        zscore=[(x-4)/sd for x in values])
        for method, wanted in expected.items():
            with self.subTest(method=method):
                self.assertVectorClose(it.normalise(values, method=method,
                                                    axis=[0, 1, 2]).tolist()[0], wanted)
        for method in ("range", "zero", "zscore"):
            self.assertEqual(it.normalise([4, 4, 4], method=method).tolist(), [[0, 0, 0]])
        with self.assertRaises(it.Error) as error:
            it.normalise([-1, 1], method="sum")
        self.assertEqual(error.exception.status, it.Status.NUMERIC)

    def test_interpolation_and_polynomial_derivative_units(self):
        axis = [j / 4 for j in range(21)]
        quadratic = [3*t*t + 2*t + 5 for t in axis]
        for order, wanted in ((0, quadratic), (1, [6*t+2 for t in axis]),
                              (2, [6]*len(axis))):
            result = it.savgol(quadratic, axis, window=7, order=2, derivative=order)
            self.assertVectorClose(result.tolist()[0], wanted, places=9)
        self.assertEqual(it.resample([1, 3, 5], [0, 1, 2], [.5, 1.5]).tolist(), [[2, 4]])
        self.assertEqual(it.difference([1, 3, 7]).tolist(), [[2, 4]])
        with self.assertRaises(it.Error):
            it.savgol(quadratic, [t + (.01 if j == 3 else 0)
                                 for j, t in enumerate(axis)], window=7)

    def test_baseline_methods_and_retained_iteration_limit(self):
        peak = [2, 2, 2, 2, 20, 2, 2, 2, 2]
        corrected = it.baseline_correct(peak, options={"method": "rubberband"})
        self.assertEqual(corrected["values"].tolist(), [[0, 0, 0, 0, 18, 0, 0, 0, 0]])
        opened = it.baseline(peak, options={"method": "opening", "window": 3})
        self.assertEqual(opened["values"].tolist(), [[2]*9])
        line = [1, 3, 5, 7, 9, 11, 13]
        polynomial = it.baseline(line, options={"method": "polynomial", "order": 1})
        self.assertVectorClose(polynomial["values"].tolist()[0], line)
        with self.assertRaises(it.ConvergenceError) as failure:
            it.baseline(peak, options={"lambda": 1000, "control": {
                "max_iter": 1, "abs_tol": 0, "rel_tol": 0}})
        error = failure.exception
        self.assertEqual(error.result["values"].shape, (1, 9))
        self.assertEqual(error.report[0]["reason"], it.StopReason.LIMIT)
        self.assertEqual(error.report[0]["iterations"], 1)

    def test_adaptive_baseline_dispatch(self):
        line = [1 + .2*j for j in range(21)]
        for method in ("arpls", "airpls"):
            with self.subTest(method=method):
                estimate = it.run_model(method, line, estimate=True)
                direct = it.baseline(line, options={"method": method})
                corrected = it.run_model(method, line)
                self.assertEqual(estimate["values"].tolist(), direct["values"].tolist())
                self.assertVectorClose(corrected["values"].tolist()[0], [0]*len(line), places=7)
        with self.assertRaises(TypeError):
            it.run_model("arpls", line, options={"method": "airpls"})

    def test_despike_mask_and_percentile(self):
        peak = [2, 2, 2, 2, 20, 2, 2, 2, 2]
        corrected = it.despike(peak, threshold=8)
        self.assertEqual(corrected["values"].tolist(), [[2]*9])
        self.assertEqual(corrected["mask"].tolist(), [[0, 0, 0, 0, 1, 0, 0, 0, 0]])
        residual = it.subtract_percentile([[2, 4], [3, 6], [7, 8]], q=.5)
        self.assertEqual(residual.tolist(), [[-1, -2], [0, 0], [4, 2]])

    def test_emsc_and_median_polish_reconstruction(self):
        axis = list(range(7))
        reference = [0, 0, 1, 5, 1, 0, 0]
        measured = [3*r + 2 + .5*t for r, t in zip(reference, axis)]
        self.assertVectorClose(it.emsc(measured, axis=axis, reference=reference,
                                       order=1).tolist()[0], reference)
        observed = [[1, 2, 3, 4], [3, 4, 5, 6], [-1, 0, 1, 2]]
        polish = it.median_polish(observed)
        for i, row in enumerate(observed):
            for j, wanted in enumerate(row):
                reconstructed = (polish["residual"][i, j] + polish["row_effects"][i, 0]
                                 + polish["column_effects"][0, j])
                self.assertAlmostEqual(reconstructed, wanted, places=13)

    def test_general_background_neighbours_and_coordinates(self):
        observed = [[2, 4], [5, 9], [8, 14]]
        neighbours = [[0, 2]] * 3
        weights = [[1, 0], [1, 1], [0, 1]]
        self.assertEqual(it.local_background(observed, neighbours, weights).tolist(),
                         [[0, 0], [0, 0], [0, 0]])
        self.assertEqual(it.local_background_coords(observed, [0, 1, 2], [1, 0, 1],
                                                    k=2).tolist(), [[0, 0]] * 3)
        with self.assertRaises(ValueError):
            it.local_background(observed, [[0, .5]] * 3)
        with self.assertRaises(ValueError):
            it.local_background(observed, neighbours, [[1, 0]])

    def test_lowess_and_spline_ownership(self):
        axis = [0., .2, .7, 1.5, 3.]
        line = [2 + 3*t for t in axis]
        lowess = it.lowess(line, axis, options={"robust": False})
        self.assertVectorClose(lowess["values"].tolist()[0], line)
        spline = it.spline_fit(line, axis, lambda_=7)
        view = memoryview(spline["fitted"])
        new_axis = [.1, .5, 2.]
        self.assertVectorClose(it.spline_evaluate(spline, new_axis).tolist()[0],
                               [2+3*t for t in new_axis])
        self.assertVectorClose(it.spline_evaluate(spline, new_axis, derivative=1).tolist()[0],
                               [3]*3)
        penalty = it.spline_penalty(axis)
        for row in penalty.tolist():
            self.assertAlmostEqual(sum(a*b for a, b in zip(row, line)), 0, places=9)
        fitted = spline["fitted"].tolist()
        del spline
        gc.collect()
        self.assertEqual(view.tolist(), fitted)
        self.assertVectorClose(it.spline_smooth(line, axis, lambda_=7).tolist()[0], line)

    def test_invalid_shapes_unknown_options_and_random_seeds(self):
        for function, args in ((it.resample, ([1, 2], [0], [0])),
                               (it.savgol, ([1, 2, 3], [0, 1])),
                               (it.emsc, ([1, 2, 3], [0, 1])),
                               (it.local_background_coords, ([[1], [2]], [0], [1, 0]))):
            with self.subTest(function=function):
                with self.assertRaises(ValueError):
                    function(*args)
        with self.assertRaises(TypeError):
            it.baseline([1, 2, 3], options={"max_itre": 1})
        with self.assertRaises(TypeError):
            it.baseline([1, 2, 3], options={"control": {"max_itre": 1}})
        first = it.random(seed=42, count=100).tolist()
        self.assertEqual(first, it.random(seed=42, count=100).tolist())
        self.assertTrue(all(0 < value < 1 for value in first))
        for seed in (-1, 2**64):
            with self.assertRaises(OverflowError):
                it.random(seed=seed)

    def test_mutating_float_input_is_snapshotted(self):
        original = []

        class MutatingFloat:
            def __float__(self):
                original.clear()
                return 2.

        original.extend([MutatingFloat(), 3, 4])
        result = it.Array(original)
        self.assertEqual(original, [])
        self.assertEqual(result.tolist(), [2, 3, 4])

    @unittest.skipIf(np is None, "optional NumPy buffer compatibility")
    def test_numpy_strides_fortran_and_readonly_ownership(self):
        observed = np.arange(24., dtype=np.float64).reshape(4, 6)
        for source in (observed[::-1, ::2], np.asfortranarray(observed),
                       observed.astype(np.float32), observed.astype(np.int32)):
            copied = it.Array(source)
            np.testing.assert_array_equal(np.asarray(copied), source)
            self.assertFalse(np.asarray(copied).flags.writeable)
        result = it.normalise(observed + 1, method="sum")
        viewed = np.asarray(result)
        self.assertEqual(viewed.shape, observed.shape)
        del result
        gc.collect()
        np.testing.assert_allclose(viewed.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
