"""Independent native-binding checks using only the Python standard library.

These exercise conversion, ownership and model interpretation in addition to
the existing C and optional NumPy/SciPy numerical suites. Run against an installed
wheel or with PYTHONPATH pointing at CMake's build/python directory.
"""
import gc
import math
import statistics
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor

import itauba as it


class ArrayContracts(unittest.TestCase):
    """Native buffers must remain owned, immutable and independent of inputs."""

    def test_buffers_and_lifetimes(self):
        source = array("d", [1, 2, 3, 4])
        result = it.Array(memoryview(source)[::-1])
        source[0] = -99
        self.assertEqual(result.shape, (4,))
        self.assertEqual(result.tolist(), [4, 3, 2, 1])
        view = memoryview(result)
        del result
        gc.collect()
        self.assertEqual(view.tolist(), [4, 3, 2, 1])
        self.assertTrue(view.readonly)
        with self.assertRaises(TypeError):
            view[0] = 9

    def test_rectangular_shapes_and_indexing(self):
        result = it.Array([[1, 2], [3, 4]])
        self.assertEqual(result[-1, 0], 3)
        self.assertEqual(memoryview(result).shape, (2, 2))
        for invalid in ([], [[1], [2, 3]], [1, [2]], "12"):
            with self.assertRaises((ValueError, TypeError)):
                it.Array(invalid)
        with self.assertRaises(IndexError):
            result[2, 0]

    def test_threads_and_normalisation(self):
        def calculation(_):
            return it.normalise([[1, 2, 3]], method="sum").tolist()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(calculation, range(32)))
        for result in results:
            self.assertEqual(result, [[1 / 6, 2 / 6, .5]])

    def test_lstsq_and_rank_failure(self):
        solution = it.lstsq([[1, 0], [1, 1], [1, 2]], [2, 5, 8]).tolist()
        flat = solution[0] if isinstance(solution[0], list) else solution
        self.assertAlmostEqual(flat[0], 2, places=12)
        self.assertAlmostEqual(flat[1], 3, places=12)
        with self.assertRaises(it.Error) as failure:
            it.lstsq([[1, 2], [2, 4], [3, 6]], [1, 2, 3])
        self.assertIsInstance(failure.exception.status, int)


class KalmanContracts(unittest.TestCase):
    """Compare scalar updates and full paths with an analytic joint Gaussian."""

    def model(self):
        return dict(initial_mean=[0], initial_covariance=[[1]],
                    transition=[[1]], process_covariance=[[.25]],
                    observation=[[1]], measurement_covariance=[[1]])

    def test_filter_smoother_and_paths(self):
        fitted = it.kalman_filter([[1], [2]], self.model())
        means = fitted["filtered_mean"].tolist()
        self.assertAlmostEqual(means[0][0], .5, places=13)
        self.assertAlmostEqual(means[1][0], 8 / 7, places=13)
        smooth = it.kalman_smooth(fitted)
        self.assertAlmostEqual(smooth["mean"][0, 0], 13 / 14, places=13)
        paths = it.kalman_sample(fitted, 20000, seed=813)
        self.assertEqual(paths.shape, (20000, 2, 1))
        data = paths.tolist()
        first = [row[0][0] for row in data]
        second = [row[1][0] for row in data]
        self.assertAlmostEqual(statistics.mean(first), 13 / 14, delta=.02)
        m1, m2 = statistics.mean(first), statistics.mean(second)
        cross = sum((a - m1) * (b - m2) for a, b in zip(first, second)) / len(first)
        self.assertAlmostEqual(cross, 2 / 7, delta=.02)
        self.assertEqual(it.kalman_sample(fitted, 2, seed=813).tolist(), data[:2])
        # Public arrays and private owner have independent, explicit lifetimes.
        del fitted
        gc.collect()
        self.assertAlmostEqual(smooth["mean"][1, 0], 8 / 7, places=13)

    def test_masked_missing_data_and_invalid_model(self):
        result = it.kalman_filter([[1], [math.nan]], self.model(), observed=[[1], [0]])
        self.assertAlmostEqual(result["filtered_mean"][1, 0], .5)
        with self.assertRaises(it.Error):
            it.kalman_filter([[1], [math.nan]], self.model())
        broken = self.model()
        broken["measurement_covariance"] = [[-1]]
        with self.assertRaises(it.Error):
            it.kalman_filter([[1], [2]], broken)


@unittest.skipUnless(it.WITH_BAYES, "Bayesian modules deliberately excluded")
class BayesianContracts(unittest.TestCase):
    """Check tractable posterior moments, rather than merely finite draws."""

    def test_fixed_reference_truncated_normal(self):
        options = dict(samples=20000, warmup=10, chains=2, seed=183,
                       fixed_variance=.25, rate_a=1)
        result = it.bayes_fit([[1]], 1, references=[[1]], options=options)
        self.assertEqual(result["a"].shape, (2, 20000, 1, 1))
        values = [sample[0][0] for chain in result["a"].tolist() for sample in chain]
        mu, sd = .75, .5
        alpha = -mu / sd
        ratio = math.exp(-alpha * alpha / 2) / math.sqrt(2 * math.pi) / (.5 * math.erfc(alpha / math.sqrt(2)))
        self.assertAlmostEqual(statistics.mean(values), mu + sd * ratio, delta=.012)
        self.assertAlmostEqual(statistics.pvariance(values), .25 * (1 + alpha * ratio - ratio * ratio), delta=.012)
        self.assertEqual(result["s"][0, 0, 0, 0], 1)
        small = dict(options, samples=3)
        self.assertEqual(it.bayes_fit([[1]], 1, references=[[1]], options=small)["a"].tolist()[0],
                         result["a"].tolist()[0][:3])
        with self.assertRaises((ValueError, TypeError)):
            it.bayes_fit([[1]], 1, options={"samplez": 10})

    def test_extended_reference_gaussian_posterior(self):
        # A=1, S~N(0,1), y=2 with variance1 -> S|y~N(1,1/2).
        result = it.bayes_extended_fit([[2]], [[0]], fixed_a=[[1]],
            options={"reference_variance": 1,
                     "sampler": {"samples": 12000, "warmup": 10,
                                 "chains": 2, "fixed_variance": 1, "seed": 91}})
        values = [sample[0][0] for chain in result["global_signals"].tolist() for sample in chain]
        self.assertAlmostEqual(statistics.mean(values), 1, delta=.025)
        self.assertAlmostEqual(statistics.pvariance(values), .5, delta=.025)
        predicted = it.bayes_extended_predict(result)
        self.assertEqual(predicted.shape, (2, 12000, 1, 1))
        self.assertEqual(predicted[0, 0, 0, 0], result["global_signals"][0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
