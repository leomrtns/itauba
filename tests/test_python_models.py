"""Independent model posterior and Python-control checks without NumPy/SciPy.

The Gaussian fixtures have closed-form conjugate posteriors. The robust fixture
fixes every factor, so predictive noise must follow the specified Student-t
distribution regardless of the deliberately extreme training residual.
"""
import math
import statistics
import sys
import unittest

import itauba as it


class KalmanModelControls(unittest.TestCase):
    """Check strided model blocks and recoverable dimension errors."""

    @staticmethod
    def model():
        return dict(initial_mean=[0], initial_covariance=[[1]],
                    transition=[1, 2], transition_stride=1,
                    process_covariance=[0, 0], process_stride=1,
                    observation=[[1]], measurement_covariance=[[1]])

    def test_time_varying_transition(self):
        fitted = it.kalman_filter([[1], [0], [0]], self.model())
        # After observations 0,1: m=1/3, P=1/3. F[1]=2 then gives
        # m_pred=2/3, P_pred=4/3 and m_filtered=(2/3)/(1+4/3)=2/7.
        self.assertAlmostEqual(fitted["predicted_mean"][2, 0], 2 / 3, places=13)
        self.assertAlmostEqual(fitted["filtered_mean"][2, 0], 2 / 7, places=13)
        self.assertEqual(fitted["predicted_covariance"].shape, (3, 1, 1))

    def test_invalid_controls_and_safe_shape_rejection(self):
        model = self.model()
        with self.assertRaises(TypeError):
            it.kalman_filter([[1], [0], [0]], dict(model, unknowable=1))
        with self.assertRaises(ValueError):
            it.kalman_filter([[1], [0], [0]], dict(model, transition=[1]))
        with self.assertRaises((ValueError, OverflowError)):
            it.kalman_filter([[1], [0], [0]], dict(model, transition_stride=sys.maxsize))
        with self.assertRaises(ValueError):
            it.kalman_filter([[1], [0], [0]], model, observed=[[1], [2], [0]])
        with self.assertRaises((TypeError, ValueError)):
            it.kalman_smooth({})
        fitted = it.kalman_filter([[1], [0], [0]], model)
        for draws in (0, -1):
            with self.assertRaises(ValueError):
                it.kalman_sample(fitted, draws)
        with self.assertRaises(OverflowError):
            it.kalman_sample(fitted, 1, seed=-1)

    def test_model_array_conversion_can_remove_its_dictionary_entry(self):
        model = self.model()

        class RemoveObservation:
            def __float__(self):
                model.pop("observation")
                return 1.0

        # The array copier and wrapper must retain their input references while
        # __float__ executes; the original dictionary ceases owning this array.
        model["observation"] = [[RemoveObservation()]]
        fitted = it.kalman_filter([[1], [0], [0]], model)
        self.assertAlmostEqual(fitted["filtered_mean"][2, 0], 2 / 7, places=13)

    def test_student_t_filter_mask_and_log_density(self):
        model = dict(self.model(), initial_covariance=[[0]])
        fitted = it.run_model("student_t_filter", [[10], [math.nan], [0]], model=model,
                              observed=[[1], [0], [1]], options={"particles": 256, "degrees_of_freedom": 4})
        # Every particle remains at the fixed zero state. Evaluate the univariate t density directly.
        log_density_at_zero = math.lgamma(2.5) - math.lgamma(2) - .5 * math.log(4 * math.pi)
        self.assertAlmostEqual(fitted["log_likelihood_increment"][0, 0],
                               log_density_at_zero - 2.5 * math.log1p(100 / 4), places=12)
        self.assertEqual(fitted["log_likelihood_increment"][1, 0], 0)
        self.assertAlmostEqual(fitted["log_likelihood_increment"][2, 0], log_density_at_zero, places=12)
        self.assertEqual(fitted["shape"], (3, 1, 1))
        self.assertEqual(fitted["particles"], 256)
        self.assertEqual(fitted["observed_count"], (1, 0, 1))
        self.assertEqual(fitted["filtered_mean"].tolist(), [[0], [0], [0]])
        self.assertEqual(fitted["resampled"].tolist(), [[0], [0], [0]])
        for row in fitted["effective_sample_size"].tolist():
            self.assertAlmostEqual(row[0], 256)
        with self.assertRaises(ValueError):
            it.student_t_filter([[1], [0], [0]], model, observed=[[1], [0]])
        with self.assertRaises(TypeError):
            it.student_t_filter([[1], [0], [0]], model, options={"particle": 2})


@unittest.skipUnless(it.WITH_BAYES, "Bayesian modules deliberately excluded")
class BaselinePosterior(unittest.TestCase):
    """Normal likelihood and proper diagonal Gaussian prior are conjugate."""

    def test_gaussian_mean_variance_and_reproducibility(self):
        # Prior b~N(2,1/4), likelihood y|b~N(b,1/2), lambda=0:
        # posterior precision=6, mean=(2*y+8)/6, variance=1/6.
        options = {"lambda": 0, "ridge": 4, "variance": .5,
                   "samples": 10000, "chains": 2, "warmup": 0, "seed": 835}
        result = it.bayes_smooth([[0, 1, 3]], prior_mean=[[2, 2, 2]], options=options)
        self.assertEqual(result["draws"].shape, (2, 10000, 1, 3))
        data = result["draws"].tolist()
        for j, observation in enumerate((0, 1, 3)):
            draws = [draw[0][j] for chain in data for draw in chain]
            self.assertAlmostEqual(statistics.mean(draws), (2 * observation + 8) / 6, delta=.012)
            self.assertAlmostEqual(statistics.pvariance(draws), 1 / 6, delta=.012)
        repeated = it.bayes_smooth([[0, 1, 3]], prior_mean=[[2, 2, 2]], options=options)
        self.assertEqual(repeated["draws"].tolist(), data)

    def test_proper_prior_and_axis_controls(self):
        short = {"samples": 1, "warmup": 0, "chains": 1}
        for change in ({"ridge": 0}, {"variance": 0}, {"asymmetry": 1}, {"samples": 0}):
            with self.assertRaises(it.Error):
                it.bayes_smooth([[1, 2, 3]], options=dict(short, **change))
        with self.assertRaises(TypeError):
            it.bayes_smooth([[1, 2, 3]], options={"lambd": 1})
        with self.assertRaises(it.Error):
            it.bayes_smooth([[1, 2, 3]], options=dict(short, penalty="cubic_spline"))
        with self.assertRaises(ValueError):
            it.bayes_smooth([[1, 2, 3]], axis=[0, 1])
        with self.assertRaises(ValueError):
            it.bayes_smooth([[1, 2, 3]], prior_mean=[[1, 2]])
        first = it.bayes_smooth_default()
        first["samples"] = 3
        self.assertEqual(it.bayes_smooth_default()["samples"], 1000)


@unittest.skipUnless(it.WITH_BAYES, "Bayesian modules deliberately excluded")
class DiagnosticsAndHierarchy(unittest.TestCase):
    """Check diagnostics against their formula and hierarchy against conjugacy."""

    def test_split_rhat_formula_and_constant_failure(self):
        values = [[-2, 0, 1, 2, 1, 3, 2, 0], [0, 1, 3, 2, 0, -1, 2, 1]]
        result = it.bayes_diagnose(values)
        split = [chain[:4] for chain in values] + [chain[4:] for chain in values]
        means = [statistics.mean(chain) for chain in split]
        within = statistics.mean(statistics.variance(chain) for chain in split)
        between = 4 * statistics.variance(means)
        expected = math.sqrt((.75 * within + between / 4) / within)
        self.assertAlmostEqual(result["split_rhat"], expected, places=13)
        self.assertEqual(result["used_samples"], 16)
        with self.assertRaises(it.Error) as failure:
            it.bayes_diagnose([[1] * 8, [1] * 8])
        self.assertTrue(math.isnan(failure.exception.result["split_rhat"]))
        with self.assertRaises(it.Error):
            it.bayes_diagnose([[1, 2, 3, 4]])

    def test_independent_group_posterior(self):
        # M=0 fixed; S_g~N(0,1), A=1 fixed; y=(2,-2), variance=1.
        # The independent group posteriors are N(1,1/2), N(-1,1/2).
        fitted = it.bayes_extended_fit([[2], [-2]], [[0]], group_ids=[0, 1], groups=2,
            fixed_a=[[1], [1]], options={"reference_variance": 0, "group_variance": 1,
                "sampler": {"warmup": 10, "samples": 12000, "chains": 2,
                            "fixed_variance": 1, "seed": 991}})
        self.assertEqual(fitted["group_signals"].shape, (2, 12000, 2, 1, 1))
        data = fitted["group_signals"].tolist()
        for group, expected in enumerate((1, -1)):
            draws = [draw[group][0][0] for chain in data for draw in chain]
            self.assertAlmostEqual(statistics.mean(draws), expected, delta=.025)
            self.assertAlmostEqual(statistics.pvariance(draws), .5, delta=.025)
        prediction = it.bayes_extended_predict(fitted)
        self.assertEqual(prediction[0, 0, 0, 0], fitted["group_signals"][0, 0, 0, 0, 0])
        self.assertEqual(prediction[0, 0, 1, 0], fitted["group_signals"][0, 0, 1, 0, 0])

    def test_fresh_student_t_predictive_errors(self):
        # Fix A=S=1. The extreme residual makes training omega tiny; replicates
        # must instead have Student-t(df=5,scale=.5), variance=.25*5/3.
        fitted = it.bayes_extended_fit([[100]], [[1]], fixed_count=1, fixed_a=[[1]],
            options={"student_df": 5,
                "sampler": {"warmup": 0, "samples": 40000, "chains": 1,
                            "fixed_variance": .25, "seed": 435}})
        baseline = it.bayes_extended_predict(fitted)
        self.assertEqual(baseline[0, 0, 0, 0], 1)
        replicated = it.bayes_extended_predict(fitted, add_noise=True, seed=998)
        values = [draw[0][0] for draw in replicated.tolist()[0]]
        self.assertAlmostEqual(statistics.mean(values), 1, delta=.025)
        self.assertAlmostEqual(statistics.pvariance(values), 5 / 12, delta=.035)
        again = it.bayes_extended_predict(fitted, add_noise=True, seed=998)
        self.assertEqual(again.tolist(), replicated.tolist())

    def test_dimension_errors_and_fresh_nested_defaults(self):
        short = {"sampler": {"samples": 1, "warmup": 0, "chains": 1}}
        with self.assertRaises(ValueError):
            it.bayes_extended_fit([[1, 2]], [[1]], options=short)
        with self.assertRaises(ValueError):
            it.bayes_extended_fit([[1], [2]], [[1]], group_ids=[0, .5], groups=2, options=short)
        with self.assertRaises(it.Error):
            it.bayes_extended_fit([[1]], [[1]], group_ids=[0], groups=2, options=short)
        with self.assertRaises(TypeError):
            it.bayes_extended_fit([[1]], [[1]], options={"sampler": {"rate": 1}})
        with self.assertRaises(ValueError):
            it.bayes_fit([[1]], 1, initial_s=[[1, 2]], options={"samples": 1})
        with self.assertRaises((it.Error, OverflowError)):
            it.bayes_fit([[1]], sys.maxsize, options={"samples": 1, "warmup": 0, "chains": 1})
        defaults = it.bayes_extended_options_default()
        defaults["sampler"]["samples"] = 3
        self.assertEqual(it.bayes_extended_options_default()["sampler"]["samples"], 1000)

    def test_option_conversion_can_mutate_dictionaries(self):
        options = {"samples": 2, "warmup": 0, "chains": 1, "fixed_variance": 1}

        class RemoveRate:
            def __float__(self):
                options.pop("rate_a")
                return 1.0

        class RemoveSeed:
            def __index__(self):
                options.pop("seed")
                return 0

        options.update(rate_a=RemoveRate(), seed=RemoveSeed())
        fitted = it.bayes_fit([[1]], 1, references=[[1]], options=options)
        self.assertEqual(fitted["a"].shape, (1, 2, 1, 1))

        outer = {"sampler": {"samples": 2, "chains": 1, "fixed_variance": 1}}

        class RemoveNestedSampler:
            def __index__(self):
                # Drop the outer dictionary's sole ownership of the nested
                # sampler while its remaining controls still need conversion.
                outer.clear()
                return 0

        outer["sampler"]["warmup"] = RemoveNestedSampler()
        fitted = it.bayes_extended_fit([[1]], [[1]], options=outer)
        self.assertEqual(fitted["a"].shape, (1, 2, 1, 1))

        class ClearPosteriorOnSeed:
            def __index__(self):
                fitted.clear()
                return 0

        # Prediction must retain native ownership before evaluating the seed,
        # rather than waiting until just before releasing the GIL.
        prediction = it.bayes_extended_predict(fitted, add_noise=True, seed=ClearPosteriorOnSeed())
        self.assertEqual(prediction.shape, (1, 2, 1, 1))


if __name__ == "__main__":
    unittest.main()
