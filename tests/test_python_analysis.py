"""Independent numerical and ownership checks for the native analysis adapters.

No NumPy is required: fixtures use analytic geometry, constrained derivatives
and elementary moment calculations rather than repeating numerical solvers.
"""
import math
import unittest

import itauba


class AnalysisTests(unittest.TestCase):
    def assertMatrixClose(self, actual, expected, places=10):
        self.assertEqual(actual.shape, (len(expected), len(expected[0])))
        for row, target in zip(actual.tolist(), expected):
            for value, reference in zip(row, target):
                self.assertAlmostEqual(value, reference, places=places)

    def test_pca_analytic_scatter_and_projection(self):
        # Centred scatter is diag(8,2), giving eigenvalue ratio 4:1.
        x = [[12, 20], [8, 20], [10, 21], [10, 19]]
        fit = itauba.pca(x, 2)
        self.assertMatrixClose(fit["mean"], [[10, 20]])
        self.assertMatrixClose(fit["singular_values"], [[math.sqrt(8), math.sqrt(2)]])
        self.assertMatrixClose(fit["variance_ratio"], [[0.8, 0.2]])
        self.assertMatrixClose(itauba.pca_reconstruct(fit), x)
        self.assertMatrixClose(itauba.pca_transform(fit, x), fit["scores"].tolist())
        self.assertMatrixClose(itauba.pca_reconstruct(fit, fit["scores"]), x)
        reduced = itauba.pca(x, 1)
        reconstruction = itauba.pca_reconstruct(reduced).tolist()
        rss = sum((a - b)**2 for row, other in zip(x, reconstruction)
                  for a, b in zip(row, other))
        self.assertAlmostEqual(rss, 2)
        x[0][0] = -999  # Results have independent lifetimes and storage.
        self.assertAlmostEqual(itauba.pca_reconstruct(fit)[0, 0], 12)

    def test_pca_invalid_modified_fit_and_svd_limit(self):
        fit = itauba.pca([[1, 2], [2, 4]], 1)
        fit["mean"] = [[1, 2, 3]]
        with self.assertRaises(ValueError):
            itauba.pca_transform(fit, [[1, 2]])
        with self.assertRaises(ValueError):
            itauba.pca([[1, 2]], 0)
        with self.assertRaises(itauba.ConvergenceError) as caught:
            itauba.pca([[1, 2, 4], [3, 1, 6], [7, 5, 2], [4, 2, 8]], 2,
                       control={"max_iter": 1, "rel_tol": 1e-15})
        self.assertIsNone(caught.exception.result)
        self.assertEqual(caught.exception.report["iterations"], 1)

    def test_general_component_selection(self):
        triangle = [[0, 0], [3, 0], [0, 2], [.5, .5], [1, .5], [.2, .3]]
        selected = itauba.extract(triangle, 3, options={"seed": 21})
        self.assertEqual(set(selected["indices"]), {0, 1, 2})
        self.assertAlmostEqual(selected["report"]["objective"], math.log(3), places=10)
        mixture = [[1, 0], [0, 2], [.25, 1.5], [.5, 1], [.75, .5]]
        for method in ("atgp", "ppi"):
            selected = itauba.extract(mixture, 2, method,
                                      options={"projections": 200, "seed": 31})
            self.assertEqual(set(selected["indices"]), {0, 1})
            self.assertEqual(selected["signals"].tolist(),
                             [mixture[index] for index in selected["indices"]])
            if method == "ppi":
                self.assertEqual(sum(selected["counts"]), 400)
        with self.assertRaises(itauba.Error):
            itauba.extract([[1, 2], [2, 4], [3, 6]], 3)
        with self.assertRaises(ValueError):
            itauba.extract(triangle, 2, options={"projetions": 5})

    def test_vca_branches_and_iterative_fippi(self):
        x = [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0],
             [.2, .6, 1.5, 0], [.4, .8, .6, 0], [.2, 1.2, .6, 0]]
        for branch in ("auto", "low", "high"):
            selected = itauba.vca(x, 3, {"seed": 137, "branch": branch})
            self.assertEqual(set(selected["indices"]), {0, 1, 2})
            self.assertIn("svd_report", selected["diagnostics"])
        # Each new skewer exposes the next extreme; one seed grows to three.
        x = [[3, 0], [0, 2.5], [-1, 1], [1, 1]]
        fit = itauba.fippi(x, 1)
        self.assertEqual(fit["indices"], [0, 2, 1])
        self.assertEqual(fit["report"]["iterations"], 3)
        with self.assertRaises(itauba.ConvergenceError) as caught:
            itauba.fippi(x, 1, {"max_iter": 1, "abs_tol": 0, "rel_tol": 0})
        self.assertEqual(caught.exception.result["indices"], [0, 2])
        self.assertEqual(caught.exception.report["iterations"], 1)

    def test_integrals_distances_entropy(self):
        # Integral of 1+2t over [.5,4] is [t+t^2] = 19.25.
        axis = [0, 1, 3, 6]
        self.assertMatrixClose(itauba.band_integral(axis, [1, 3, 7, 13], .5, 4), [[19.25]])
        self.assertMatrixClose(itauba.band_integral(axis, [1, 3, 7, 13], .5, 4,
                                                   subtract_line=True), [[0]])
        self.assertAlmostEqual(itauba.distance([1, 0], [0, 1], "sam"), math.pi / 2)
        self.assertAlmostEqual(itauba.distance([1, 2, 3], [3, 2, 1], "correlation"), 2)
        self.assertTrue(math.isinf(itauba.distance([1, 0], [0, 1], "sid")))
        entropy = itauba.entropy([[1, 0], [.5, .5], [0, 0]]).tolist()
        self.assertEqual(entropy[0][0], 0)
        self.assertAlmostEqual(entropy[1][0], math.log(2))
        self.assertTrue(math.isnan(entropy[2][0]))
        with self.assertRaises(ValueError):
            itauba.band_integral([0, 1], [1, 2, 3], 0, 1)
        with self.assertRaises(itauba.Error):
            itauba.distance([1, 1], [2, 3], "correlation")

    def test_temporal_row_conventions(self):
        x = [[0], [1], [2], [3]]
        self.assertMatrixClose(itauba.block_average(x, 2), [[.5], [2.5]])
        self.assertMatrixClose(itauba.block_average(x, 3, drop=True), [[1]])
        self.assertMatrixClose(itauba.autocorrelation(x, 3), [[1], [.25], [-.3], [-.45]])
        self.assertMatrixClose(itauba.lag_distances(x, 3), [[1], [2], [3]])
        with self.assertRaises(itauba.Error):
            itauba.block_average(x, 3)
        with self.assertRaises(itauba.Error):
            itauba.autocorrelation([0, 1, 2, 3], 3)  # Vector means one row.

    def test_fixed_fits_use_true_simplex_constraints(self):
        x, references = [[2, 2]], [[1, 0], [0, 2]]
        for method in ("ucls", "nnls"):
            fit = itauba.fit(x, references, method)
            self.assertMatrixClose(fit["a"], [[2, 1]])
            self.assertMatrixClose(fit["residual"], [[0, 0]])
        # Under b=1-a, differentiation gives a=.4; normalised NNLS gives 2/3.
        fit = itauba.fit(x, references, "fcls")
        self.assertMatrixClose(fit["a"], [[.4, .6]])
        self.assertMatrixClose(fit["residual"], [[1.6, .8]])
        fit = itauba.fit([[-2, 3]], references)
        self.assertMatrixClose(fit["a"], [[0, 1.5]])
        self.assertMatrixClose(fit["residual"], [[-2, 0]])
        with self.assertRaises(itauba.Error):
            itauba.fit(x, [[1, 2], [2, 4]])
        with self.assertRaises(itauba.ConvergenceError) as caught:
            itauba.fit(x, references, control={"max_iter": 1, "abs_tol": 0, "rel_tol": 0})
        self.assertEqual(caught.exception.report["iterations"], 1)
        self.assertTrue(all(v >= 0 for v in caught.exception.result["a"].tolist()[0]))

    def test_mcr_fixed_references_and_limits(self):
        signals = [[1, 0, 1], [0, 1, 2]]
        a = [[1, 0], [0, 1], [.3, .7], [.6, .4]]
        x = [[sum(row[k] * signals[k][j] for k in range(2)) for j in range(3)] for row in a]
        fit = itauba.mcr(x, 2, {"fixed": signals})
        self.assertMatrixClose(fit["a"], a)
        self.assertEqual(fit["s"].tolist(), signals)
        self.assertLess(fit["report"]["objective"], 1e-24)
        with self.assertRaises(itauba.ConvergenceError) as caught:
            itauba.mcr(x, 2, {"fixed": [signals[0]],
                              "initial_s": [[1, 0, 1], [.1, .8, 1.8]],
                              "control": {"max_iter": 1, "abs_tol": 0, "rel_tol": 0}})
        self.assertEqual(caught.exception.result["s"].tolist()[0], signals[0])
        self.assertEqual(caught.exception.report["iterations"], 1)
        with self.assertRaises(ValueError):
            itauba.mcr(x, 2, {"fixed": [[1, 2]]})

    def test_ridge_mcr_fixed_spectrum_and_objective(self):
        # For s=[1,0] and lambda_a=1, ridge shrinks each coefficient by half.
        # The fixed spectrum makes no contribution to the lambda_s penalty.
        result = itauba.run_model("ridge_mcr", [[2, 0], [4, 0]], components=1,
                                 options={"fixed": [[1, 0]], "lambda_a": 1, "lambda_s": 20})
        self.assertMatrixClose(result["a"], [[1], [2]])
        self.assertMatrixClose(result["s"], [[1, 0]])
        self.assertMatrixClose(result["residual"], [[1, 0], [2, 0]])
        self.assertMatrixClose(result["history"], [[10]])
        self.assertAlmostEqual(result["report"]["objective"], 10)

    def test_huber_mcr_weights_and_mask(self):
        x = [[2, 2, 25, math.nan, 1000]]
        options = {"fixed": [[1, 1, 1, 1, 1]], "delta": 1,
                   "weights": [1, 2, 1, 1, 0], "observed": [[1, 1, 1, 0, 1]]}
        fitted = itauba.run_model("huber_mcr", x, components=1, options=options)
        # The two inliers have combined weight 3. The outlier's score is capped at 1.
        self.assertAlmostEqual(fitted["a"][0, 0], 2 + 1/3, places=5)
        self.assertTrue(math.isnan(fitted["residual"][0, 3]))
        self.assertTrue(math.isnan(fitted["residual"][0, 4]))
        with self.assertRaises(ValueError):
            itauba.huber_mcr(x, 1, options=dict(options, observed=[[1], [1], [1], [0], [1]]))
        with self.assertRaises(ValueError):
            itauba.huber_mcr(x, 1, options=dict(options, observed=[[1, 1, 1, 2, 1]]))

    def test_smooth_mcr_free_spectrum(self):
        spectrum = [1, 4, 1, 4, 1]
        fitted = itauba.run_model("smooth_mcr", [spectrum, spectrum], components=1,
                                 options={"closure": True, "initial_s": [spectrum], "smoothness": 5,
                                          "lambda_a": .01, "lambda_s": .01})
        self.assertMatrixClose(fitted["a"], [[1], [1]])
        signal = fitted["s"].tolist()[0]
        roughness = sum((a - 2*b + c)**2 for a, b, c in zip(signal, signal[1:], signal[2:]))
        rss = sum(value**2 for row in fitted["residual"].tolist() for value in row)
        self.assertLess(roughness, 1)
        self.assertAlmostEqual(fitted["report"]["objective"], rss + 5*roughness + .01*(2 + sum(v**2 for v in signal)))

    def test_poisson_nmf_background_and_fixed_spectrum(self):
        options = {"fixed": [[1, 2]], "background": [[2, 1], [7, 2]]}
        fitted = itauba.run_model("poisson_nmf", [[4, 5], [11, 10]], components=1, options=options)
        self.assertMatrixClose(fitted["a"], [[2], [4]], places=5)
        self.assertMatrixClose(fitted["s"], [[1, 2]])
        self.assertMatrixClose(fitted["residual"], [[0, 0], [0, 0]], places=5)
        self.assertLess(fitted["report"]["objective"], 1e-11)
        shared = itauba.poisson_nmf([[4, 5], [6, 9]], 1, options=dict(options, background=[2, 1]))
        self.assertMatrixClose(shared["a"], [[2], [4]], places=5)
        with self.assertRaises(ValueError):
            itauba.poisson_nmf([[4, 5], [11, 10]], 1, options=dict(options, background=[[1], [2]]))
        with self.assertRaises(itauba.ConvergenceError) as limited:
            itauba.poisson_nmf([[4, 5], [11, 10]], 1,
                              options=dict(options, control={"max_iter": 1, "abs_tol": 0, "rel_tol": 0}))
        self.assertEqual(limited.exception.report["reason"], itauba.StopReason.LIMIT)
        self.assertMatrixClose(limited.exception.result["s"], [[1, 2]])

    def test_pls1_labelled_fit_and_prediction(self):
        # Equal predictor variances and zero cross-covariance give an exact
        # one-component fit for this response, including the intercept.
        x = [[12, 20], [8, 20], [10, 22], [10, 18]]
        fit = itauba.run_model("pls1", x, y=[11, -1, 1, 9], components=1)
        self.assertMatrixClose(fit["mean"], [[10, 20]])
        self.assertMatrixClose(fit["coefficients"], [[3, -2]])
        self.assertAlmostEqual(fit["intercept"], 15)
        self.assertAlmostEqual(fit["report"]["objective"], 0)
        model = fit["model"]
        del fit
        self.assertMatrixClose(itauba.pls1_predict(model, [[11, 19]]), [[10]])
        with self.assertRaises(ValueError):
            itauba.pls1_predict(model, [[0, 1, 2]])
        with self.assertRaises(ValueError):
            itauba.pls1(x, [[11, -1], [1, 9]], 1)

    def test_common_catalogue_and_existing_dispatch(self):
        methods = itauba.model_methods()
        self.assertEqual(len(methods), len(set(methods)))
        self.assertTrue({"arpls", "airpls", "ridge_mcr", "pls1", "kalman", "huber_mcr", "smooth_mcr",
                         "poisson_nmf", "student_t_filter"}.issubset(methods))
        self.assertEqual("bayes" in methods, bool(itauba.WITH_BAYES))
        self.assertMatrixClose(itauba.run_model("ucls", [[3, 5]], references=[[1, 0], [0, 1]])["a"], [[3, 5]])
        self.assertEqual(itauba.run_model("atgp", [[2, 0], [0, 1]], components=1)["indices"], [0])
        self.assertEqual(itauba.run_model("fippi", [[3, 0], [0, 2.5], [-1, 1], [1, 1]], components=1)["indices"],
                         [0, 2, 1])
        self.assertMatrixClose(itauba.run_model("normalise", [1, 3], method="sum"), [[.25, .75]])
        with self.assertRaises(ValueError):
            itauba.run_model("missing", [[1, 2]])

    def test_draw_summary_and_python_callback(self):
        values = [[[1, 2]], [[2, 4]], [[3, 6]], [[4, 8]]]
        retained = []

        def functional(matrix):
            retained.append(matrix)
            return [matrix[0, 0] + 2 * matrix[0, 1]]

        propagated = itauba.draw_propagate(values, 4, 1, 2, 1, functional)
        self.assertMatrixClose(propagated, [[5], [10], [15], [20]])
        self.assertMatrixClose(retained[0], [[1, 2]])  # Safe beyond callback lifetime.
        result = itauba.draw_summarise(propagated, .25, .75, [10])
        for key, expected in {"mean": 12.5, "median": 12.5,
                              "lower": 8.75, "upper": 16.25,
                              "standard_deviation": math.sqrt(125 / 3), "exceedance": .5}.items():
            self.assertAlmostEqual(result[key][0, 0], expected)
        self.assertIsNone(itauba.draw_summarise(propagated)["exceedance"])

        class CallbackError(Exception):
            pass

        def failure(matrix):
            raise CallbackError("retain this exact callback failure")

        with self.assertRaisesRegex(CallbackError, "exact callback"):
            itauba.draw_propagate(values, 4, 1, 2, 1, failure)
        with self.assertRaises(ValueError):
            itauba.draw_propagate(values, 4, 1, 2, 2, lambda _: [1])
        with self.assertRaises(ValueError):
            itauba.draw_propagate(values, 3, 1, 2, 1, functional)

    def test_selection_ensemble_frequencies(self):
        values = [[[2, 0], [0, 1], [.1, .1]],
                  [[.1, .1], [0, 2], [1, 0]]]
        result = itauba.extract_ensemble(values, 2, 3, 2, 2, "atgp")
        self.assertEqual(result["signals"].shape, (2, 2, 2))
        self.assertEqual(result["indices"], [0, 1, 1, 2])
        self.assertMatrixClose(result["selection_frequency"], [[.5, 1, .5]])
        self.assertEqual(len(result["reports"]), 2)


if __name__ == "__main__":
    unittest.main()
