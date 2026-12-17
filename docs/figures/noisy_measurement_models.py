#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
"""Compare Itauba fits on synthetic spectra and ordered measurements."""

import argparse
from pathlib import Path

import itauba
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

OBSERVED = "#76848b"
REFERENCE = "#233d4d"
CLASSICAL = "#ac5216"
ALTERNATIVE = "#5b3882"


def peak(x, centre, width):
    return np.exp(-0.5 * ((x - centre) / width) ** 2)


def spectral_spike(panel, axis):
    """Contaminate one channel when the two component spectra are known."""
    references = np.array([peak(axis, 550, 32), peak(axis, 700, 43)])
    contributions = np.array([[0.8, 0.65], [1.3, 0.2], [0.35, 0.85]])
    clean = contributions @ references
    observations = clean.copy()
    observations[0, np.argmin(abs(axis - 550))] += 2.8

    nnls = itauba.run_model("nnls", observations, references=references)
    huber = itauba.run_model(
        "huber_mcr", observations, components=2,
        options={"fixed": references, "delta": 0.05},
    )
    panel.plot(axis, observations[0], color=OBSERVED, linewidth=1, label="Observed")
    panel.plot(axis, clean[0], color=REFERENCE, linewidth=2.5, label="True mixture")
    panel.plot(axis, np.asarray(nnls["a"])[0] @ references, color=CLASSICAL, label="NNLS")
    panel.plot(axis, np.asarray(huber["a"])[0] @ references, "--", color=ALTERNATIVE, label="Huber MCR")
    panel.set(title="A  Isolated spectral spike", ylabel="Intensity (arbitrary units)")


def smooth_spectrum(panel, axis, rng):
    """Estimate one free spectrum from several noisy observations."""
    truth = peak(axis, 530, 28) + 0.48 * peak(axis, 675, 39)
    amplitudes = np.linspace(0.35, 1.4, 12)[:, None]
    observations = amplitudes * truth + rng.normal(0, 0.16, (len(amplitudes), len(axis)))
    common = {
        "initial_s": [peak(axis, 535, 35) + 0.48 * peak(axis, 687, 42)],
        "lambda_a": 0.05,
        "lambda_s": 0.1,
        "nonnegative": False,
        "control": {"max_iter": 500, "rel_tol": 1e-5},
    }
    ridge = itauba.run_model("ridge_mcr", observations, components=1, options=common)
    smooth = itauba.run_model(
        "smooth_mcr", observations, components=1, options=dict(common, smoothness=16),
    )
    ridge_shape = np.asarray(ridge["s"])[0]
    smooth_shape = np.asarray(smooth["s"])[0]

    panel.plot(axis, truth / truth.max(), color=REFERENCE, linewidth=2, label="True shape")
    panel.plot(axis, ridge_shape / ridge_shape.max(), color=CLASSICAL, label="Ridge MCR")
    panel.plot(axis, smooth_shape / smooth_shape.max(), "--", color=ALTERNATIVE, label="Smooth MCR")
    panel.set(title="B  Estimating a free spectrum", ylabel="Intensity relative to peak")


def poisson_counts(panel, axis, rng):
    """Fit count amplitudes against a known spectrum and background."""
    reference = peak(axis, 590, 40) + 0.4 * peak(axis, 735, 22)
    background = 2.0 + 2.0 * peak(axis, 500, 60)
    intensity = np.array([12, 5, 21, 17])[:, None] * reference + background
    counts = rng.poisson(intensity).astype(float)
    fit = itauba.run_model(
        "poisson_nmf", counts, components=1,
        options={"fixed": [reference], "background": background},
    )
    mean = counts - np.asarray(fit["residual"])

    panel.scatter(axis, counts[0], s=12, color=OBSERVED, label="Observed counts")
    panel.plot(axis, intensity[0], color=REFERENCE, linewidth=2.5, label="True mean")
    panel.plot(axis, mean[0], "--", color=ALTERNATIVE, label="Poisson fit")
    panel.set(title="C  Counts with a known background", ylabel="Count per channel")


def transient_errors(panel, rng):
    """Filter an ordered signal after two isolated measurement errors."""
    time = np.arange(61)
    truth = 0.035 * time + 0.28 * np.sin(time * 0.21)
    observations = truth + rng.normal(0, 0.095, len(time))
    observations[[15, 40]] += [1.6, -1.6]
    model = {
        "transition": [[1.0]], "observation": [[1.0]],
        "process_covariance": [[0.009]], "measurement_covariance": [[0.018]],
        "initial_mean": [0.0], "initial_covariance": [[0.1]],
    }
    gaussian = itauba.run_model("kalman", observations[:, None], model=model)
    student = itauba.run_model(
        "student_t_filter", observations[:, None], model=model,
        options={"particles": 4096, "degrees_of_freedom": 4, "seed": 97},
    )

    panel.scatter(time, observations, s=11, color=OBSERVED, label="Observed")
    panel.plot(time, truth, color=REFERENCE, linewidth=2.5, label="True state")
    panel.plot(time, np.asarray(gaussian["filtered_mean"])[:, 0], color=CLASSICAL, label="Kalman")
    panel.plot(time, np.asarray(student["filtered_mean"])[:, 0], "--", color=ALTERNATIVE, label="Student-t")
    panel.set(title="D  Transient errors in an ordered signal", xlabel="Observation index",
              ylabel="State (arbitrary units)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(291)
    axis = np.linspace(400, 850, 81)
    style = {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, panels = plt.subplots(2, 2, figsize=(9.6, 6.6), layout="constrained")
        spectral_spike(panels[0, 0], axis)
        smooth_spectrum(panels[0, 1], axis, rng)
        poisson_counts(panels[1, 0], axis, rng)
        transient_errors(panels[1, 1], rng)
        for panel in (panels[0, 0], panels[0, 1], panels[1, 0]):
            panel.set_xlabel("Wavenumber (cm⁻¹)")
        for panel in panels.flat:
            panel.legend(loc="upper right" if panel is panels[0, 1] else "upper left", fontsize=8.5)
            panel.grid(axis="y", alpha=0.22)
            panel.set_axisbelow(True)
        fig.savefig(args.output, dpi=165)


if __name__ == "__main__":
    main()
