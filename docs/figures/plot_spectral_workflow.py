#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
"""Render the spectral tutorial figure from spectral_workflow.c's CSV output."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    series = defaultdict(lambda: ([], []))
    with args.csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            xs, ys = series[row["series"]]
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))

    style = {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#23333a",
        "axes.edgecolor": "#a7b3b7",
        "text.color": "#172830",
        "xtick.color": "#32454e",
        "ytick.color": "#32454e",
        "figure.facecolor": "white",
        "legend.frameon": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), layout="constrained")
        observed, corrected, reconstruction, predictions = axes.flat
        blue, ochre, purple, grey = "#215674", "#9d4913", "#613c82", "#667782"

        observed.plot(*series["observed"], color=blue, label="Observation")
        observed.plot(*series["true_baseline"], color=grey, ls="--", label="Simulated baseline")
        observed.plot(*series["estimated_baseline"], color=ochre, label="arPLS baseline")
        observed.set(title="A  Baseline estimation", ylabel="Intensity (arbitrary units)", xlabel="Wavenumber (cm⁻¹)")

        corrected.plot(*series["corrected"], color=blue, label="Corrected")
        corrected.plot(*series["true_signal"], color=ochre, ls="--", label="Simulated signal")
        corrected.set(title="B  Baseline subtraction", ylabel="Intensity (arbitrary units)", xlabel="Wavenumber (cm⁻¹)")

        reconstruction.plot(*series["corrected"], color=blue, alpha=0.8, label="Corrected")
        reconstruction.plot(*series["mcr_reconstruction"], color=purple, ls="--", label="Ridge MCR reconstruction")
        reconstruction.set(title="C  Mixture reconstruction", ylabel="Intensity (arbitrary units)", xlabel="Wavenumber (cm⁻¹)")

        actual, predicted = series["held_out_prediction"]
        rmsep = math.sqrt(sum((mean - value) ** 2 for mean, value in zip(actual, predicted)) / len(actual))
        limits = (0, 1.55)
        predictions.plot(limits, limits, color=grey, ls="--", label="Equality")
        predictions.scatter(actual, predicted, color=purple, s=23, label="Held-out observations", zorder=3)
        predictions.set(title="D  PLS1 calibration", xlim=limits, ylim=limits,
                        xlabel="Simulated concentration (arbitrary units)",
                        ylabel="Predicted concentration (arbitrary units)")
        predictions.text(0.96, 0.08, f"RMSEP = {rmsep:.3f}", ha="right", transform=predictions.transAxes)
        for panel in axes.flat:
            panel.legend(loc="upper left", fontsize=8.5)
            panel.grid(axis="y", alpha=0.17)
            panel.set_axisbelow(True)
        fig.savefig(args.output, dpi=165)


if __name__ == "__main__":
    main()
