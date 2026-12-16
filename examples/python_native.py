#!/usr/bin/env python3
# Copyright (C) 2026 Leonardo de Oliveira Martins; SPDX-License-Identifier: MIT
"""Correct, select references and fit a synthetic mixture with Itauba."""
import itauba


def main():
    """Use two known spectra and a linear background across seven channels."""
    signals = [[0, 1, 3, 1, 0, 0, 0], [0, 0, 0, 1, 3, 1, 0]]
    contributions = [[1, 0], [0, 1], [.25, .75], [.7, .3]]
    x = [[2 + .1*j + sum(a[k] * signals[k][j] for k in range(2))
          for j in range(7)] for a in contributions]

    corrected = itauba.run_model("rubberband", x)["values"]
    references = itauba.run_model("atgp", corrected, components=2)
    fit = itauba.run_model("nnls", corrected, references=references["signals"])
    print("Corrected shape:", corrected.shape)
    print("Selected original row indices:", references["indices"])
    print("Contributions (columns follow selected reference order):")
    for row in fit["a"].tolist():
        print(" ", [round(value, 6) for value in row])
    print("Residual sum of squares:", fit["report"]["objective"])

    # Each supplied draw is one row with two correlated channels.
    draws = [[[1, 2]], [[2, 4]], [[3, 6]], [[4, 8]]]
    quantities = itauba.draw_propagate(
        draws, draws=4, rows=1, cols=2, output_size=1,
        transform=lambda draw: [draw[0, 0] + 2 * draw[0, 1]],
    )
    summary = itauba.draw_summarise(quantities, .25, .75, thresholds=[10])
    print("Supplied-draw functional mean:", summary["mean"][0, 0])
    print("Strict fraction above 10:", summary["exceedance"][0, 0])


if __name__ == "__main__":
    main()
