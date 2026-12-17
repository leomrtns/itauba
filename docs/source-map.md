# Header and implementation map

Use this table to find the C implementation for a public header. Private headers live in `src/`.

Regenerate with `python3 tools/module_map.py --write`.

| Public header | Implementing sources |
| --- | --- |
| [itauba/analysis.h](../include/itauba/analysis.h) | [src/analysis.c](../src/analysis.c), [src/analysis_extraction.c](../src/analysis_extraction.c), [src/analysis_metrics.c](../src/analysis_metrics.c), [src/analysis_selection.c](../src/analysis_selection.c), [src/analysis_timeseries.c](../src/analysis_timeseries.c) |
| [itauba/bayes.h](../include/itauba/bayes.h) | [src/bayes.c](../src/bayes.c), [src/bayes_extended.c](../src/bayes_extended.c), [src/bayes_smoothing.c](../src/bayes_smoothing.c) |
| [itauba/bayes_extended.h](../include/itauba/bayes_extended.h) | [src/bayes_extended.c](../src/bayes_extended.c) |
| [itauba/bayes_smoothing.h](../include/itauba/bayes_smoothing.h) | [src/bayes_smoothing.c](../src/bayes_smoothing.c) |
| [itauba/calibration.h](../include/itauba/calibration.h) | [src/calibration.c](../src/calibration.c) |
| [itauba/core.h](../include/itauba/core.h) | [src/core.c](../src/core.c), [src/core_linalg.c](../src/core_linalg.c), [src/core_random.c](../src/core_random.c) |
| [itauba/extraction.h](../include/itauba/extraction.h) | Header only |
| [itauba/kalman.h](../include/itauba/kalman.h) | [src/kalman.c](../src/kalman.c) |
| [itauba/model.h](../include/itauba/model.h) | [src/model.c](../src/model.c) |
| [itauba/poisson.h](../include/itauba/poisson.h) | [src/poisson.c](../src/poisson.c) |
| [itauba/signal.h](../include/itauba/signal.h) | [src/signal.c](../src/signal.c), [src/signal_background.c](../src/signal_background.c), [src/signal_baseline.c](../src/signal_baseline.c), [src/signal_smoothing.c](../src/signal_smoothing.c) |
| [itauba/smoothing.h](../include/itauba/smoothing.h) | Header only |
| [itauba/uncertainty.h](../include/itauba/uncertainty.h) | [src/uncertainty.c](../src/uncertainty.c), [src/uncertainty_selection.c](../src/uncertainty_selection.c) |
| [itauba/unmix.h](../include/itauba/unmix.h) | [src/unmix.c](../src/unmix.c) |
| [itauba.h](../include/itauba.h) | Header only |
