# Core evaluation metrics and prediction logging #14

## Summary

Implements a shared evaluation layer so every baseline and CNN model is scored
through the same code path. Closes #14.

## Changes

### New: `src/evaluate.py`

Single source of truth for all evaluation logic. Replaces two near-identical
private implementations that had diverged between `train.py` and `baselines.py`.

Public API:

- `compute_metrics(y_true, y_pred)` — computes MSE, MAE, RMSE, and Pearson r.
  Handles edge cases: fewer than two samples and zero-variance arrays both
  return `pearson_r = nan` rather than crashing.
- `PredictionRecord` — frozen dataclass defining the canonical row shape for
  every predictions CSV: `image_id`, `image_path`, `target`, `prediction`.
- `write_predictions_csv(path, records)` — writes a predictions CSV in the
  canonical column order. Creates parent directories automatically.
- `load_predictions_csv(path)` — reads a predictions CSV back as a list of
  `PredictionRecord` instances, with column validation.
- `evaluate_from_csv(path)` — convenience wrapper to re-score a saved
  predictions file without re-running inference.
- `print_metrics_table(metrics_by_split)` — prints a formatted table matching
  Table 1 in the project report, with splits ordered train → val → test.

### Modified: `src/data_loading/train.py`

- Removed `_evaluate_predictions()` and `_write_predictions()`.
- Imported `compute_metrics`, `write_predictions_csv`, and `PredictionRecord`
  from `evaluate`, with both package-relative and standalone import paths.
- Updated the post-training split evaluation loop to use the shared code path.
- Removed the now-unused top-level `csv` import (still used locally in
  `_write_epoch_metrics`).

### Modified: `src/baselines.py`

- Removed `evaluate()` and `write_predictions()`.
- Imported `compute_metrics`, `write_predictions_csv`, and `PredictionRecord`
  from `evaluate`.
- Updated both metric calls and both prediction export calls in `run_baselines()`
  to use the shared code path.

### New: `src/inspect_run.py`

Lightweight script for viewing evaluation results from a completed training run
without re-running inference. Reads the saved predictions CSVs and prints a
formatted metrics table via `print_metrics_table`.

## Acceptance Criteria

- [x] All models use the same evaluation code path — `compute_metrics` in
  `evaluate.py` is the only place MSE, MAE, RMSE, and Pearson r are computed.
- [x] Metric definitions match what the report will present — `print_metrics_table`
  produces the column layout used in Table 1.
- [x] Exported predictions support downstream plotting and error analysis —
  every predictions CSV has `image_id`, `image_path`, `target`, and `prediction`
  columns and can be loaded back with `load_predictions_csv` or read directly
  by plotting scripts.

## Verification

Ran a full ResNet-50 training run to confirm end-to-end output:

| Split | MSE    | MAE    | RMSE   | Pearson r |
|-------|-------:|-------:|-------:|----------:|
| train | 0.0085 | 0.0588 | 0.0921 | 0.8993    |
| val   | 0.0178 | 0.0854 | 0.1335 | 0.7470    |
| test  | 0.0259 | 0.1001 | 0.1611 | 0.6335    |