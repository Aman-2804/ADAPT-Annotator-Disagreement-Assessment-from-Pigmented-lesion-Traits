"""Shared evaluation utilities for ADAPT disagreement regression.

All models and baselines must use these functions as the single evaluation
code path so that metric definitions are consistent across every run and
match what the report presents.

Public API
----------
compute_metrics(y_true, y_pred)          -> dict[str, float]
write_predictions_csv(path, records)     -> None
load_predictions_csv(path)               -> PredictionRecord list
print_metrics_table(metrics_by_split)    -> None
evaluate_from_csv(path)                  -> dict[str, float]
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Data contract for one prediction row
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PredictionRecord:
    """One row in a predictions CSV."""
    image_id: str
    image_path: str
    target: float
    prediction: float


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Return MSE, MAE, RMSE, and Pearson r for a set of predictions.

    Parameters
    ----------
    y_true:
        Ground-truth mean inter-annotator Dice scores in [0, 1].
    y_pred:
        Model predictions, also expected in [0, 1].

    Returns
    -------
    dict with keys ``mse``, ``mae``, ``rmse``, ``pearson_r``.
    ``pearson_r`` is ``nan`` when either array has zero variance or fewer
    than two samples.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, "
            f"got {y_true.shape} vs {y_pred.shape}"
        )
    if y_true.ndim != 1:
        raise ValueError(
            f"Expected 1-D arrays, got shape {y_true.shape}"
        )

    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))

    if len(y_true) < 2 or np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        pearson_r = float("nan")
    else:
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {"mse": mse, "mae": mae, "rmse": rmse, "pearson_r": pearson_r}


# ---------------------------------------------------------------------------
# Prediction CSV I/O
# ---------------------------------------------------------------------------

#: Column order for every predictions CSV written by ADAPT.
PREDICTION_CSV_COLUMNS = ("image_id", "image_path", "target", "prediction")


def write_predictions_csv(
    path: str | Path,
    records: Iterable[PredictionRecord],
) -> None:
    """Write predictions to a CSV with the canonical ADAPT column layout.

    Columns: ``image_id``, ``image_path``, ``target``, ``prediction``.
    Numeric values are written with six decimal places.

    Parameters
    ----------
    path:
        Destination file path.  Parent directories are created automatically.
    records:
        Iterable of :class:`PredictionRecord` instances.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_CSV_COLUMNS)
        for rec in records:
            writer.writerow([
                rec.image_id,
                rec.image_path,
                f"{rec.target:.6f}",
                f"{rec.prediction:.6f}",
            ])


def load_predictions_csv(path: str | Path) -> list[PredictionRecord]:
    """Load a predictions CSV written by :func:`write_predictions_csv`.

    Parameters
    ----------
    path:
        Path to the CSV file to read.

    Returns
    -------
    List of :class:`PredictionRecord` instances in file order.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    path = Path(path)
    records: list[PredictionRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(PREDICTION_CSV_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {sorted(missing)}"
            )
        for row in reader:
            records.append(PredictionRecord(
                image_id=row["image_id"],
                image_path=row["image_path"],
                target=float(row["target"]),
                prediction=float(row["prediction"]),
            ))
    return records


# ---------------------------------------------------------------------------
# Summary output
# ---------------------------------------------------------------------------

def print_metrics_table(
    metrics_by_split: dict[str, dict[str, float]],
    *,
    title: str = "Evaluation results",
    split_order: Sequence[str] | None = None,
) -> None:
    """Print a formatted metrics table to stdout.

    Parameters
    ----------
    metrics_by_split:
        Mapping of split name → metric dict as returned by
        :func:`compute_metrics`.  Typically keys are ``"train"``,
        ``"val"``, and ``"test"``.
    title:
        Heading printed above the table.
    split_order:
        Optional explicit ordering of splits.  Defaults to
        ``["train", "val", "test"]`` with any extra keys appended.
    """
    default_order = ["train", "val", "test"]
    if split_order is None:
        ordered = [s for s in default_order if s in metrics_by_split]
        ordered += [s for s in metrics_by_split if s not in default_order]
    else:
        ordered = list(split_order)

    header = f"{'Split':<8}  {'MSE':>8}  {'MAE':>8}  {'RMSE':>8}  {'Pearson r':>10}"
    separator = "-" * len(header)

    print(f"\n{title}")
    print(separator)
    print(header)
    print(separator)
    for split in ordered:
        if split not in metrics_by_split:
            continue
        m = metrics_by_split[split]
        pearson = m.get("pearson_r", float("nan"))
        pearson_str = f"{pearson:>10.4f}" if not _is_nan(pearson) else f"{'nan':>10}"
        print(
            f"{split:<8}  "
            f"{m['mse']:>8.4f}  "
            f"{m['mae']:>8.4f}  "
            f"{m['rmse']:>8.4f}  "
            f"{pearson_str}"
        )
    print(separator)


def evaluate_from_csv(path: str | Path) -> dict[str, float]:
    """Compute metrics directly from a saved predictions CSV.

    Convenience wrapper around :func:`load_predictions_csv` and
    :func:`compute_metrics`.  Useful for re-evaluating saved results
    without rerunning inference.

    Parameters
    ----------
    path:
        Path to a predictions CSV written by :func:`write_predictions_csv`.

    Returns
    -------
    Metric dict with keys ``mse``, ``mae``, ``rmse``, ``pearson_r``.
    """
    records = load_predictions_csv(path)
    y_true = [rec.target for rec in records]
    y_pred = [rec.prediction for rec in records]
    return compute_metrics(y_true, y_pred)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_nan(value: float) -> bool:
    return value != value  # works for float("nan") without importing math