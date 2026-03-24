"""Baseline models and evaluation helpers for ADAPT."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SplitRow:
    image_id: str
    image_path: str
    target: float
    annotation_count: float | None


REQUIRED_COLUMNS = ("image", "dice_score_mean")
SPLITS = ("train", "val", "test")
COUNT_COLUMNS = ("num_masks", "num_annotations")


def _resolve_dataset_path(dataset_root: Path, relative_path: str, split_path: Path) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"{split_path} contains absolute image_path '{relative_path}'")

    resolved_root = dataset_root.resolve()
    resolved_path = (resolved_root / path).resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"{split_path} contains image_path outside dataset root: '{relative_path}'"
        ) from exc

    return resolved_path


def _parse_annotation_count(
    row: dict[str, str],
    *,
    split_path: Path,
    line_number: int,
) -> float | None:
    for column_name in COUNT_COLUMNS:
        raw_value = (row.get(column_name) or "").strip()
        if not raw_value:
            continue
        try:
            return float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"{split_path}:{line_number} has invalid {column_name} '{raw_value}'"
            ) from exc
    return None


def load_split_rows(dataset_root: Path, split_name: str) -> list[SplitRow]:
    split_path = dataset_root / "partitions" / f"{split_name}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    rows: list[SplitRow] = []
    seen_image_ids: set[str] = set()
    with split_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        for column in REQUIRED_COLUMNS:
            if column not in fieldnames:
                raise ValueError(
                    f"{split_path} missing required column '{column}'. "
                    f"Found columns: {fieldnames}"
                )
        for line_number, row in enumerate(reader, start=2):
            image_name = (row.get("image") or "").strip()
            image_id = Path(image_name).stem if image_name else ""
            image_path = f"images/{image_name}" if image_name else ""
            target_raw = (row.get("dice_score_mean") or "").strip()
            if not image_id or not image_path or not target_raw:
                raise ValueError(f"{split_path}:{line_number} has blank required values")
            if image_id in seen_image_ids:
                raise ValueError(
                    f"{split_path}:{line_number} duplicates image_id '{image_id}'"
                )
            seen_image_ids.add(image_id)

            try:
                target = float(target_raw)
            except ValueError as exc:
                raise ValueError(
                    f"{split_path}:{line_number} has invalid dice_score_mean '{target_raw}'"
                ) from exc

            if not 0.0 <= target <= 1.0:
                raise ValueError(
                    f"{split_path}:{line_number} dice_score_mean outside [0, 1]: {target}"
                )

            annotation_count = _parse_annotation_count(
                row,
                split_path=split_path,
                line_number=line_number,
            )

            _resolve_dataset_path(
                dataset_root=dataset_root,
                relative_path=image_path,
                split_path=split_path,
            )

            rows.append(
                SplitRow(
                    image_id=image_id,
                    image_path=image_path,
                    target=target,
                    annotation_count=annotation_count,
                )
            )

    if not rows:
        raise ValueError(f"{split_path} is empty")

    return rows


def _row_features(row: SplitRow, dataset_root: Path) -> np.ndarray:
    full_path = _resolve_dataset_path(
        dataset_root=dataset_root,
        relative_path=row.image_path,
        split_path=dataset_root / "partitions",
    )
    if not full_path.exists():
        raise FileNotFoundError(f"Missing image file referenced by split: {full_path}")

    file_size = float(full_path.stat().st_size)
    annotation_count = row.annotation_count if row.annotation_count is not None else 0.0
    return np.array([1.0, file_size, math.log1p(file_size), annotation_count], dtype=float)


def build_feature_matrix(rows: list[SplitRow], dataset_root: Path) -> np.ndarray:
    return np.vstack([_row_features(row, dataset_root) for row in rows])


def fit_linear_regression(x_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    # Tiny ridge penalty keeps the matrix invertible in degenerate cases.
    ridge_lambda = 1e-6
    identity = np.eye(x_train.shape[1], dtype=float)
    return np.linalg.solve(x_train.T @ x_train + ridge_lambda * identity, x_train.T @ y_train)


def predict_linear(x_matrix: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    predictions = x_matrix @ coefficients
    return np.clip(predictions, 0.0, 1.0)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))

    if len(y_true) < 2:
        pearson_r = float("nan")
    else:
        y_true_std = float(np.std(y_true))
        y_pred_std = float(np.std(y_pred))
        if y_true_std == 0.0 or y_pred_std == 0.0:
            pearson_r = float("nan")
        else:
            pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {"mse": mse, "mae": mae, "rmse": rmse, "pearson_r": pearson_r}


def write_predictions(path: Path, rows: list[SplitRow], predictions: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "image_path", "target", "prediction"])
        for row, pred in zip(rows, predictions):
            writer.writerow([row.image_id, row.image_path, f"{row.target:.6f}", f"{pred:.6f}"])


def run_baselines(dataset_root: Path, output_dir: Path) -> dict[str, object]:
    split_rows: dict[str, list[SplitRow]] = {
        split_name: load_split_rows(dataset_root=dataset_root, split_name=split_name)
        for split_name in SPLITS
    }

    y_train = np.array([row.target for row in split_rows["train"]], dtype=float)
    constant_value = float(np.mean(y_train))

    x_train = build_feature_matrix(split_rows["train"], dataset_root=dataset_root)
    coefficients = fit_linear_regression(x_train=x_train, y_train=y_train)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_report: dict[str, object] = {
        "dataset_root": str(dataset_root),
        "models": {
            "constant_mean": {
                "train_mean_target": constant_value,
                "metrics_by_split": {},
            },
            "linear_filesize_regression": {
                "coefficients": coefficients.tolist(),
                "feature_order": [
                    "bias",
                    "image_file_size_bytes",
                    "log1p_image_file_size_bytes",
                    "annotation_count_or_zero",
                ],
                "metrics_by_split": {},
            },
        },
    }

    for split_name, rows in split_rows.items():
        y_true = np.array([row.target for row in rows], dtype=float)

        constant_preds = np.full_like(y_true, fill_value=constant_value, dtype=float)
        linear_preds = predict_linear(
            x_matrix=build_feature_matrix(rows, dataset_root=dataset_root),
            coefficients=coefficients,
        )

        constant_metrics = evaluate(y_true=y_true, y_pred=constant_preds)
        linear_metrics = evaluate(y_true=y_true, y_pred=linear_preds)

        metrics_report["models"]["constant_mean"]["metrics_by_split"][split_name] = (
            constant_metrics
        )
        metrics_report["models"]["linear_filesize_regression"]["metrics_by_split"][
            split_name
        ] = linear_metrics

        write_predictions(
            path=output_dir / f"predictions_constant_mean_{split_name}.csv",
            rows=rows,
            predictions=constant_preds,
        )
        write_predictions(
            path=output_dir / f"predictions_linear_filesize_regression_{split_name}.csv",
            rows=rows,
            predictions=linear_preds,
        )

    with (output_dir / "baseline_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return metrics_report
