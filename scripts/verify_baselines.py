#!/usr/bin/env python3

"""Create a tiny synthetic dataset fixture and verify baseline outputs."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import run_baselines


SPLITS = ("train", "val", "test")
MODEL_NAMES = ("constant_mean", "linear_filesize_regression")
METRIC_NAMES = ("mse", "mae", "rmse", "pearson_r")


def _write_image(path: Path, color: tuple[int, int, int], size: tuple[int, int]) -> None:
    image = Image.new("RGB", size, color=color)
    image.save(path)


def _write_split_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image",
                "dice_score_mean",
                "num_masks",
                "malignancy",
                "has_more_than_two_annots",
                "is_malignant",
                "dice_range",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_fixture(dataset_root: Path) -> None:
    images_dir = dataset_root / "images"
    partitions_dir = dataset_root / "partitions"
    images_dir.mkdir(parents=True, exist_ok=True)
    partitions_dir.mkdir(parents=True, exist_ok=True)

    split_configs = {
        "train": [
            ((255, 0, 0), (32, 32), "0.20", "2"),
            ((0, 255, 0), (48, 48), "0.40", "3"),
        ],
        "val": [
            ((0, 0, 255), (40, 40), "0.60", "4"),
            ((255, 255, 0), (56, 56), "0.80", "5"),
        ],
        "test": [
            ((255, 0, 255), (36, 36), "0.30", "2"),
            ((0, 255, 255), (60, 60), "0.70", "6"),
        ],
    }

    for split, examples in split_configs.items():
        rows: list[dict[str, str]] = []
        for index, (color, size, target, num_masks) in enumerate(examples, start=1):
            image_name = f"{split}_{index}.png"
            _write_image(images_dir / image_name, color=color, size=size)
            rows.append(
                {
                    "image": image_name,
                    "dice_score_mean": target,
                    "num_masks": num_masks,
                    "malignancy": "benign" if index % 2 else "malignant",
                    "has_more_than_two_annots": "False" if index == 1 else "True",
                    "is_malignant": "False" if index % 2 else "True",
                    "dice_range": "low" if index == 1 else "medium",
                }
            )
        _write_split_csv(partitions_dir / f"{split}.csv", rows)


def _assert_prediction_file(path: Path) -> None:
    assert path.exists(), f"Missing predictions file: {path}"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 3, f"Expected header plus 2 predictions in {path}"
    assert rows[0] == ["image_id", "image_path", "target", "prediction"]


def main() -> int:
    temp_dir = Path(tempfile.mkdtemp(prefix="adapt-baselines-"))
    try:
        dataset_root = temp_dir / "data"
        output_dir = temp_dir / "artifacts" / "baselines"
        build_fixture(dataset_root)

        metrics = run_baselines(dataset_root=dataset_root, output_dir=output_dir)

        assert set(metrics["models"]) == set(MODEL_NAMES)
        assert metrics["models"]["linear_filesize_regression"]["feature_order"] == [
            "bias",
            "image_file_size_bytes",
            "log1p_image_file_size_bytes",
            "annotation_count_or_zero",
        ]

        metrics_path = output_dir / "baseline_metrics.json"
        assert metrics_path.exists(), f"Missing metrics file: {metrics_path}"
        with metrics_path.open("r", encoding="utf-8") as handle:
            persisted_metrics = json.load(handle)

        assert persisted_metrics["dataset_root"] == str(dataset_root)
        for model_name in MODEL_NAMES:
            model_metrics = persisted_metrics["models"][model_name]["metrics_by_split"]
            for split in SPLITS:
                split_metrics = model_metrics[split]
                for metric_name in METRIC_NAMES:
                    assert metric_name in split_metrics, (
                        f"Missing metric {metric_name} for {model_name}/{split}"
                    )
                _assert_prediction_file(
                    output_dir / f"predictions_{model_name}_{split}.csv"
                )

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("Synthetic baseline verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
