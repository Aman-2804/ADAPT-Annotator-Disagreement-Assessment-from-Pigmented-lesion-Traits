#!/usr/bin/env python3

"""Create a tiny synthetic dataset fixture and verify the data loader contract."""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loading.dataset import smoke_test


SPLITS = ("train", "val", "test")


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    image = Image.new("RGB", (32, 32), color=color)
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

    colors = {
        "train": [(255, 0, 0), (0, 255, 0)],
        "val": [(0, 0, 255), (255, 255, 0)],
        "test": [(255, 0, 255), (0, 255, 255)],
    }

    for split in SPLITS:
        rows: list[dict[str, str]] = []
        for index, color in enumerate(colors[split], start=1):
            image_name = f"{split}_{index}.jpg"
            _write_image(images_dir / image_name, color)
            rows.append(
                {
                    "image": image_name,
                    "dice_score_mean": f"{0.2 * index:.2f}",
                    "num_masks": str(index + 1),
                    "malignancy": "benign" if index % 2 else "malignant",
                    "has_more_than_two_annots": "False" if index == 1 else "True",
                    "is_malignant": "False" if index % 2 else "True",
                    "dice_range": "low" if index == 1 else "medium",
                }
            )
        _write_split_csv(partitions_dir / f"{split}.csv", rows)


def main() -> int:
    temp_dir = Path(tempfile.mkdtemp(prefix="adapt-data-loader-"))
    try:
        build_fixture(temp_dir)
        smoke_test(dataset_root=temp_dir, image_size=64, batch_size=2)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("Synthetic data-loading verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
