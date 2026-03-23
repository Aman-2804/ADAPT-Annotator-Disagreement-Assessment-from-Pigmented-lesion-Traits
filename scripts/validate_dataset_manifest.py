#!/usr/bin/env python3

"""Validate the local ADAPT dataset layout and split manifests."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REQUIRED_COLUMNS = ("image_id", "image_path", "dice_score_mean")
SPLIT_FILES = ("train.csv", "val.csv", "test.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate ADAPT dataset split manifests and image paths."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to the dataset root that contains images/ and partitions/.",
    )
    return parser.parse_args()


def validate_split(dataset_root: Path, split_path: Path) -> list[str]:
    errors: list[str] = []

    if not split_path.exists():
        return [f"Missing split file: {split_path}"]

    if not split_path.is_file():
        return [f"Split path is not a file: {split_path}"]

    with split_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []

        missing_columns = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing_columns:
            return [
                f"{split_path.name} is missing required columns: {', '.join(missing_columns)}"
            ]

        rows = list(reader)

    if not rows:
        return [f"{split_path.name} is empty"]

    seen_ids: set[str] = set()

    for index, row in enumerate(rows, start=2):
        image_id = (row.get("image_id") or "").strip()
        image_path_value = (row.get("image_path") or "").strip()
        dice_value = (row.get("dice_score_mean") or "").strip()
        row_prefix = f"{split_path.name}:{index}"

        if not image_id:
            errors.append(f"{row_prefix} has a blank image_id")
        elif image_id in seen_ids:
            errors.append(f"{row_prefix} duplicates image_id {image_id}")
        else:
            seen_ids.add(image_id)

        if not image_path_value:
            errors.append(f"{row_prefix} has a blank image_path")
        else:
            image_path = Path(image_path_value)
            if image_path.is_absolute():
                errors.append(
                    f"{row_prefix} uses an absolute image_path; expected a path relative to the dataset root"
                )
            else:
                resolved_image_path = dataset_root / image_path
                if not resolved_image_path.exists():
                    errors.append(
                        f"{row_prefix} references a missing file: {resolved_image_path}"
                    )

        if not dice_value:
            errors.append(f"{row_prefix} has a blank dice_score_mean")
            continue

        try:
            dice_score = float(dice_value)
        except ValueError:
            errors.append(f"{row_prefix} has a non-numeric dice_score_mean: {dice_value}")
            continue

        if not 0.0 <= dice_score <= 1.0:
            errors.append(
                f"{row_prefix} has dice_score_mean outside [0, 1]: {dice_score}"
            )

    return errors


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    partitions_dir = dataset_root / "partitions"

    if not dataset_root.exists():
        print(f"Dataset root does not exist: {dataset_root}", file=sys.stderr)
        return 1

    if not partitions_dir.exists():
        print(
            f"Expected partitions directory is missing: {partitions_dir}",
            file=sys.stderr,
        )
        return 1

    all_errors: list[str] = []
    for split_name in SPLIT_FILES:
        all_errors.extend(validate_split(dataset_root, partitions_dir / split_name))

    if all_errors:
        print("Dataset manifest validation failed:", file=sys.stderr)
        for error in all_errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"Dataset manifest validation passed for {dataset_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
