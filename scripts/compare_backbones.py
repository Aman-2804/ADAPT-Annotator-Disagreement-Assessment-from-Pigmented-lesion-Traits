"""Compare metrics across backbone training runs.

Usage
-----
python scripts/compare_backbones.py \\
    --run-dirs artifacts/training/resnet50 artifacts/training/efficientnet_b0 \\
    --output artifacts/comparison_table.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "metrics_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"No metrics_summary.json found in {run_dir}")
    with summary_path.open() as f:
        return json.load(f)


def build_row(run_dir: Path) -> dict:
    summary = load_summary(run_dir)
    row = {
        "backbone": summary.get("backbone", run_dir.name),
        "weight_source": summary.get("weight_source", ""),
        "best_epoch": summary.get("best_epoch", ""),
    }
    for split in ("val", "test", "train"):
        metrics = summary.get("metrics_by_split", {}).get(split, {})
        for metric in ("mse", "mae", "rmse", "pearson_r"):
            value = metrics.get(metric, "")
            row[f"{split}_{metric}"] = f"{value:.6f}" if isinstance(value, float) else value
    return row


FIELDNAMES = [
    "backbone",
    "weight_source",
    "best_epoch",
    "val_mse",
    "val_mae",
    "val_rmse",
    "val_pearson_r",
    "test_mse",
    "test_mae",
    "test_rmse",
    "test_pearson_r",
    "train_mse",
    "train_mae",
    "train_rmse",
    "train_pearson_r",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare backbone training runs.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to training output directories (each must contain metrics_summary.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/comparison_table.csv"),
        help="Path for the output CSV comparison table.",
    )
    args = parser.parse_args()

    rows = []
    for run_dir in args.run_dirs:
        try:
            rows.append(build_row(run_dir))
        except FileNotFoundError as exc:
            print(f"WARNING: {exc} — skipping.")

    if not rows:
        print("No valid run directories found. Exiting.")
        return 1

    rows.sort(key=lambda r: float(r.get("val_mse") or "inf"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Comparison table written to {args.output}")
    print(f"\n{'Backbone':<22} {'Val MSE':>10} {'Val MAE':>10} {'Val RMSE':>10} {'Val Pearson r':>14}")
    print("-" * 70)
    for row in rows:
        print(
            f"{row['backbone']:<22} "
            f"{row.get('val_mse', 'N/A'):>10} "
            f"{row.get('val_mae', 'N/A'):>10} "
            f"{row.get('val_rmse', 'N/A'):>10} "
            f"{row.get('val_pearson_r', 'N/A'):>14}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
