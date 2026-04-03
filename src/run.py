"""Stable command-line entrypoints for reproducible ADAPT workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from src.baselines import run_baselines
from src.evaluate import evaluate_from_csv, print_metrics_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ADAPT runner.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baselines_parser = subparsers.add_parser(
        "baselines", help="Run constant and lightweight regression baselines."
    )
    baselines_parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to dataset root containing partitions/ and images/.",
    )
    baselines_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/baselines"),
        help="Directory where baseline metrics and predictions are saved.",
    )

    train_parser = subparsers.add_parser(
        "train", help="Train an image-only disagreement regressor."
    )
    train_parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to dataset root containing partitions/ and images/.",
    )
    train_parser.add_argument("--backbone", default="resnet50")
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--dropout", type=float, default=0.3)
    train_parser.add_argument("--alpha", type=float, default=0.5)
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--warmup-epochs", type=int, default=3)
    train_parser.add_argument("--patience", type=int, default=8)
    train_parser.add_argument("--device", default="auto")
    train_parser.add_argument("--output-dir", type=Path, default=None)
    train_parser.add_argument("--num-workers", type=int, default=4)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    train_parser.add_argument("--disable-augment-train", action="store_true")

    search_parser = subparsers.add_parser(
        "search", help="Run hyperparameter search experiments."
    )
    search_parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to dataset root containing partitions/ and images/.",
    )
    search_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/training/search"))
    search_parser.add_argument("--n-trials", type=int, default=12)
    search_parser.add_argument("--epochs-per-trial", type=int, default=10)
    search_parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Re-score saved prediction CSVs or an existing run directory."
    )
    evaluate_group = evaluate_parser.add_mutually_exclusive_group(required=True)
    evaluate_group.add_argument(
        "--run-dir",
        type=Path,
        help="Directory containing predictions_<split>.csv files.",
    )
    evaluate_group.add_argument(
        "--predictions-csv",
        type=Path,
        nargs="+",
        help="One or more predictions CSV files written by ADAPT.",
    )
    evaluate_parser.add_argument(
        "--title",
        default="Evaluation results",
        help="Printed title for the metrics table.",
    )
    evaluate_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON metrics in addition to the table.",
    )
    return parser


def _metrics_from_prediction_files(paths: Sequence[Path]) -> dict[str, dict[str, float]]:
    metrics_by_split: dict[str, dict[str, float]] = {}
    for path in sorted(paths):
        split_name = path.stem.removeprefix("predictions_")
        metrics_by_split[split_name] = evaluate_from_csv(path)
    return metrics_by_split


def _resolve_prediction_files_from_run_dir(run_dir: Path) -> list[Path]:
    prediction_files = sorted(run_dir.glob("predictions_*.csv"))
    if not prediction_files:
        raise FileNotFoundError(
            f"No predictions_*.csv files found in run directory: {run_dir}"
        )
    return prediction_files


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "baselines":
        metrics = run_baselines(
            dataset_root=args.dataset_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "output_dir": str(args.output_dir.resolve()),
                    "models": list(metrics["models"].keys()),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        from src.data_loading.train import train

        output_dir = args.output_dir or Path(f"artifacts/training/{args.backbone}")
        summary = train(
            dataset_root=args.dataset_root,
            backbone=args.backbone,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            alpha=args.alpha,
            image_size=args.image_size,
            warmup_epochs=args.warmup_epochs,
            patience=args.patience,
            device_str=args.device,
            output_dir=output_dir,
            num_workers=args.num_workers,
            seed=args.seed,
            weight_source=args.weights,
            augment_train=not args.disable_augment_train,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "search":
        from src.data_loading.train import hparam_search

        results = hparam_search(
            dataset_root=args.dataset_root,
            n_trials=args.n_trials,
            epochs_per_trial=args.epochs_per_trial,
            output_root=args.output_dir,
            weight_source=args.weights,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "output_dir": str(args.output_dir.resolve()),
                    "trials": len(results),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        prediction_files = (
            _resolve_prediction_files_from_run_dir(args.run_dir)
            if args.run_dir
            else [path.resolve() for path in args.predictions_csv]
        )
        metrics_by_split = _metrics_from_prediction_files(prediction_files)
        print_metrics_table(metrics_by_split, title=args.title)
        if args.json:
            print(
                json.dumps(
                    {
                        "title": args.title,
                        "metrics_by_split": metrics_by_split,
                        "prediction_files": [str(path) for path in prediction_files],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
