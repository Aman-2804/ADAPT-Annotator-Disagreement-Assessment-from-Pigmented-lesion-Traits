"""Entry point for reproducible ADAPT commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.baselines import run_baselines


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
    return parser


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

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
