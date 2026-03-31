#!/usr/bin/env python3

"""Run a tiny end-to-end training job against a synthetic dataset fixture."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_data_loading import build_fixture
from src.data_loading.train import load_checkpoint, train


def main() -> int:
    dataset_root = Path(tempfile.mkdtemp(prefix="adapt-train-fixture-"))
    output_dir = Path(tempfile.mkdtemp(prefix="adapt-train-output-"))

    try:
        build_fixture(dataset_root)
        summary = train(
            dataset_root=dataset_root,
            backbone="resnet18",
            epochs=1,
            batch_size=2,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.1,
            alpha=0.5,
            image_size=64,
            warmup_epochs=0,
            patience=1,
            device_str="cpu",
            output_dir=output_dir / "resnet18",
            num_workers=0,
            seed=123,
            weight_source="none",
            augment_train=False,
        )

        expected_files = (
            "best_checkpoint.pt",
            "epoch_metrics.csv",
            "metrics_summary.json",
            "predictions_test.csv",
            "predictions_train.csv",
            "predictions_val.csv",
            "run_config.json",
            "training_history.json",
        )
        for relative_name in expected_files:
            path = output_dir / "resnet18" / relative_name
            if not path.is_file():
                raise AssertionError(f"Missing expected training artifact: {path}")

        checkpoint = load_checkpoint(output_dir / "resnet18" / "best_checkpoint.pt")
        if checkpoint["model_config"]["backbone"] != "resnet18":
            raise AssertionError("Checkpoint did not preserve the model backbone.")

        metrics_path = output_dir / "resnet18" / "metrics_summary.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for split_name in ("train", "val", "test"):
            if split_name not in metrics["metrics_by_split"]:
                raise AssertionError(f"Missing metrics for split '{split_name}'")

        print("Synthetic training verification passed.")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    finally:
        shutil.rmtree(dataset_root, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
