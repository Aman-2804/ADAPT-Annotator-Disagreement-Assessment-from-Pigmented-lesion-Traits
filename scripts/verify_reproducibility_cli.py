#!/usr/bin/env python3

"""Verify the documented ADAPT CLI workflow against a synthetic fixture."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_data_loading import build_fixture


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.run", *args],
        cwd=REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )


def _parse_trailing_json(stdout: str) -> dict[str, object]:
    lines = stdout.splitlines()
    for start_index, line in enumerate(lines):
        if line.strip().startswith("{"):
            candidate = "\n".join(lines[start_index:])
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    raise AssertionError(f"Could not find trailing JSON payload in output:\n{stdout}")


def main() -> int:
    temp_dir = Path(tempfile.mkdtemp(prefix="adapt-cli-"))
    try:
        dataset_root = temp_dir / "data"
        artifacts_root = temp_dir / "artifacts"
        build_fixture(dataset_root)

        baselines_dir = artifacts_root / "baselines"
        baseline_result = _run(
            "baselines",
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(baselines_dir),
        )
        baseline_payload = _parse_trailing_json(baseline_result.stdout)
        if baseline_payload["output_dir"] != str(baselines_dir.resolve()):
            raise AssertionError("Baseline CLI did not report the expected output directory.")
        if not (baselines_dir / "baseline_metrics.json").is_file():
            raise AssertionError("Baseline CLI did not produce baseline_metrics.json.")

        training_dir = artifacts_root / "training" / "resnet18"
        train_result = _run(
            "train",
            "--dataset-root",
            str(dataset_root),
            "--backbone",
            "resnet18",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "1e-3",
            "--weight-decay",
            "1e-4",
            "--dropout",
            "0.1",
            "--alpha",
            "0.5",
            "--image-size",
            "64",
            "--warmup-epochs",
            "0",
            "--patience",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(training_dir),
            "--num-workers",
            "0",
            "--seed",
            "123",
            "--weights",
            "none",
            "--disable-augment-train",
        )
        train_summary = _parse_trailing_json(train_result.stdout)
        if train_summary["backbone"] != "resnet18":
            raise AssertionError("Training CLI did not report the expected backbone.")
        expected_training_files = (
            "best_checkpoint.pt",
            "epoch_metrics.csv",
            "metrics_summary.json",
            "predictions_test.csv",
            "predictions_train.csv",
            "predictions_val.csv",
            "run_config.json",
            "training_history.json",
        )
        for relative_name in expected_training_files:
            path = training_dir / relative_name
            if not path.is_file():
                raise AssertionError(f"Missing expected training artifact: {path}")

        evaluate_result = _run(
            "evaluate",
            "--run-dir",
            str(training_dir),
            "--title",
            "Synthetic verification",
            "--json",
        )
        evaluate_output = evaluate_result.stdout
        if "Synthetic verification" not in evaluate_output:
            raise AssertionError("Evaluate CLI did not print the requested title.")
        evaluate_payload = _parse_trailing_json(evaluate_output)
        for split_name in ("train", "val", "test"):
            if split_name not in evaluate_payload["metrics_by_split"]:
                raise AssertionError(f"Evaluate CLI did not report split '{split_name}'.")

        print("Synthetic reproducibility CLI verification passed.")
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
