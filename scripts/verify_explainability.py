#!/usr/bin/env python3
"""Smoke test: train a tiny ResNet checkpoint, then run Grad-CAM once (issue #16)."""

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
from src.data_loading.train import train


def main() -> int:
    dataset_root = Path(tempfile.mkdtemp(prefix="adapt-explain-"))
    train_out = Path(tempfile.mkdtemp(prefix="adapt-explain-train-"))
    gradcam_out = Path(tempfile.mkdtemp(prefix="adapt-explain-gc-"))

    try:
        build_fixture(dataset_root)
        train(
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
            output_dir=train_out,
            num_workers=0,
            seed=42,
            weight_source="none",
            augment_train=False,
        )
        ckpt = train_out / "best_checkpoint.pt"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "explainability_gradcam.py"),
            "--checkpoint",
            str(ckpt),
            "--dataset-root",
            str(dataset_root),
            "--split",
            "val",
            "--num-samples",
            "1",
            "--output-dir",
            str(gradcam_out),
            "--image-size",
            "64",
            "--device",
            "cpu",
        ]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout, file=sys.stderr)
            print(proc.stderr, file=sys.stderr)
            return proc.returncode

        manifest_path = gradcam_out / "examples_manifest.json"
        if not manifest_path.is_file():
            print("Missing examples_manifest.json", file=sys.stderr)
            return 1
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not payload.get("examples"):
            print("Manifest has no examples", file=sys.stderr)
            return 1
        png_name = payload["examples"][0]["output_png"]
        if not (gradcam_out / png_name).is_file():
            print(f"Missing overlay PNG: {gradcam_out / png_name}", file=sys.stderr)
            return 1

        print("Explainability Grad-CAM smoke test passed.")
        return 0
    finally:
        shutil.rmtree(dataset_root, ignore_errors=True)
        shutil.rmtree(train_out, ignore_errors=True)
        shutil.rmtree(gradcam_out, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
