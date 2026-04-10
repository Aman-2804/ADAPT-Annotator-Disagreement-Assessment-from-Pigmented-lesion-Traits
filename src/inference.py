"""Single-image inference helpers for ADAPT checkpoints."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

import torch

from src.data_loading.dataset import get_transforms
from src.data_loading.train import _get_device, load_checkpoint, load_model_from_checkpoint


def predict_single_image(
    image: Image.Image,
    checkpoint_path: str | Path,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Run one-image inference using a training checkpoint."""

    resolved_checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not resolved_checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved_checkpoint}")

    device = _get_device(device_str)
    checkpoint = load_checkpoint(resolved_checkpoint, map_location=device)
    training_config = checkpoint.get("training_config", {})
    image_size = int(training_config.get("image_size", 224))

    model = _load_cached_model(str(resolved_checkpoint), str(device))
    transform = get_transforms(image_size=image_size, augment_train=False)["val"]

    rgb_image = image.convert("RGB")
    image_tensor = transform(rgb_image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        prediction = float(model(image_tensor).detach().cpu().item())

    agreement_score = max(0.0, min(1.0, prediction))
    disagreement_risk = 1.0 - agreement_score

    return {
        "checkpoint_path": str(resolved_checkpoint),
        "backbone": checkpoint["model_config"]["backbone"],
        "weight_source": checkpoint["model_config"]["weight_source"],
        "image_size": image_size,
        "device": str(device),
        "agreement_score": agreement_score,
        "disagreement_risk": disagreement_risk,
        "agreement_label": _agreement_label(agreement_score),
        "risk_label": _risk_label(disagreement_risk),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_val_metrics": checkpoint.get("best_val_metrics", {}),
    }


@lru_cache(maxsize=4)
def _load_cached_model(checkpoint_path: str, device_name: str):
    model = load_model_from_checkpoint(checkpoint_path, map_location=device_name)
    device = torch.device(device_name)
    model.to(device)
    model.eval()
    return model


def _agreement_label(score: float) -> str:
    if score >= 0.7:
        return "High expected annotator agreement"
    if score >= 0.45:
        return "Moderate expected annotator agreement"
    return "Low expected annotator agreement"


def _risk_label(score: float) -> str:
    if score >= 0.55:
        return "High disagreement risk"
    if score >= 0.3:
        return "Moderate disagreement risk"
    return "Low disagreement risk"
