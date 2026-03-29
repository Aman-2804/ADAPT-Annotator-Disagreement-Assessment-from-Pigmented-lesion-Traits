#!/usr/bin/env python3
"""Grad-CAM saliency overlays for ADAPT ResNet regression checkpoints (issue #16)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loading.dataset import (  # noqa: E402
    ISICRegressionDataset,
    get_transforms,
    resolve_dataset_layout,
)
from src.data_loading.model import BackboneName  # noqa: E402
from src.data_loading.train import load_model_from_checkpoint  # noqa: E402

_RESNET_BACKBONES: frozenset[BackboneName] = frozenset({"resnet18", "resnet50"})


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM overlays for a trained ResNet regression model."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to best_checkpoint.pt from src.data_loading.train.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root with images/ and partitions/.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Which partition CSV to sample images from.",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        default=None,
        help="Explicit dataset row indices. If omitted, uses --num-samples.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="When --indices is not given, take indices 0..N-1 (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for PNG overlays and examples_manifest.json.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input resolution (must match training if you want faithful maps).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu or cuda.",
    )
    return parser.parse_args()


def _resnet_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    inner = model.net
    if not hasattr(inner, "layer4"):
        raise ValueError("Expected a ResNet backbone with .layer4 on model.net.")
    return inner.layer4[-1]


def compute_grad_cam(
    model: torch.nn.Module,
    input_batch: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Return normalized CAM (H', W') on CPU and scalar prediction for batch index 0."""

    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target = _resnet_target_layer(model)

    def forward_hook(_module, _inp, out: torch.Tensor) -> None:
        activations.append(out)

    def backward_hook(_module, _grad_in, grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0])

    h_fwd = target.register_forward_hook(forward_hook)
    h_bwd = target.register_full_backward_hook(backward_hook)
    try:
        x = input_batch.to(device)
        out = model(x)
        pred = float(out[0].item())
        model.zero_grad(set_to_none=True)
        out[0].backward()
        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam[0, 0].detach().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam, pred
    finally:
        h_fwd.remove()
        h_bwd.remove()


def _denormalize_preview(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = tensor_chw.detach().cpu().clone() * std + mean
    t = t.clamp(0.0, 1.0)
    return t.permute(1, 2, 0).numpy()


def _save_overlay(
    cam_small: np.ndarray,
    preview_rgb: np.ndarray,
    image_size: int,
    out_path: Path,
) -> None:
    cam_t = torch.from_numpy(cam_small).float().view(1, 1, *cam_small.shape)
    cam_up = F.interpolate(
        cam_t,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    heatmap = cm.jet(cam_up)[:, :, :3]
    blended = np.clip(0.5 * preview_rgb + 0.5 * heatmap, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(preview_rgb)
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(heatmap)
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")
    axes[2].imshow(blended)
    axes[2].set_title("Overlay")
    axes[2].axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = _parse_args()

    device = torch.device(args.device)
    checkpoint_path = args.checkpoint.resolve()
    dataset_root = args.dataset_root.resolve()

    model = load_model_from_checkpoint(checkpoint_path, map_location=device)
    backbone = model.backbone
    if backbone not in _RESNET_BACKBONES:
        print(
            f"Grad-CAM script currently supports ResNet backbones only; "
            f"checkpoint backbone is {backbone!r}.",
            file=sys.stderr,
        )
        return 1

    split_paths = resolve_dataset_layout(dataset_root)
    csv_path = split_paths[args.split]
    eval_tfms = get_transforms(image_size=args.image_size, augment_train=False)[args.split]
    dataset = ISICRegressionDataset(
        csv_path=csv_path,
        dataset_root=dataset_root,
        transform=eval_tfms,
    )

    if args.indices:
        indices = list(args.indices)
    else:
        indices = list(range(min(args.num_samples, len(dataset))))

    manifest: list[dict[str, object]] = []
    output_dir = args.output_dir.resolve()

    for idx in indices:
        if idx < 0 or idx >= len(dataset):
            print(f"Index {idx} out of range [0, {len(dataset) - 1}]", file=sys.stderr)
            return 1

        tensor, _target = dataset[idx]
        image_id = dataset.image_ids[idx]
        rel_display = dataset.image_paths[idx].relative_to(dataset_root)
        cam, pred = compute_grad_cam(model, tensor.unsqueeze(0), device)
        preview = _denormalize_preview(tensor)
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in image_id)
        out_png = output_dir / f"gradcam_{safe_id}.png"
        _save_overlay(cam, preview, args.image_size, out_png)
        manifest.append(
            {
                "index": idx,
                "image_id": image_id,
                "image_path_relative_to_dataset_root": str(rel_display).replace("\\", "/"),
                "predicted_dice_score_mean": pred,
                "output_png": out_png.name,
            }
        )

    manifest_path = output_dir / "examples_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "output_dir": str(output_dir),
                "examples": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "ok", "output_dir": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
