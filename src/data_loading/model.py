"""
model.py
--------
Torchvision backbone fine-tuning for ISIC dice-score regression (target ∈ [0, 1]).

Supported backbones
-------------------
  resnet18, resnet50, efficientnet_b0, efficientnet_b2,
  convnext_tiny, vit_b_16
"""

from typing import Literal

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights, ResNet50_Weights,
    EfficientNet_B0_Weights, EfficientNet_B2_Weights,
    ConvNeXt_Tiny_Weights, ViT_B_16_Weights,
)

BackboneName = Literal[
    "resnet18", "resnet50",
    "efficientnet_b0", "efficientnet_b2",
    "convnext_tiny", "vit_b_16",
]


def build_model(
    backbone: BackboneName = "resnet50",
    dropout: float = 0.3,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Load an ImageNet-pretrained backbone and replace its head with a
    regression head that outputs a single scalar in (0, 1) via Sigmoid.

    Parameters
    ----------
    backbone        : architecture name
    dropout         : dropout before the final linear layer
    freeze_backbone : train only the head (useful for warm-up)
    """
    if backbone == "resnet18":
        base = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        in_features = base.fc.in_features
        base.fc = _regression_head(in_features, dropout)

    elif backbone == "resnet50":
        base = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        in_features = base.fc.in_features
        base.fc = _regression_head(in_features, dropout)

    elif backbone == "efficientnet_b0":
        base = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = base.classifier[1].in_features
        base.classifier = _regression_head(in_features, dropout)

    elif backbone == "efficientnet_b2":
        base = models.efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        in_features = base.classifier[1].in_features
        base.classifier = _regression_head(in_features, dropout)

    elif backbone == "convnext_tiny":
        base = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = base.classifier[2].in_features
        base.classifier[2] = _regression_head(in_features, dropout)

    elif backbone == "vit_b_16":
        base = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        in_features = base.heads.head.in_features
        base.heads.head = _regression_head(in_features, dropout)

    else:
        raise ValueError(f"Unknown backbone: {backbone!r}")

    if freeze_backbone:
        _freeze_backbone(base, backbone)

    return base


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _regression_head(in_features: int, dropout: float) -> nn.Sequential:
    """Linear → ReLU → Dropout → Linear → Sigmoid  →  scalar ∈ (0, 1)."""
    return nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(256, 1),
        nn.Sigmoid(),
    )


def _freeze_backbone(model: nn.Module, backbone: BackboneName) -> None:
    head_attrs = {
        "resnet18":        "fc",
        "resnet50":        "fc",
        "efficientnet_b0": "classifier",
        "efficientnet_b2": "classifier",
        "convnext_tiny":   "classifier",
        "vit_b_16":        "heads",
    }
    head = head_attrs[backbone]
    for name, param in model.named_parameters():
        if not name.startswith(head):
            param.requires_grad = False


class RegressionModel(nn.Module):
    """Wrapper so forward() returns Tensor[B] instead of Tensor[B, 1]."""

    def __init__(self, backbone: BackboneName = "resnet50", dropout: float = 0.3):
        super().__init__()
        self.net = build_model(backbone=backbone, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)   # [B, 1] → [B]
