"""Torchvision backbones for ADAPT disagreement regression."""

from __future__ import annotations

from typing import Any, Literal
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings(
    "ignore",
    message=r"Failed to load image Python extension",
    module=r"torchvision\.io\.image",
)
from torchvision import models
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_B2_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
)

BackboneName = Literal[
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "efficientnet_b2",
    "convnext_tiny",
    "vit_b_16",
]
WeightSource = Literal["imagenet", "none"]


_WEIGHT_MAP: dict[BackboneName, tuple[Any, str]] = {
    "resnet18": (ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_b0": (EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
    "efficientnet_b2": (EfficientNet_B2_Weights.IMAGENET1K_V1, "classifier"),
    "convnext_tiny": (ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier"),
    "vit_b_16": (ViT_B_16_Weights.IMAGENET1K_V1, "heads"),
}


def build_model(
    backbone: BackboneName = "resnet50",
    dropout: float = 0.3,
    freeze_backbone: bool = False,
    weight_source: WeightSource = "imagenet",
) -> nn.Module:
    """Build a scalar regression model with outputs constrained to [0, 1]."""

    weights = _resolve_weights(backbone=backbone, weight_source=weight_source)

    if backbone == "resnet18":
        base = models.resnet18(weights=weights)
        in_features = base.fc.in_features
        base.fc = _regression_head(in_features, dropout)
    elif backbone == "resnet50":
        base = models.resnet50(weights=weights)
        in_features = base.fc.in_features
        base.fc = _regression_head(in_features, dropout)
    elif backbone == "efficientnet_b0":
        base = models.efficientnet_b0(weights=weights)
        in_features = base.classifier[1].in_features
        base.classifier = _regression_head(in_features, dropout)
    elif backbone == "efficientnet_b2":
        base = models.efficientnet_b2(weights=weights)
        in_features = base.classifier[1].in_features
        base.classifier = _regression_head(in_features, dropout)
    elif backbone == "convnext_tiny":
        base = models.convnext_tiny(weights=weights)
        in_features = base.classifier[2].in_features
        base.classifier[2] = _regression_head(in_features, dropout)
    elif backbone == "vit_b_16":
        base = models.vit_b_16(weights=weights)
        in_features = base.heads.head.in_features
        base.heads.head = _regression_head(in_features, dropout)
    else:
        raise ValueError(f"Unknown backbone: {backbone!r}")

    if freeze_backbone:
        _freeze_backbone(base, backbone)

    return base


def _resolve_weights(backbone: BackboneName, weight_source: WeightSource) -> Any:
    if weight_source == "none":
        return None
    if weight_source != "imagenet":
        raise ValueError(f"Unsupported weight_source: {weight_source!r}")
    return _WEIGHT_MAP[backbone][0]


def _regression_head(in_features: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(256, 1),
        nn.Sigmoid(),
    )


def _freeze_backbone(model: nn.Module, backbone: BackboneName) -> None:
    head = _WEIGHT_MAP[backbone][1]
    for name, param in model.named_parameters():
        if not name.startswith(head):
            param.requires_grad = False


class RegressionModel(nn.Module):
    """Wrapper so forward() returns Tensor[B] instead of Tensor[B, 1]."""

    def __init__(
        self,
        backbone: BackboneName = "resnet50",
        dropout: float = 0.3,
        weight_source: WeightSource = "imagenet",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.dropout = dropout
        self.weight_source = weight_source
        self.net = build_model(
            backbone=backbone,
            dropout=dropout,
            weight_source=weight_source,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
