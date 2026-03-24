"""Public entry points for the ADAPT data-loading package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "BackboneName",
    "ISICRegressionDataset",
    "RegressionModel",
    "WeightSource",
    "build_model",
    "get_datasets",
    "get_dataloaders",
    "get_transforms",
    "smoke_test",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ISICRegressionDataset",
        "get_datasets",
        "get_dataloaders",
        "get_transforms",
        "smoke_test",
    }:
        module = import_module(".dataset", __name__)
        return getattr(module, name)

    if name in {"BackboneName", "RegressionModel", "WeightSource", "build_model"}:
        module = import_module(".model", __name__)
        return getattr(module, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
