"""
Data-loading utilities for ADAPT image regression.

The loader follows the dataset contract in docs/dataset_manifest.md:

data/
├── images/
└── partitions/
    ├── train.csv
    ├── val.csv
    └── test.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Optional
import warnings

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset

# The project uses PIL-based image loading rather than torchvision.io, so this
# warning is noise for our normal training and evaluation paths on some macOS envs.
warnings.filterwarnings(
    "ignore",
    message=r"Failed to load image Python extension",
    module=r"torchvision\.io\.image",
)
from torchvision import transforms


REQUIRED_COLUMNS = ("image", "dice_score_mean")
IMAGE_ID_COLUMN = "image_id"
IMAGE_PATH_COLUMN = "image_path"
IMAGE_FILENAME_COLUMN = "image"
SPLIT_FILES = ("train.csv", "val.csv", "test.csv")

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class ISICRegressionDataset(Dataset):
    """Load image tensors plus scalar `dice_score_mean` targets."""

    def __init__(
        self,
        csv_path: str | Path,
        dataset_root: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.transform = transform

        df = pd.read_csv(csv_path)
        df = _normalize_split_dataframe(df)
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing required columns: {', '.join(missing_columns)}"
            )

        self.image_ids = df[IMAGE_ID_COLUMN].astype(str).tolist()
        self.image_paths = [self.dataset_root / rel_path for rel_path in df[IMAGE_PATH_COLUMN]]
        self.targets = torch.tensor(
            df["dice_score_mean"].to_numpy(dtype="float32"),
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[idx]
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, self.targets[idx]


def get_transforms(
    image_size: int = 224,
    augment_train: bool = True,
) -> Dict[str, transforms.Compose]:
    """Build configurable train, val, and test transform pipelines."""

    normalize = transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)
    train_ops: list[Callable] = [transforms.Resize((image_size, image_size))]

    if augment_train:
        train_ops.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.1,
                ),
            ]
        )

    train_ops.extend([transforms.ToTensor(), normalize])
    if augment_train:
        train_ops.append(transforms.RandomErasing(p=0.1))

    eval_ops = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ]

    return {
        "train": transforms.Compose(train_ops),
        "val": transforms.Compose(eval_ops),
        "test": transforms.Compose(eval_ops),
    }


def _normalize_split_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    if IMAGE_FILENAME_COLUMN not in normalized.columns:
        raise ValueError("Split file must contain an 'image' column.")

    normalized[IMAGE_PATH_COLUMN] = normalized[IMAGE_FILENAME_COLUMN].map(
        lambda image_name: f"images/{str(image_name).strip()}"
    )
    normalized[IMAGE_ID_COLUMN] = normalized[IMAGE_FILENAME_COLUMN].map(
        lambda image_name: Path(str(image_name).strip()).stem
    )

    return normalized


def resolve_dataset_layout(dataset_root: str | Path) -> dict[str, Path]:
    """Resolve the documented ADAPT dataset layout from a dataset root."""

    root = Path(dataset_root)
    partitions_dir = root / "partitions"
    split_paths = {
        "train": partitions_dir / "train.csv",
        "val": partitions_dir / "val.csv",
        "test": partitions_dir / "test.csv",
    }

    missing_paths = [str(path) for path in split_paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required split files: " + ", ".join(sorted(missing_paths))
        )

    return split_paths


def get_datasets(
    dataset_root: str | Path,
    image_size: int = 224,
    augment_train: bool = True,
) -> Dict[str, ISICRegressionDataset]:
    """Build train, val, and test datasets from the documented dataset layout."""

    split_paths = resolve_dataset_layout(dataset_root)
    tfms = get_transforms(image_size=image_size, augment_train=augment_train)
    return {
        split: ISICRegressionDataset(
            csv_path=csv_path,
            dataset_root=dataset_root,
            transform=tfms[split],
        )
        for split, csv_path in split_paths.items()
    }


def get_dataloaders(
    dataset_root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_train: bool = True,
    drop_last_train: bool = False,
) -> Dict[str, DataLoader]:
    """Build train, val, and test dataloaders from the documented dataset layout."""

    datasets = get_datasets(
        dataset_root=dataset_root,
        image_size=image_size,
        augment_train=augment_train,
    )

    loaders: Dict[str, DataLoader] = {}
    for split, ds in datasets.items():
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train" and drop_last_train),
        )

    return loaders


def smoke_test(
    dataset_root: str | Path,
    image_size: int = 224,
    batch_size: int = 4,
) -> None:
    """Load one batch per split and validate tensor shape, dtype, and target range."""

    loaders = get_dataloaders(
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
    )

    for split, loader in loaders.items():
        images, targets = next(iter(loader))
        assert images.dtype == torch.float32, f"[{split}] expected float32 images"
        assert targets.dtype == torch.float32, f"[{split}] expected float32 targets"
        assert images.ndim == 4, f"[{split}] expected batched image tensor"
        assert images.shape[1] == 3, f"[{split}] expected RGB images"
        assert images.shape[2] == image_size, f"[{split}] unexpected image height"
        assert images.shape[3] == image_size, f"[{split}] unexpected image width"
        assert targets.ndim == 1, f"[{split}] expected 1-D target tensor"
        assert torch.all(targets >= 0.0), f"[{split}] target below 0"
        assert torch.all(targets <= 1.0), f"[{split}] target above 1"

        print(
            f"[{split}] images={tuple(images.shape)} "
            f"targets={tuple(targets.shape)} "
            f"range=[{targets.min().item():.3f}, {targets.max().item():.3f}]"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the ADAPT dataloaders.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to the dataset root that contains images/ and partitions/.",
    )
    parser.add_argument("--size", type=int, default=224, help="Square image size.")
    parser.add_argument("--batch-size", type=int, default=4, help="Smoke-test batch size.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    smoke_test(
        dataset_root=args.dataset_root,
        image_size=args.size,
        batch_size=args.batch_size,
    )
