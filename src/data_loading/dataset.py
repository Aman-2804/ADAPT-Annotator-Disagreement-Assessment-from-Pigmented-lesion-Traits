"""
dataset.py
----------
Data-loading layer for ISIC image regression.

CSV layout (train.csv / val.csv / test.csv)
--------------------------------------------
image             : filename, e.g. ISIC_0000270.JPG
dice_score_mean   : float in [0, 1]  ← regression target
num_masks         : int
malignancy        : str
has_more_than_two_annots : bool
is_malignant      : bool
dice_range        : str  (low / medium / high)

Images live in a single flat folder (e.g. dataset/images/).
"""

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ISICRegressionDataset(Dataset):
    """
    Loads (image, dice_score_mean) pairs from one of the pre-split CSVs.

    Parameters
    ----------
    csv_path  : path to train.csv / val.csv / test.csv
    img_dir   : folder that contains all .JPG images
    transform : torchvision transform applied to the PIL image
    """

    def __init__(
        self,
        csv_path: str | Path,
        img_dir: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.img_dir   = Path(img_dir)
        self.transform = transform

        df = pd.read_csv(csv_path)
        self.filenames: list[str]  = df["image"].tolist()
        self.targets:   np.ndarray = df["dice_score_mean"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_dir / self.filenames[idx]
        image    = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        return image, target


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(
    image_size: int = 224,
    augment_train: bool = True,
) -> Dict[str, transforms.Compose]:
    """
    Returns {'train', 'val', 'test'} transform pipelines.

    Train pipeline adds spatial + colour augmentation.
    Val / test pipelines are deterministic (resize + normalize only).
    """
    normalize = transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)

    train_ops = [
        transforms.Resize((image_size, image_size)),
    ]
    if augment_train:
        train_ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    train_ops += [transforms.ToTensor(), normalize]
    if augment_train:
        train_ops.append(transforms.RandomErasing(p=0.1))

    eval_ops = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ]

    return {
        "train": transforms.Compose(train_ops),
        "val":   transforms.Compose(eval_ops),
        "test":  transforms.Compose(eval_ops),
    }


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------

def get_dataloaders(
    train_csv: str | Path,
    val_csv:   str | Path,
    test_csv:  str | Path,
    img_dir:   str | Path,
    image_size:   int  = 224,
    batch_size:   int  = 32,
    num_workers:  int  = 4,
    pin_memory:   bool = True,
    augment_train: bool = True,
) -> Dict[str, DataLoader]:
    """
    Builds DataLoaders from the three pre-split CSVs.

    Returns
    -------
    {'train', 'val', 'test'} → DataLoader
    Each batch: (images: FloatTensor[B, 3, H, W], targets: FloatTensor[B])
    """
    tfms = get_transforms(image_size=image_size, augment_train=augment_train)

    datasets = {
        "train": ISICRegressionDataset(train_csv, img_dir, transform=tfms["train"]),
        "val":   ISICRegressionDataset(val_csv,   img_dir, transform=tfms["val"]),
        "test":  ISICRegressionDataset(test_csv,  img_dir, transform=tfms["test"]),
    }

    loaders: Dict[str, DataLoader] = {}
    for split, ds in datasets.items():
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train"),
        )

    total = sum(len(d) for d in datasets.values())
    print(f"Dataset splits (total={total})")
    for split, ds in datasets.items():
        print(f"  {split:5s}: {len(ds):4d} samples ({100*len(ds)/total:.1f}%)")

    return loaders


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def smoke_test(
    train_csv: str | Path,
    val_csv:   str | Path,
    test_csv:  str | Path,
    img_dir:   str | Path,
    image_size: int = 224,
    batch_size: int = 4,
) -> None:
    """
    Loads one batch from each split and verifies shapes, dtypes, and
    that dice_score_mean targets are in [0, 1].
    """
    print("\n=== Smoke Test ===")
    loaders = get_dataloaders(
        train_csv=train_csv, val_csv=val_csv, test_csv=test_csv,
        img_dir=img_dir, image_size=image_size,
        batch_size=batch_size, num_workers=0, pin_memory=False,
    )

    for split, loader in loaders.items():
        images, targets = next(iter(loader))

        assert images.dtype   == torch.float32,  f"[{split}] images dtype"
        assert targets.dtype  == torch.float32,  f"[{split}] targets dtype"
        assert images.ndim    == 4,              f"[{split}] expected 4-D tensor"
        assert images.shape[1] == 3,             f"[{split}] expected 3 channels"
        assert images.shape[2] == image_size,    f"[{split}] height mismatch"
        assert images.shape[3] == image_size,    f"[{split}] width mismatch"
        assert targets.ndim   == 1,              f"[{split}] targets should be 1-D"
        assert targets.min()  >= 0.0,            f"[{split}] target below 0"
        assert targets.max()  <= 1.0,            f"[{split}] target above 1"

        print(
            f"  [{split}] images={tuple(images.shape)}  "
            f"targets={tuple(targets.shape)}  "
            f"range=[{targets.min():.3f}, {targets.max():.3f}]  ✓"
        )

    print("=== All checks passed ===\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv",   required=True)
    p.add_argument("--test_csv",  required=True)
    p.add_argument("--img_dir",   required=True)
    p.add_argument("--size",      type=int, default=224)
    args = p.parse_args()

    smoke_test(
        train_csv=args.train_csv, val_csv=args.val_csv,
        test_csv=args.test_csv,   img_dir=args.img_dir,
        image_size=args.size,
    )
