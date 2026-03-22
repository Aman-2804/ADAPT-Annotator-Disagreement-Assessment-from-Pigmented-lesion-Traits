"""
train.py
--------
Training, validation, and test loop for ISIC dice-score regression.

Loss
----
Weighted MSE + MAE:  L = α·MSE + (1-α)·MAE   (default α = 0.5)
- MSE provides strong gradient signal for large errors.
- MAE is more robust to the edge cases where dice_score_mean = 0.0
  (images with no annotator agreement).
- Sigmoid output keeps predictions in (0, 1), matching the target range.

Usage
-----
# Single run
python train.py --train_csv train.csv --val_csv val.csv --test_csv test.csv \
                --img_dir dataset/images --backbone resnet50 --epochs 30

# Hyperparameter search
python train.py --train_csv train.csv --val_csv val.csv --test_csv test.csv \
                --img_dir dataset/images --search --n_trials 12
"""

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from dataset import get_dataloaders
from model import RegressionModel, BackboneName


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class MSEMAELoss(nn.Module):
    """α·MSE + (1-α)·MAE"""

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        assert 0.0 <= alpha <= 1.0
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.alpha       * F.mse_loss(pred, target)
            + (1 - self.alpha) * F.l1_loss(pred, target)
        )


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def _run_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device:    torch.device,
    training:  bool,
) -> Dict[str, float]:
    model.train() if training else model.eval()
    total_loss = total_mse = total_mae = n = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images  = images.to(device,  non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            preds = model(images)
            loss  = criterion(preds, targets)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            bs          = images.size(0)
            total_loss += loss.item()                          * bs
            total_mse  += F.mse_loss(preds, targets).item()   * bs
            total_mae  += F.l1_loss(preds,  targets).item()   * bs
            n          += bs

    return {"loss": total_loss/n, "mse": total_mse/n, "mae": total_mae/n}


# ---------------------------------------------------------------------------
# Train + validate + test
# ---------------------------------------------------------------------------

def train(
    train_csv:    str,
    val_csv:      str,
    test_csv:     str,
    img_dir:      str,
    backbone:     BackboneName = "resnet50",
    epochs:       int   = 30,
    batch_size:   int   = 32,
    lr:           float = 3e-4,
    weight_decay: float = 1e-4,
    dropout:      float = 0.3,
    alpha:        float = 0.5,
    image_size:   int   = 224,
    warmup_epochs: int  = 3,
    patience:     int   = 8,
    device_str:   str   = "auto",
    save_dir:     str   = "checkpoints",
    num_workers:  int   = 4,
) -> Dict[str, List[float]]:
    """
    Full training run.

    Phase 1 (warm-up): train only the regression head for `warmup_epochs`.
    Phase 2 (fine-tune): unfreeze entire backbone with cosine LR decay.
    Early stopping on val MSE with configurable patience.
    Best checkpoint is evaluated on the test set at the end.
    """
    device    = _get_device(device_str)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    loaders = get_dataloaders(
        train_csv=train_csv, val_csv=val_csv, test_csv=test_csv,
        img_dir=img_dir, image_size=image_size,
        batch_size=batch_size, num_workers=num_workers,
    )

    print(f"\nBackbone: {backbone}  |  device: {device}")
    model     = RegressionModel(backbone=backbone, dropout=dropout).to(device)
    criterion = MSEMAELoss(alpha=alpha)

    # Warm-up: freeze backbone, train head only at higher LR
    _set_backbone_grad(model, requires_grad=False)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr * 10, weight_decay=weight_decay,
    )
    scheduler = None

    history: Dict[str, List[float]] = {
        k: [] for k in ["train_loss", "val_loss", "train_mse", "val_mse", "train_mae", "val_mae"]
    }
    best_val_mse = float("inf")
    best_state   = None
    no_improve   = 0

    for epoch in range(1, epochs + 1):

        if epoch == warmup_epochs + 1:
            print(f"\n[Epoch {epoch}] Unfreezing backbone → full fine-tuning")
            _set_backbone_grad(model, requires_grad=True)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = CosineAnnealingLR(
                optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
            )
        elif epoch > warmup_epochs + 1 and scheduler:
            scheduler.step()

        t0           = time.time()
        train_m      = _run_epoch(model, loaders["train"], criterion, optimizer, device, training=True)
        val_m        = _run_epoch(model, loaders["val"],   criterion, None,      device, training=False)

        for key, src in [("train_loss", train_m["loss"]), ("val_loss", val_m["loss"]),
                         ("train_mse",  train_m["mse"]),  ("val_mse",  val_m["mse"]),
                         ("train_mae",  train_m["mae"]),  ("val_mae",  val_m["mae"])]:
            history[key].append(src)

        print(
            f"Epoch {epoch:03d}/{epochs}  "
            f"train_loss={train_m['loss']:.4f}  val_loss={val_m['loss']:.4f}  "
            f"val_mse={val_m['mse']:.4f}  val_mae={val_m['mae']:.4f}  "
            f"({time.time()-t0:.1f}s)"
        )

        if val_m["mse"] < best_val_mse:
            best_val_mse = val_m["mse"]
            best_state   = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path / f"{backbone}_best.pt")
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch} ({patience} epochs without improvement).")
                break

    # --- Test ---------------------------------------------------------------
    print("\nLoading best checkpoint for test evaluation…")
    model.load_state_dict(best_state)
    test_m = _run_epoch(model, loaders["test"], criterion, None, device, training=False)
    print(
        f"\n{'='*40}\n"
        f"  Test MSE : {test_m['mse']:.6f}\n"
        f"  Test MAE : {test_m['mae']:.6f}\n"
        f"{'='*40}\n"
    )

    with open(save_path / f"{backbone}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return history


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

def hparam_search(
    train_csv: str,
    val_csv:   str,
    test_csv:  str,
    img_dir:   str,
    n_trials:  int = 12,
    epochs_per_trial: int = 10,
) -> None:
    """
    Random search over backbone, lr, dropout, and loss alpha.
    Ranks trials by best val MSE. Re-run the winner with more epochs.
    """
    import random

    space = {
        "backbone":     ["resnet50", "efficientnet_b0", "convnext_tiny"],
        "lr":           [1e-4, 3e-4, 1e-3],
        "dropout":      [0.2, 0.3, 0.5],
        "alpha":        [0.3, 0.5, 0.7],
        "weight_decay": [1e-5, 1e-4, 1e-3],
    }

    results = []
    for trial in range(1, n_trials + 1):
        cfg = {k: random.choice(v) for k, v in space.items()}
        print(f"\n--- Trial {trial}/{n_trials}: {cfg} ---")
        try:
            history      = train(
                train_csv=train_csv, val_csv=val_csv,
                test_csv=test_csv,   img_dir=img_dir,
                epochs=epochs_per_trial,
                save_dir=f"checkpoints/trial_{trial}",
                **cfg,
            )
            best_val_mse = min(history["val_mse"])
            results.append({"trial": trial, "config": cfg, "best_val_mse": best_val_mse})
        except Exception as e:
            print(f"Trial {trial} failed: {e}")

    results.sort(key=lambda r: r["best_val_mse"])
    print("\n=== Search Results (best → worst val MSE) ===")
    for r in results:
        print(f"  Trial {r['trial']:02d}  val_mse={r['best_val_mse']:.6f}  {r['config']}")

    print(f"\nBest config: {results[0]['config']}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device(s: str) -> torch.device:
    if s == "auto":
        if torch.cuda.is_available():            return torch.device("cuda")
        if torch.backends.mps.is_available():   return torch.device("mps")
        return torch.device("cpu")
    return torch.device(s)


def _set_backbone_grad(model: RegressionModel, requires_grad: bool) -> None:
    for name, param in model.named_parameters():
        is_head = any(h in name for h in ("net.fc", "net.classifier", "net.heads"))
        if not is_head:
            param.requires_grad = requires_grad


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv",  required=True)
    p.add_argument("--val_csv",    required=True)
    p.add_argument("--test_csv",   required=True)
    p.add_argument("--img_dir",    required=True)
    p.add_argument("--backbone",   default="resnet50")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--dropout",    type=float, default=0.3)
    p.add_argument("--alpha",      type=float, default=0.5,
                   help="MSE weight in MSE+MAE loss (0=pure MAE, 1=pure MSE)")
    p.add_argument("--search",     action="store_true")
    p.add_argument("--n_trials",   type=int,   default=12)
    args = p.parse_args()

    if args.search:
        hparam_search(
            train_csv=args.train_csv, val_csv=args.val_csv,
            test_csv=args.test_csv,   img_dir=args.img_dir,
            n_trials=args.n_trials,
        )
    else:
        train(
            train_csv=args.train_csv, val_csv=args.val_csv,
            test_csv=args.test_csv,   img_dir=args.img_dir,
            backbone=args.backbone,   epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr,
            dropout=args.dropout,     alpha=args.alpha,
        )
