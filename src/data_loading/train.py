"""Training entry point for ADAPT image-based disagreement regression."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

if __package__:
    from .dataset import ISICRegressionDataset, get_datasets, get_dataloaders
    from .model import BackboneName, RegressionModel, WeightSource
else:
    from dataset import ISICRegressionDataset, get_datasets, get_dataloaders
    from model import BackboneName, RegressionModel, WeightSource


class MSEMAELoss(nn.Module):
    """alpha * MSE + (1 - alpha) * MAE."""

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * F.mse_loss(pred, target) + (1.0 - self.alpha) * F.l1_loss(
            pred, target
        )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    training: bool,
) -> Dict[str, float]:
    model.train(training)
    total_loss = total_mse = total_mae = total_examples = 0.0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            preds = model(images)
            loss = criterion(preds, targets)

            if training:
                if optimizer is None:
                    raise ValueError("optimizer is required during training")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_size = float(images.size(0))
            total_loss += loss.item() * batch_size
            total_mse += F.mse_loss(preds, targets).item() * batch_size
            total_mae += F.l1_loss(preds, targets).item() * batch_size
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "mse": total_mse / total_examples,
        "mae": total_mae / total_examples,
    }


def train(
    dataset_root: str | Path,
    backbone: BackboneName = "resnet50",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    alpha: float = 0.5,
    image_size: int = 224,
    warmup_epochs: int = 3,
    patience: int = 8,
    device_str: str = "auto",
    output_dir: str | Path = "artifacts/training/resnet50",
    num_workers: int = 4,
    seed: int = 7,
    weight_source: WeightSource = "imagenet",
    augment_train: bool = True,
) -> Dict[str, Any]:
    """Run training, persist artifacts, and return a structured summary."""

    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(seed)
    device = _get_device(device_str)

    loaders = get_dataloaders(
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        augment_train=augment_train,
        pin_memory=device.type != "cpu",
    )

    eval_datasets = get_datasets(
        dataset_root=dataset_root,
        image_size=image_size,
        augment_train=False,
    )
    eval_loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type != "cpu",
        )
        for split, dataset in eval_datasets.items()
    }

    model = RegressionModel(
        backbone=backbone,
        dropout=dropout,
        weight_source=weight_source,
    ).to(device)
    criterion = MSEMAELoss(alpha=alpha)

    if warmup_epochs > epochs:
        raise ValueError("warmup_epochs cannot exceed epochs")

    _set_backbone_grad(model, requires_grad=False)
    optimizer = AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=lr * 10,
        weight_decay=weight_decay,
    )
    scheduler: Optional[CosineAnnealingLR] = None

    history: Dict[str, List[float]] = {
        key: []
        for key in (
            "train_loss",
            "val_loss",
            "train_mse",
            "val_mse",
            "train_mae",
            "val_mae",
            "learning_rate",
        )
    }
    epoch_rows: list[dict[str, Any]] = []
    best_val_mse = float("inf")
    best_epoch = 0
    best_state: Optional[dict[str, torch.Tensor]] = None
    best_val_metrics: Optional[dict[str, float]] = None
    no_improve = 0

    run_config = {
        "dataset_root": str(dataset_root),
        "backbone": backbone,
        "weight_source": weight_source,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "alpha": alpha,
        "image_size": image_size,
        "warmup_epochs": warmup_epochs,
        "patience": patience,
        "device": str(device),
        "seed": seed,
        "num_workers": num_workers,
        "augment_train": augment_train,
    }
    _write_json(output_dir / "run_config.json", run_config)

    print(f"Training {backbone} on {device} with weights={weight_source}")

    for epoch in range(1, epochs + 1):
        if epoch == warmup_epochs + 1:
            _set_backbone_grad(model, requires_grad=True)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            if epochs > warmup_epochs:
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, epochs - warmup_epochs),
                    eta_min=1e-6,
                )

        start_time = time.time()
        train_metrics = _run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            training=True,
        )
        val_metrics = _run_epoch(
            model=model,
            loader=eval_loaders["val"],
            criterion=criterion,
            optimizer=None,
            device=device,
            training=False,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_mse"].append(train_metrics["mse"])
        history["val_mse"].append(val_metrics["mse"])
        history["train_mae"].append(train_metrics["mae"])
        history["val_mae"].append(val_metrics["mae"])
        history["learning_rate"].append(current_lr)

        duration_seconds = time.time() - start_time
        epoch_rows.append(
            {
                "epoch": epoch,
                "learning_rate": current_lr,
                "train_loss": train_metrics["loss"],
                "train_mse": train_metrics["mse"],
                "train_mae": train_metrics["mae"],
                "val_loss": val_metrics["loss"],
                "val_mse": val_metrics["mse"],
                "val_mae": val_metrics["mae"],
                "duration_seconds": duration_seconds,
            }
        )

        print(
            f"Epoch {epoch:03d}/{epochs} "
            f"lr={current_lr:.6g} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_mse={val_metrics['mse']:.4f} "
            f"val_mae={val_metrics['mae']:.4f} "
            f"({duration_seconds:.1f}s)"
        )

        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = dict(val_metrics)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch}: "
                    f"no validation improvement for {patience} epochs."
                )
                break

        if scheduler is not None:
            scheduler.step()

    if best_state is None or best_val_metrics is None:
        raise RuntimeError("training finished without producing a best checkpoint")

    model.load_state_dict(best_state)

    metrics_by_split: dict[str, dict[str, float]] = {}
    prediction_files: dict[str, str] = {}
    for split_name, loader in eval_loaders.items():
        predictions = _predict_split(model=model, loader=loader, device=device)
        metrics_by_split[split_name] = _evaluate_predictions(
            predictions["targets"],
            predictions["predictions"],
        )
        prediction_path = output_dir / f"predictions_{split_name}.csv"
        _write_predictions(prediction_path, predictions)
        prediction_files[split_name] = str(prediction_path)

    checkpoint_payload = {
        "model_state_dict": best_state,
        "model_config": {
            "backbone": backbone,
            "dropout": dropout,
            "weight_source": weight_source,
        },
        "training_config": run_config,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "metrics_by_split": metrics_by_split,
    }
    checkpoint_path = output_dir / "best_checkpoint.pt"
    torch.save(checkpoint_payload, checkpoint_path)

    _write_json(output_dir / "training_history.json", history)
    _write_epoch_metrics(output_dir / "epoch_metrics.csv", epoch_rows)

    summary = {
        "dataset_root": str(dataset_root),
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(output_dir / "run_config.json"),
        "history_path": str(output_dir / "training_history.json"),
        "epoch_metrics_path": str(output_dir / "epoch_metrics.csv"),
        "best_epoch": best_epoch,
        "backbone": backbone,
        "weight_source": weight_source,
        "metrics_by_split": metrics_by_split,
        "prediction_files": prediction_files,
    }
    _write_json(output_dir / "metrics_summary.json", summary)

    return summary


def load_checkpoint(checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a saved training checkpoint bundle."""

    checkpoint = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"{checkpoint_path} is not a valid ADAPT checkpoint bundle")
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> RegressionModel:
    """Restore a RegressionModel using the checkpoint's saved model config."""

    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    model_config = checkpoint["model_config"]
    model = RegressionModel(
        backbone=model_config["backbone"],
        dropout=model_config["dropout"],
        weight_source=model_config["weight_source"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def hparam_search(
    dataset_root: str | Path,
    n_trials: int = 12,
    epochs_per_trial: int = 10,
    output_root: str | Path = "artifacts/training/search",
    weight_source: WeightSource = "imagenet",
) -> list[dict[str, Any]]:
    """Run a small random search over supported backbone and optimization settings."""

    search_space = {
        "backbone": ["resnet50", "efficientnet_b0", "efficientnet_b2", "convnext_tiny"],
        "lr": [1e-4, 3e-4, 1e-3],
        "dropout": [0.2, 0.3, 0.5],
        "alpha": [0.3, 0.5, 0.7],
        "weight_decay": [1e-5, 1e-4, 1e-3],
    }
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    backbone_image_sizes: dict[str, list[int]] = {
        "resnet50": [224],
        "efficientnet_b0": [224],
        "efficientnet_b2": [224, 256, 288],
        "convnext_tiny": [224],
    }

    results: list[dict[str, Any]] = []
    for trial in range(1, n_trials + 1):
        config = {key: random.choice(values) for key, values in search_space.items()}
        image_size = random.choice(backbone_image_sizes[config["backbone"]])
        print(f"Trial {trial}/{n_trials}: {config} image_size={image_size}")
        try:
            summary = train(
                dataset_root=dataset_root,
                epochs=epochs_per_trial,
                image_size=image_size,
                output_dir=output_root / f"trial_{trial:02d}",
                weight_source=weight_source,
                **config,
            )
            results.append(
                {
                    "trial": trial,
                    "config": {**config, "image_size": image_size},
                    "best_val_mse": summary["metrics_by_split"]["val"]["mse"],
                    "output_dir": str((output_root / f"trial_{trial:02d}").resolve()),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "trial": trial,
                    "config": {**config, "image_size": image_size},
                    "error": str(exc),
                }
            )

    successful_results = [result for result in results if "best_val_mse" in result]
    successful_results.sort(key=lambda result: result["best_val_mse"])
    _write_json(output_root / "search_results.json", {"results": results})

    if successful_results:
        print("Best config:", successful_results[0]["config"])
    else:
        print("No successful hyperparameter trials completed.")

    return results


def _predict_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, list[Any]]:
    dataset = loader.dataset
    if not isinstance(dataset, ISICRegressionDataset):
        raise TypeError("prediction export expects ISICRegressionDataset instances")

    image_ids = dataset.image_ids
    image_paths = [str(path.relative_to(dataset.dataset_root)) for path in dataset.image_paths]

    cursor = 0
    prediction_rows = {
        "image_ids": [],
        "image_paths": [],
        "targets": [],
        "predictions": [],
    }
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            batch_size = images.size(0)
            batch_slice = slice(cursor, cursor + batch_size)
            preds = model(images.to(device, non_blocking=True)).detach().cpu().tolist()

            prediction_rows["image_ids"].extend(image_ids[batch_slice])
            prediction_rows["image_paths"].extend(image_paths[batch_slice])
            prediction_rows["targets"].extend(targets.tolist())
            prediction_rows["predictions"].extend(preds)
            cursor += batch_size

    return prediction_rows


def _evaluate_predictions(targets: list[float], predictions: list[float]) -> dict[str, float]:
    y_true = np.array(targets, dtype=float)
    y_pred = np.array(predictions, dtype=float)
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))

    if len(y_true) < 2:
        pearson_r = float("nan")
    else:
        y_true_std = float(np.std(y_true))
        y_pred_std = float(np.std(y_pred))
        if y_true_std == 0.0 or y_pred_std == 0.0:
            pearson_r = float("nan")
        else:
            pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {"mse": mse, "mae": mae, "rmse": rmse, "pearson_r": pearson_r}


def _write_predictions(path: Path, rows: dict[str, list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "image_path", "target", "prediction"])
        for image_id, image_path, target, prediction in zip(
            rows["image_ids"],
            rows["image_paths"],
            rows["targets"],
            rows["predictions"],
        ):
            writer.writerow(
                [
                    image_id,
                    image_path,
                    f"{float(target):.6f}",
                    f"{float(prediction):.6f}",
                ]
            )


def _write_epoch_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "epoch",
            "learning_rate",
            "train_loss",
            "train_mse",
            "train_mae",
            "val_loss",
            "val_mse",
            "val_mae",
            "duration_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _get_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_name)


def _set_backbone_grad(model: RegressionModel, requires_grad: bool) -> None:
    for name, param in model.named_parameters():
        is_head = any(head_name in name for head_name in ("net.fc", "net.classifier", "net.heads"))
        if not is_head:
            param.requires_grad = requires_grad


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ADAPT disagreement regressors.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--backbone", default="resnet50")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--disable-augment-train", action="store_true")
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--epochs-per-trial", type=int, default=10)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    output_dir = args.output_dir or Path(f"artifacts/training/{args.backbone}")

    if args.search:
        hparam_search(
            dataset_root=args.dataset_root,
            n_trials=args.n_trials,
            epochs_per_trial=args.epochs_per_trial,
            output_root=output_dir,
            weight_source=args.weights,
        )
        return 0

    summary = train(
        dataset_root=args.dataset_root,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        alpha=args.alpha,
        image_size=args.image_size,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        device_str=args.device,
        output_dir=output_dir,
        num_workers=args.num_workers,
        seed=args.seed,
        weight_source=args.weights,
        augment_train=not args.disable_augment_train,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
