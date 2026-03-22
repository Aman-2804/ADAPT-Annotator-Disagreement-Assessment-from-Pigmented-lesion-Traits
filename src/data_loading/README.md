# data_loading

Reusable data-loading and training layer for ISIC image regression.  
Predicts `dice_score_mean` (annotator agreement, range `[0, 1]`) from dermoscopy images.

---

## Structure

```
src/data_loading/
├── dataset.py        # Dataset class, transforms, DataLoader helpers, smoke test
├── model.py          # Pretrained backbone fine-tuning for regression
├── train.py          # Training loop, evaluation, hyperparameter search
├── requirements.txt
└── dataset/
    ├── images/           # All .JPG images (flat folder)
    └── partitions/
        ├── train.csv     # 1675 samples
        ├── val.csv       #  240 samples
        └── test.csv      #  479 samples
```

CSV columns: `image`, `dice_score_mean`, `num_masks`, `malignancy`, `has_more_than_two_annots`, `is_malignant`, `dice_range`

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

All commands should be run from `src/data_loading/`.

### Smoke test
Verifies that batches load correctly from all three splits before training.

```bash
python dataset.py \
  --train_csv dataset/partitions/train.csv \
  --val_csv   dataset/partitions/val.csv \
  --test_csv  dataset/partitions/test.csv \
  --img_dir   dataset/images
```

### Train
```bash
python train.py \
  --train_csv dataset/partitions/train.csv \
  --val_csv   dataset/partitions/val.csv \
  --test_csv  dataset/partitions/test.csv \
  --img_dir   dataset/images \
  --backbone resnet50 \
  --epochs 30
```

Supported backbones: `resnet18`, `resnet50`, `efficientnet_b0`, `efficientnet_b2`, `convnext_tiny`, `vit_b_16`

### Hyperparameter search
Runs random search over backbone, learning rate, dropout, and loss alpha. Ranks trials by best val MSE.

```bash
python train.py \
  --train_csv dataset/partitions/train.csv \
  --val_csv   dataset/partitions/val.csv \
  --test_csv  dataset/partitions/test.csv \
  --img_dir   dataset/images \
  --search --n_trials 12
```

---

## Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--backbone` | `resnet50` | Backbone architecture |
| `--epochs` | `30` | Max training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `3e-4` | Learning rate (full fine-tune phase) |
| `--dropout` | `0.3` | Dropout before final linear layer |
| `--alpha` | `0.5` | MSE weight in `α·MSE + (1-α)·MAE` loss |
| `--n_trials` | `12` | Number of trials for `--search` |

---

## Baseline results (ResNet50, 30 epochs)

| Metric | Score |
|--------|-------|
| Test MSE | 0.0283 |
| Test MAE | 0.1075 |

Training uses a 3-epoch head-only warm-up followed by full fine-tuning with cosine LR decay and early stopping (patience=8) on val MSE.