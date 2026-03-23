# data_loading

Reusable data-loading and training layer for ADAPT image regression.
Predicts `dice_score_mean` (annotator agreement, range `[0, 1]`) from dermoscopy images.

---

## Structure

```
src/data_loading/
├── dataset.py        # Dataset class, transforms, DataLoader helpers, smoke test
├── model.py          # Pretrained backbone fine-tuning for regression
├── train.py          # Training loop, evaluation, hyperparameter search
├── requirements.txt
```

Documented local dataset layout:

```
data/
├── images/
└── metadata/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Required CSV columns: `image_id`, `image_path`, `dice_score_mean`

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

All commands should be run from the repository root unless you intentionally want
to execute the module files directly.

### Smoke test
Verifies that batches load correctly from all three splits before training.

```bash
python -m src.data_loading.dataset --dataset-root data
```

### Synthetic verification
Creates a temporary fixture that matches the manifest contract and confirms one
batch can be loaded from each split without requiring the real dataset.

```bash
python scripts/verify_data_loading.py
```

### Train
```bash
python -m src.data_loading.train \
  --dataset-root data \
  --backbone resnet50 \
  --epochs 30
```

Supported backbones: `resnet18`, `resnet50`, `efficientnet_b0`, `efficientnet_b2`, `convnext_tiny`, `vit_b_16`

### Hyperparameter search
Runs random search over backbone, learning rate, dropout, and loss alpha. Ranks trials by best val MSE.

```bash
python -m src.data_loading.train \
  --dataset-root data \
  --search --n_trials 12
```

---

## Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset-root` | required | Dataset root containing `images/` and `metadata/` |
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
