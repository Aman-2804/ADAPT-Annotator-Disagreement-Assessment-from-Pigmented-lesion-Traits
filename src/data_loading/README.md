# data_loading

Reusable data-loading and training layer for ADAPT image regression.
It predicts `dice_score_mean` in `[0, 1]` from dermoscopy images.

## Structure

```text
src/data_loading/
├── dataset.py
├── model.py
├── train.py
└── requirements.txt
```

Documented local dataset layout:

```text
data/
├── images/
└── partitions/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Expected partition CSV columns:

- `image`
- `dice_score_mean`
- `num_masks`
- `malignancy`
- `has_more_than_two_annots`
- `is_malignant`
- `dice_range`

## Setup

Use the repository Conda environment from the project root:

```bash
conda env create -f requirements.yml
conda activate adapt
```

`src/data_loading/requirements.txt` remains as a minimal dependency reference for this module, but the primary project setup is `requirements.yml`.

## Usage

All commands below should be run from the repository root.

Smoke test:

```bash
python -m src.data_loading.dataset --dataset-root data
```

Synthetic verification:

```bash
python scripts/verify_data_loading.py
```

Train:

```bash
python -m src.data_loading.train \
  --dataset-root data \
  --backbone resnet50 \
  --epochs 30
```

Hyperparameter search:

```bash
python -m src.data_loading.train \
  --dataset-root data \
  --search --n_trials 12
```

Supported backbones: `resnet18`, `resnet50`, `efficientnet_b0`, `efficientnet_b2`, `convnext_tiny`, `vit_b_16`

## Key Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset-root` | required | Dataset root containing `images/` and `partitions/` |
| `--backbone` | `resnet50` | Backbone architecture |
| `--epochs` | `30` | Max training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `3e-4` | Learning rate for full fine-tuning |
| `--dropout` | `0.3` | Dropout before final linear layer |
| `--alpha` | `0.5` | MSE weight in `alpha * MSE + (1 - alpha) * MAE` |
| `--n_trials` | `12` | Number of trials for `--search` |
