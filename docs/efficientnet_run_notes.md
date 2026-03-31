# EfficientNet Run Notes

Issue #13. Both `efficientnet_b0` and `efficientnet_b2` are supported by the existing training pipeline.

## Variants

- `efficientnet_b0` — lighter, 224 px input, comparable to ResNet-18/50 runs.
- `efficientnet_b2` — slightly larger. It does not strictly require 260 px inputs, but it is reasonable to evaluate at a larger resolution than 224 as a tuning choice.

## Hyperparameter choices

- lr `1e-4` for the full fine-tune phase (lower than ResNet default of `3e-4`; EfficientNet fine-tuning tends to be more sensitive).
- dropout `0.3`, alpha `0.5`, weight decay `1e-4` — kept consistent with ResNet runs so comparisons are clean.
- batch size `32`, warmup 3 epochs, patience 8 — same as other runs.
- `efficientnet_b2` image size should be treated as a tuning parameter. The search flow now samples B2 at `224`, `256`, and `288`, while other backbones stay at `224`.

## Commands

```bash
# B0
python -m src.data_loading.train \
  --dataset-root data \
  --backbone efficientnet_b0 \
  --lr 1e-4 \
  --epochs 30

# B2
python -m src.data_loading.train \
  --dataset-root data \
  --backbone efficientnet_b2 \
  --image-size 260 \
  --lr 1e-4 \
  --epochs 30
```

If you want to match the installed torchvision pretrained preset more closely, note that `EfficientNet_B2_Weights.IMAGENET1K_V1.transforms()` uses a 288 px crop/resize pipeline. This repo currently applies a simple square resize, so 260 vs 288 should be treated as an experiment setting, not a hard requirement.

Hyperparameter search keeps the baseline backbones at 224 px and only varies `efficientnet_b2` resolution:

```bash
python -m src.data_loading.train \
  --dataset-root data \
  --search \
  --n-trials 12 \
  --epochs-per-trial 10
```

Output lands in `artifacts/training/efficientnet_b0` and `artifacts/training/efficientnet_b2` by default.

## Comparing results

After all backbone runs finish:

```bash
python scripts/compare_backbones.py \
  --run-dirs \
    artifacts/training/resnet50 \
    artifacts/training/resnet18 \
    artifacts/training/efficientnet_b0 \
    artifacts/training/efficientnet_b2 \
  --output artifacts/comparison_table.csv
```

Reads `metrics_summary.json` from each run directory and writes a single sorted CSV with val/test MSE, MAE, RMSE, and Pearson r per backbone.

## Current local run

Local comparison artifacts generated on the full dataset:

- `artifacts/training/resnet50`
- `artifacts/training/efficientnet_b0`
- `artifacts/training/efficientnet_b2_288`
- `artifacts/comparison_table.csv`

Compact 4-epoch comparison with ImageNet initialization:

| Model | Image size | Val MSE | Val MAE | Test MSE | Test MAE | Test Pearson r |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 224 | 0.016058 | 0.087369 | 0.025622 | 0.104381 | 0.600420 |
| EfficientNet-B2 | 288 | 0.021581 | 0.103633 | 0.026993 | 0.111375 | 0.557683 |
| EfficientNet-B0 | 224 | 0.024181 | 0.106173 | 0.027185 | 0.109168 | 0.565834 |

On this short run, ResNet-50 remained best. EfficientNet-B2 at 288 outperformed EfficientNet-B0 on validation metrics, which is enough to justify keeping resolution tunable instead of forcing B2 to 224.

## Notes

- If B2 does not beat B0, stick with B0 for the final report — the extra resolution is not worth the compute at this dataset size.
- Whichever EfficientNet variant wins feeds into Issue #10 (Grad-CAM) and Issue #9 (stratified analysis).
