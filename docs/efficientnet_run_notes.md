# EfficientNet Run Notes

Issue #13. Both `efficientnet_b0` and `efficientnet_b2` are supported by the existing training pipeline.

## Variants

- `efficientnet_b0` — lighter, 224 px input, comparable to ResNet-18/50 runs.
- `efficientnet_b2` — slightly larger, designed for 260 px input. Use `--image-size 260` or the pretrained spatial statistics won't line up.

## Hyperparameter choices

- lr `1e-4` for the full fine-tune phase (lower than ResNet default of `3e-4`; EfficientNet fine-tuning tends to be more sensitive).
- dropout `0.3`, alpha `0.5`, weight decay `1e-4` — kept consistent with ResNet runs so comparisons are clean.
- batch size `32`, warmup 3 epochs, patience 8 — same as other runs.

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

## Notes

- If B2 does not beat B0, stick with B0 for the final report — the extra resolution is not worth the compute at this dataset size.
- Whichever EfficientNet variant wins feeds into Issue #10 (Grad-CAM) and Issue #9 (stratified analysis).
