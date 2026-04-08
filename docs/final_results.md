# Final Results

Single source of truth for ADAPT model comparison metrics.
All numbers are produced by the shared evaluation path in
[src/evaluate.py](../src/evaluate.py) using `compute_metrics`.

---

## Model Comparison

### Test Split

| Model | MSE | MAE | RMSE | Pearson r |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | 0.0268 | 0.1060 | 0.1636 | **0.6163** |
| ResNet-50 | 0.0282 | 0.1050 | 0.1679 | 0.6009 |
| Constant mean | 0.0389 | 0.1444 | 0.1973 | ~0 |
| Linear filesize regression | 0.0393 | 0.1438 | 0.1982 | 0.0114 |
| ResNet-18 | 0.0799 | 0.2024 | 0.2826 | 0.0496 |

### Validation Split

| Model | MSE | MAE | RMSE | Pearson r |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | **0.0162** | 0.0922 | **0.1273** | **0.7705** |
| ResNet-50 | 0.0166 | **0.0880** | 0.1290 | 0.7691 |
| Constant mean | 0.0378 | 0.1391 | 0.1945 | ~0 |
| Linear filesize regression | 0.0378 | 0.1384 | 0.1943 | 0.0622 |
| ResNet-18 | 0.0819 | 0.2099 | 0.2862 | 0.0340 |

### Best Model

**EfficientNet-B0** achieved the best test Pearson r (0.616) and the lowest
validation MSE (0.0162). ResNet-50 is a close second with the lowest
validation MAE (0.088) and comparable correlation (test r = 0.601).

Both CNN models substantially outperform the baselines, confirming that
image content carries meaningful signal for predicting inter-annotator
disagreement beyond what file metadata alone provides.

ResNet-18 trained for only 2 effective epochs (early stopping at epoch 10,
best at epoch 2) and performed worse than baselines on MSE, indicating it
was under-trained or lacks capacity for this task.

---

## Ablation Summary

### What was varied

| Parameter | ResNet-50 | EfficientNet-B0 | ResNet-18 |
|---|---|---|---|
| Backbone | resnet50 | efficientnet_b0 | resnet18 |
| Image size | 224 | 224 | 224 |
| Learning rate | 3e-4 | 1e-4 | 3e-4 |
| Epochs (max) | 30 | 30 | 30 |
| Best epoch | 19 | 17 | 2 |
| Early stopped at | 27 | 25 | 10 |
| Weight source | ImageNet | ImageNet | ImageNet |

### What was held constant

- Dropout: 0.3
- Alpha (loss mix): 0.5
- Weight decay: 1e-4
- Batch size: 32
- Warmup epochs: 3 (frozen backbone, 10x LR)
- Patience: 8
- Seed: 7
- Device: CPU
- Augmentation: enabled (train split only)

### Key observations

- **Backbone choice matters but is not decisive.** EfficientNet-B0 and
  ResNet-50 perform within 2% of each other on every metric.
- **Learning rate sensitivity.** EfficientNet-B0 needed a lower LR (1e-4
  vs 3e-4) for stable convergence, consistent with known fine-tuning
  behavior for EfficientNet architectures.
- **ResNet-18 under-performed.** Its best checkpoint (epoch 2) was within
  the frozen-backbone warmup phase, suggesting the unfrozen fine-tuning
  diverged. This may reflect insufficient capacity or LR sensitivity.
- **EfficientNet-B2 at 288 px** was attempted but did not complete within
  the available compute budget (CPU-only training). Partial results through
  epoch 15 showed val MSE of 0.0170, competitive with B0 but not clearly
  better. This variant should be revisited if GPU compute becomes available.

---

## Artifact Locations

Each row traces to a specific artifact directory. All are gitignored but
reproducible via the commands below.

| Model | Artifact directory |
|---|---|
| ResNet-50 | `artifacts/training/resnet50/` |
| EfficientNet-B0 | `artifacts/training/efficientnet_b0/` |
| ResNet-18 | `artifacts/training/resnet18/` |
| Baselines | `artifacts/baselines/` |
| Comparison CSV | `artifacts/comparison_table.csv` |

Each CNN run directory contains:
`run_config.json`, `best_checkpoint.pt`, `training_history.json`,
`epoch_metrics.csv`, `metrics_summary.json`, `predictions_{train,val,test}.csv`.

---

## Reproduction Commands

```bash
# Baselines
python -m src.run baselines --dataset-root data --output-dir artifacts/baselines

# ResNet-50
python -m src.run train \
  --dataset-root data --backbone resnet50 \
  --epochs 30 --output-dir artifacts/training/resnet50

# EfficientNet-B0
python -m src.run train \
  --dataset-root data --backbone efficientnet_b0 \
  --lr 1e-4 --epochs 30 --output-dir artifacts/training/efficientnet_b0

# ResNet-18
python -m src.run train \
  --dataset-root data --backbone resnet18 \
  --epochs 30 --output-dir artifacts/training/resnet18

# Generate comparison table
python scripts/compare_backbones.py \
  --run-dirs artifacts/training/resnet50 \
             artifacts/training/efficientnet_b0 \
             artifacts/training/resnet18 \
  --output artifacts/comparison_table.csv

# Re-evaluate any run
python -m src.run evaluate --run-dir artifacts/training/resnet50 --json
```

---

## Integration Notes

### Evaluation consistency

All models (baselines and CNNs) score predictions through
[src/evaluate.py](../src/evaluate.py) via `compute_metrics()`. This
guarantees identical metric definitions (MSE, MAE, RMSE, Pearson r)
across every number in this document and the report.

### Training pipeline

[src/data_loading/train.py](../src/data_loading/train.py) writes
standardized artifact bundles. The CLI entrypoint
[src/run.py](../src/run.py) exposes `train`, `baselines`, `evaluate`,
and `search` subcommands.

### Baselines

[src/baselines.py](../src/baselines.py) provides constant-mean and
ridge-regularized linear regression over file-size features. Both use
`compute_metrics` and `write_predictions_csv` from the shared evaluation
module.

### Explainability (stretch goal)

Grad-CAM overlays are supported for ResNet-18 and ResNet-50 checkpoints
only via [scripts/explainability_gradcam.py](../scripts/explainability_gradcam.py).
EfficientNet saliency is not implemented.

### Demo

The Gradio UI ([src/gradio_app.py](../src/gradio_app.py), launched via
[scripts/run_gradio_app.py](../scripts/run_gradio_app.py)) wraps the
`src.run` CLI and can run baselines, training, and evaluation
interactively.

### Stratified analysis

[src/analysis_distribution_audit/stratified_report.py](../src/analysis_distribution_audit/stratified_report.py)
generates per-bucket performance breakdowns from prediction CSVs. Feed it
the final run's predictions to produce report-ready figures.
