# Explainability and saliency (stretch goal)

This document supports [issue #16](https://github.com/sfu-cmpt419/2026_1_project_02/issues/16). Treat all saliency outputs as **qualitative** unless you run a separate quantitative protocol.

## What is implemented

- Script: `scripts/explainability_gradcam.py`
- **Supported checkpoints:** ResNet-18 and ResNet-50 regression models saved by `src.data_loading.train` (`best_checkpoint.pt`).
- **Unsupported backbones:** EfficientNet, ConvNeXt, ViT (different architectures need a different target layer or method). The script exits with a clear error if the backbone is not ResNet.

## Prerequisites

- Conda env from `requirements.yml` (PyTorch + torchvision).
- A trained checkpoint path, e.g. `artifacts/training/resnet50/best_checkpoint.pt`.
- Local dataset layout per `docs/dataset_manifest.md` (images + partition CSVs).

## Reproducible command

From the repository root:

```bash
python scripts/explainability_gradcam.py \
  --checkpoint artifacts/training/resnet50/best_checkpoint.pt \
  --dataset-root data \
  --split val \
  --num-samples 5 \
  --output-dir artifacts/explainability/gradcam_val \
  --device cpu
```

Use `--device cuda` when a GPU is available.

### Optional: specific rows

```bash
python scripts/explainability_gradcam.py \
  --checkpoint artifacts/training/resnet50/best_checkpoint.pt \
  --dataset-root data \
  --split val \
  --indices 0 12 44 \
  --output-dir artifacts/explainability/gradcam_curated \
  --device cpu
```

## Outputs

Under `--output-dir`:

- `gradcam_<image_id>.png` — original image with a heatmap overlay.
- `examples_manifest.json` — checkpoint path, output directory, and per-example records (`image_id`, relative image path, predicted score, PNG filename).

## Automated smoke test

No real dataset required:

```bash
python scripts/verify_explainability.py
```

This trains a one-epoch ResNet-18 on the synthetic fixture, then runs Grad-CAM on one validation image.

## How to interpret results (for the report)

- **Meaningful regions:** heatmaps often highlight lesion borders, hair, or glare; discuss whether that aligns with clinical ambiguity.
- **Failure modes:** uniform or full-image heatmaps, or focus only on corners, often indicate a weak or overfit signal—say so explicitly.
- **Team decision:** include saliency figures only if they strengthen the narrative; otherwise keep them as appendix or omit.

## Limitations

- Grad-CAM approximates which spatial locations influenced the scalar score; it is not a causal explanation.
- Regression heads with global pooling can produce diffuse maps.
- Results are tied to the chosen target layer (`layer4`); other layers would change the visualization.
