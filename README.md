# ADAPT: Annotator Disagreement Assessment from Pigmented-lesion Traits

ADAPT predicts annotator disagreement in skin-lesion segmentation from the image alone.
The current repository includes dataset validation, a reusable PyTorch data-loading stack,
baseline regression models, and a CNN training pipeline.

## Project Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/IQAwDBBvbGpdT52UPKvD1LuQAZXBZ11efwcu8i4n4XwBwKw?e=XwOeBo) | [Slack channel](https://cmpt419spring2026.slack.com/archives/C0AAA2MRJ5A) | [Project report](https://www.overleaf.com/5868788237hghbqbrhgzqr#6317e3) |
|-----------|---------------|-------------------------|

Additional references:

- GitHub project board: [CMPT 419 - Annotator Disagreement Prediction](https://github.com/users/mitchtjb/projects/6)
- Proposal: [CMPT419_Project_Proposal_Annotator_Disagreement_Prediction.md](./CMPT419_Project_Proposal_Annotator_Disagreement_Prediction.md)
- Reference paper: [Image-Dependent-Annotation-Variability.pdf](./Image-Dependent-Annotation-Variability.pdf)

## Repository Layout

```text
repository
├── docs/                         Project workflow and dataset contract docs
├── scripts/                      Validation and setup helpers
├── src/
│   ├── analysis_distribution_audit/   EDA audit script plus checked-in example outputs
│   ├── data_loading/                  Dataset, model, and training pipeline
│   ├── baselines.py                   Baseline predictors and metrics export
│   └── run.py                         Top-level CLI for baseline runs
├── requirements.yml               Conda environment definition
└── README.md
```

## Installation

The tested setup path is Conda.

```bash
git clone git@github.com:sfu-cmpt419/2026_1_project_02.git
cd 2026_1_project_02
conda env create -f requirements.yml
conda activate adapt
```

If you change dependencies later, update the existing environment with:

```bash
conda env update -f requirements.yml --prune
```

All reproducible project commands below use the same top-level entrypoint:

```bash
python3 -m src.run --help
```

That keeps training, evaluation, and baseline runs on one stable CLI instead of
mixing internal module paths.

## Optional Gradio UI

If you want a browser-based front end for the existing workflow, launch the
optional Gradio app:

```bash
python3 scripts/run_gradio_app.py
```

The UI wraps the same project operations already documented below:

- single-image inference from a saved `best_checkpoint.pt`
- dataset validation
- baseline runs
- model training
- hyperparameter search
- evaluation from a run directory or saved prediction CSVs

The CLI remains the reproducible source of truth. The Gradio app is just a
convenience layer on top.

The new inference tab is the end-user entrypoint: upload a dermoscopy image,
choose a trained checkpoint, and the app returns the predicted
`dice_score_mean` (expected annotator agreement) plus the complementary
disagreement risk. This is a model-usage interface, not a diagnostic claim.

## Dataset Layout

Local data is expected under `data/` and should not be committed:

```text
data/
├── images/
└── partitions/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Required partition CSV columns:

- `image`
- `dice_score_mean`
- `num_masks`
- `malignancy`
- `has_more_than_two_annots`
- `is_malignant`
- `dice_range`

The code derives `image_id` from the filename stem and assumes each file lives
under `data/images/`.

See [docs/dataset_manifest.md](./docs/dataset_manifest.md) for the full contract.

## Reproducible Workflow

### 1. Validate the dataset contract

Validate a local dataset layout before running models:

```bash
python3 scripts/validate_dataset_manifest.py --dataset-root data
```

Create a tiny synthetic fixture and verify the data loader without the real dataset:

```bash
python3 scripts/verify_data_loading.py
```

Smoke-test the real dataloaders:

```bash
python3 -m src.data_loading.dataset --dataset-root data
```

### 2. Run baselines

Run baseline models:

```bash
python3 -m src.run baselines --dataset-root data --output-dir artifacts/baselines
```

Verify the baseline workflow on a synthetic fixture:

```bash
python3 scripts/verify_baselines.py
```

### 3. Train a model

Train the ResNet regression pipeline:

```bash
python3 -m src.run train \
  --dataset-root data \
  --backbone resnet50 \
  --epochs 30 \
  --output-dir artifacts/training/resnet50
```

Run hyperparameter search:

```bash
python3 -m src.run search \
  --dataset-root data \
  --n-trials 12 \
  --output-dir artifacts/training/search
```

Verify the training workflow on a synthetic fixture:

```bash
python3 scripts/verify_training_pipeline.py
```

### 4. Re-evaluate saved predictions

Score a completed run directory from the saved `predictions_<split>.csv` files:

```bash
python3 -m src.run evaluate \
  --run-dir artifacts/training/resnet50 \
  --title "ResNet-50 evaluation" \
  --json
```

You can also evaluate one or more prediction CSVs directly:

```bash
python3 -m src.run evaluate \
  --predictions-csv artifacts/baselines/predictions_constant_mean_test.csv \
  --title "Constant baseline test split"
```

Verify the documented CLI workflow end to end on synthetic data:

```bash
python3 scripts/verify_reproducibility_cli.py
```

### 5. Analysis and stretch-goal utilities

Run the target distribution audit:

```bash
python3 src/analysis_distribution_audit/AnalysisAudit.py \
  --partitions-dir data/partitions \
  --output-dir artifacts/analysis_distribution_audit
```

### Explainability (stretch goal, issue #16)

Grad-CAM overlays for **ResNet-18 / ResNet-50** checkpoints only (`best_checkpoint.pt` from training):

```bash
python3 scripts/explainability_gradcam.py \
  --checkpoint artifacts/training/resnet50/best_checkpoint.pt \
  --dataset-root data \
  --split val \
  --num-samples 5 \
  --output-dir artifacts/explainability/gradcam_val \
  --device cpu
```

Smoke test (synthetic data, no GPU required):

```bash
python3 scripts/verify_explainability.py
```

Details: [docs/explainability_stretch_goal.md](./docs/explainability_stretch_goal.md).

Generate stratified report assets from prediction CSVs:

```bash
python3 src/analysis_distribution_audit/stratified_report.py \
  --predictions "artifacts/training/resnet50/predictions_*.csv" \
  --dataset-root data \
  --output-dir artifacts/analysis_stratified_report
```

## Outputs

Current outputs are written to these locations by default. The commands above
either write there automatically or accept `--output-dir` so the location is
explicit and reproducible.

- `artifacts/baselines/`: baseline metrics JSON and per-split prediction CSVs
  The lightweight regression baseline records `annotation_count_or_zero`, using
  `num_masks` when available and falling back to `num_annotations` for older manifests.
- `artifacts/training/<run-name>/`: checkpoint bundle, run config, epoch metrics CSV,
  training history JSON, split prediction CSVs, and summary metrics JSON
- `artifacts/training/search/`: per-trial subdirectories plus `search_results.json`
- `artifacts/analysis_distribution_audit/`: EDA tables, markdown summary, and figures
- `artifacts/explainability/`: Grad-CAM overlays and `examples_manifest.json` (created by you)
- `artifacts/analysis_stratified_report/`: stratified metrics by disagreement bucket,
  predicted-vs-true scatter plots, qualitative examples, and figure notes

## Notes

- Use GitHub issues and the project board as the source of truth for work tracking.
- Keep reusable implementation code in `src/`, human-facing docs in `docs/`, and one-off scripts in `scripts/`.
- Read [docs/contributing.md](./docs/contributing.md) before starting work.
