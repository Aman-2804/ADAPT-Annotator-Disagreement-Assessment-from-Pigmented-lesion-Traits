# Submission Checklist

Pre-submission verification for the ADAPT project.
Check each item before final delivery; mark with `[x]` when confirmed.

---

## Code

- [ ] `requirements.yml` installs cleanly (`conda env create -f requirements.yml`)
- [ ] `scripts/verify_reproducibility_cli.py` passes end-to-end
- [ ] `scripts/verify_baselines.py` passes
- [ ] `scripts/verify_training_pipeline.py` passes
- [ ] `scripts/verify_data_loading.py` passes
- [ ] `scripts/verify_explainability.py` passes
- [ ] No secrets, credentials, or API keys committed
- [ ] `.gitignore` excludes `data/`, `artifacts/`, editor configs, and virtual environments
- [ ] All imports resolve; no broken module references

## Artifacts

- [ ] Final training runs are complete (each run directory contains `metrics_summary.json`)
- [ ] `artifacts/comparison_table.csv` generated via `scripts/compare_backbones.py`
- [ ] Comparison table matches the values in `docs/final_results.md`
- [ ] Baseline metrics (`artifacts/baselines/baseline_metrics.json`) match values cited in report

## Report

- [ ] Overleaf report figures and tables match frozen metrics in `docs/final_results.md`
- [ ] All figures are generated from final artifact directories
- [ ] Bibliography is aligned with proposal references
- [ ] Every required section has content (not just placeholders)

## Demo

- [ ] Gradio app launches via `python scripts/run_gradio_app.py`
- [ ] Demo checkpoint path is documented in the README
- [ ] Demo predictions match the final results table

## Repository

- [ ] README accurately describes the directory layout and CLI commands
- [ ] No course-template filler text remains in the README
- [ ] All closed issues have corresponding merged PRs
- [ ] Open issues (#18, #19, #20, #21) are resolved or have documented status

---

## Risks and Caveats

The following items are known limitations or assumptions that reviewers should be aware of.

- **Dataset not in repo.** The ISIC image dataset and partition CSVs are gitignored.
  Reviewers must obtain the data separately and place it under `data/` following
  the layout in `docs/dataset_manifest.md`.

- **CPU-only training.** All training runs documented here were performed on CPU
  (no CUDA device available). Training is slow but results are deterministic for
  the fixed seed. Timing figures in epoch logs reflect CPU wall-clock time.

- **Annotation noise and class imbalance.** The ISIC dataset has imbalanced
  malignancy labels and variable annotator counts. The target (`dice_score_mean`)
  has bounded variance in [0, 1], which limits achievable Pearson r on low-
  disagreement subsets.

- **Grad-CAM limited to ResNet backbones.** The explainability script
  (`scripts/explainability_gradcam.py`) only supports ResNet-18 and ResNet-50
  checkpoints. EfficientNet saliency maps are not implemented.

- **EfficientNet resolution as tuning choice.** EfficientNet-B2 was evaluated at
  288 px (matching torchvision pretrained transforms) rather than the standard
  224 px. This is treated as an ablation variable, not an architecture change.

- **Regression target choice.** Using `dice_score_mean` as the regression target
  means the model predicts average inter-annotator agreement. Pearson r is
  sensitive to the bounded range and near-ceiling distribution of this target.

- **Hardware variance.** Despite a fixed seed (`--seed 7`), floating-point
  non-determinism across hardware (CPU vs GPU, different GPU architectures)
  may produce slightly different checkpoints and metrics.
