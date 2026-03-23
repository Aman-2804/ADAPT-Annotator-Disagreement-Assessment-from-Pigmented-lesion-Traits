# GitHub Project Plan

## Objective

Translate the current proposal for "Predicting Annotator Disagreement in Medical Image Segmentation" into a GitHub-native execution plan with:

- a documented project board,
- clearly scoped issues,
- explicit ownership across all 5 collaborators,
- dependencies and acceptance criteria for each task,
- coverage for implementation, evaluation, reporting, and delivery.

## Assumed Collaborators

These assignments are based on contributor identities visible in local git history and should be verified before running the automation:

| Person | Assumed GitHub login |
|---|---|
| Mitch Brown | `mitchtjb` |
| Aman | `Aman-2804` |
| Huseyin Bahadir Zunluoglu | `HBahadirZ` |
| Jake Bareng | `JakeBareng` |
| Matthew Sass | `matthew-sass` |

## Proposed GitHub Project

- **Name:** `CMPT 419 - Annotator Disagreement Prediction`
- **Scope:** repository project for `sfu-cmpt419/2026_1_project_02`
- **Suggested views:**
  - `Backlog`
  - `In Progress`
  - `Blocked`
  - `Review`
  - `Done`

## Label Set

- `area:setup`
- `area:data`
- `area:modeling`
- `area:evaluation`
- `area:analysis`
- `area:docs`
- `area:report`
- `area:demo`
- `priority:high`
- `priority:medium`
- `type:task`
- `type:integration`

## Issue Breakdown

### 1. Repository bootstrap and project standards

- **Owner:** `mitchtjb`
- **Labels:** `area:setup`, `type:task`, `priority:high`
- **Goal:** convert the template repository into a project-ready codebase with consistent structure, ignored artifacts, and contribution rules.
- **Deliverables:**
  - production-ready repository structure,
  - updated `.gitignore`,
  - contribution workflow notes,
  - cleaned README placeholders.
- **Acceptance criteria:**
  - template placeholder text is removed or replaced,
  - source/data/docs structure is documented,
  - teammates can start work without guessing file locations.

### 2. Dataset access and partition manifest

- **Owner:** `Aman-2804`
- **Labels:** `area:data`, `type:task`, `priority:high`
- **Goal:** document the expected dataset layout and create a reproducible manifest for train, validation, and test splits.
- **Deliverables:**
  - dataset directory convention,
  - manifest description,
  - notes on required CSV columns and image paths,
  - validation checks for missing files.
- **Acceptance criteria:**
  - another teammate can place the dataset locally and understand expected inputs,
  - split files and target column usage are documented,
  - failure cases are listed.

### 3. Data loading and preprocessing pipeline

- **Owner:** `matthew-sass`
- **Labels:** `area:data`, `type:task`, `priority:high`
- **Goal:** implement a reusable PyTorch dataset and dataloader pipeline for images and scalar agreement targets.
- **Deliverables:**
  - dataset class,
  - transform pipeline,
  - train/val/test dataloader helpers,
  - basic unit or smoke validation.
- **Acceptance criteria:**
  - batches load end-to-end without manual intervention,
  - targets are normalized and typed correctly,
  - image size and augmentations are configurable.

### 4. Exploratory data analysis and target distribution audit

- **Owner:** `JakeBareng`
- **Labels:** `area:analysis`, `type:task`, `priority:medium`
- **Goal:** characterize the dataset before modeling and verify the distribution of `dice_score_mean`.
- **Deliverables:**
  - summary statistics,
  - split-wise target histograms,
  - notes on class/score imbalance and edge cases.
- **Acceptance criteria:**
  - the team has a short written EDA summary,
  - plots are saved for the report,
  - any data quality risks are captured as follow-up notes.

### 5. Constant baseline and lightweight regression baselines

- **Owner:** `HBahadirZ`
- **Labels:** `area:modeling`, `type:task`, `priority:high`
- **Goal:** establish naive baselines so pretrained CNN results can be evaluated against something meaningful.
- **Deliverables:**
  - constant-mean predictor,
  - at least one simple image baseline or shallow regressor,
  - baseline metrics on validation/test splits.
- **Acceptance criteria:**
  - baseline MAE/MSE are recorded,
  - comparison is reproducible,
  - downstream model reports include baseline reference numbers.

### 6. ResNet training pipeline

- **Owner:** `mitchtjb`
- **Labels:** `area:modeling`, `type:task`, `priority:high`
- **Goal:** implement and train a pretrained ResNet-based regression model for disagreement prediction.
- **Deliverables:**
  - configurable training script,
  - regression head with bounded output,
  - checkpointing and logging,
  - reproducible hyperparameter defaults.
- **Acceptance criteria:**
  - model trains on the expected split definitions,
  - validation metrics are persisted,
  - outputs can be compared directly with the baselines.

### 7. EfficientNet training and tuning

- **Owner:** `Aman-2804`
- **Labels:** `area:modeling`, `type:task`, `priority:high`
- **Goal:** train EfficientNet variants and compare them against the ResNet pipeline.
- **Deliverables:**
  - EfficientNet model configuration,
  - training/evaluation run notes,
  - backbone comparison table inputs.
- **Acceptance criteria:**
  - at least one EfficientNet variant is trained and evaluated,
  - results are captured in a consistent format,
  - tuning decisions are documented.

### 8. Core evaluation metrics and prediction logging

- **Owner:** `matthew-sass`
- **Labels:** `area:evaluation`, `type:task`, `priority:high`
- **Goal:** standardize how the project computes MSE, MAE, and correlation metrics and stores per-image predictions.
- **Deliverables:**
  - evaluation utility module,
  - prediction export format,
  - metric summary output for validation and test.
- **Acceptance criteria:**
  - every model can be evaluated with the same code path,
  - metrics match the report definitions,
  - exported predictions support downstream plotting.

### 9. Stratified disagreement analysis and report figures

- **Owner:** `JakeBareng`
- **Labels:** `area:analysis`, `area:evaluation`, `type:task`, `priority:medium`
- **Goal:** analyze performance across disagreement ranges and produce publication-ready plots.
- **Deliverables:**
  - bin-wise error tables,
  - predicted-vs-true scatter plots,
  - selected qualitative examples for low/medium/high agreement.
- **Acceptance criteria:**
  - figure assets are versioned or reproducibly generated,
  - analysis aligns with the proposal’s planned presentation,
  - plots are ready for the final report and demo.

### 10. Explainability and saliency investigation

- **Owner:** `HBahadirZ`
- **Labels:** `area:analysis`, `type:task`, `priority:medium`
- **Goal:** implement the stretch goal to inspect which image regions drive disagreement predictions.
- **Deliverables:**
  - Grad-CAM or comparable saliency workflow,
  - a small curated figure set,
  - notes on whether the explanations are credible.
- **Acceptance criteria:**
  - at least one trained model supports visualization,
  - results are documented as optional/stretch output,
  - the team can decide whether to include this in the final report.

### 11. Reproducibility workflow and command-line entrypoints

- **Owner:** `mitchtjb`
- **Labels:** `area:setup`, `area:docs`, `type:task`, `priority:high`
- **Goal:** ensure the project can be installed, trained, and evaluated from documented commands.
- **Deliverables:**
  - runnable entrypoints,
  - environment instructions,
  - reproduction commands for major experiments.
- **Acceptance criteria:**
  - README commands reflect the actual code,
  - a new teammate can run the pipeline with minimal setup ambiguity,
  - outputs and artifact locations are documented.

### 12. README rewrite and repository documentation

- **Owner:** `matthew-sass`
- **Labels:** `area:docs`, `type:task`, `priority:medium`
- **Goal:** replace the template README with project-specific usage, structure, and reproduction guidance.
- **Deliverables:**
  - updated title/acronym,
  - project summary,
  - installation section,
  - reproduction and file map sections.
- **Acceptance criteria:**
  - template wording is fully removed,
  - the README matches the final code layout,
  - course deliverable links are filled in where available.

### 13. Final report skeleton and writing ownership

- **Owner:** `JakeBareng`
- **Labels:** `area:report`, `type:task`, `priority:medium`
- **Goal:** create and maintain the report structure so experiments can be dropped into the final paper without last-minute rewriting.
- **Deliverables:**
  - report outline,
  - section ownership plan,
  - results/table placeholders,
  - bibliography seed list.
- **Acceptance criteria:**
  - all major report sections exist,
  - each collaborator knows what they contribute,
  - experiments map cleanly into the report.

### 14. Demo, presentation assets, and final showcase

- **Owner:** `Aman-2804`
- **Labels:** `area:demo`, `area:report`, `type:task`, `priority:medium`
- **Goal:** prepare the visual story for the final video/demo/presentation.
- **Deliverables:**
  - demo storyboard,
  - slide or recording outline,
  - selected model outputs and figures.
- **Acceptance criteria:**
  - demo content is consistent with the final metrics,
  - there is a clear story from problem to result,
  - assets are ready before the final deadline.

### 15. Final integration, ablation summary, and release checklist

- **Owner:** `HBahadirZ`
- **Labels:** `area:evaluation`, `area:docs`, `type:integration`, `priority:high`
- **Goal:** merge the best-performing pieces into a final project state and verify nothing is missing before submission.
- **Deliverables:**
  - final comparison table,
  - submission checklist,
  - unresolved-risk summary,
  - final integration notes.
- **Acceptance criteria:**
  - model comparisons are consolidated,
  - required deliverables are checked off,
  - the repository is in a submission-ready state.

## Dependency Guidance

- Issue 1 should happen first.
- Issue 2 blocks Issues 3 and 4.
- Issue 3 blocks Issues 5, 6, and 7.
- Issue 5 should finish before final model comparison claims are made.
- Issues 6 and 7 block Issues 8, 9, 10, and 15.
- Issue 8 feeds Issue 9 and Issue 15.
- Issues 9, 10, 12, 13, and 14 all depend on at least one trained model and stable evaluation outputs.
- Issue 11 should be completed before the README and final submission polish.

## Workload Balance

Each collaborator receives 3 issues:

| Collaborator | Assigned issues |
|---|---|
| `mitchtjb` | 1, 6, 11 |
| `Aman-2804` | 2, 7, 14 |
| `matthew-sass` | 3, 8, 12 |
| `JakeBareng` | 4, 9, 13 |
| `HBahadirZ` | 5, 10, 15 |

## Execution Notes

- Use the issue bodies as the source of truth for scope and acceptance criteria.
- Keep project status on the GitHub board aligned with actual progress.
- When a task expands materially, create a child follow-up issue rather than silently widening scope.
- Link PRs to issues so the project board updates automatically.
