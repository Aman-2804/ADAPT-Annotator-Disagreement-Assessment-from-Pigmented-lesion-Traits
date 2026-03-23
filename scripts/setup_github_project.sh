#!/usr/bin/env bash

set -euo pipefail

OWNER="sfu-cmpt419"
REPO="2026_1_project_02"
PROJECT_OWNER="${PROJECT_OWNER:-$OWNER}"
PROJECT_TITLE="CMPT 419 - Annotator Disagreement Prediction"

# Verify these usernames before running if the collaborator roster changes.
MITCH="mitchtjb"
AMAN="Aman-2804"
MATTHEW="matthew-sass"
JAKE="JakeBareng"
BAHADIR="HBahadirZ"

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
TMP_DIR="$(mktemp -d)"
PROJECT_URL=""
PROJECT_NUMBER=""

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

require_cmd gh
require_cmd jq

ensure_label() {
  local name="$1"
  local color="$2"
  local description="$3"

  gh label create "$name" \
    --repo "$OWNER/$REPO" \
    --color "$color" \
    --description "$description" \
    --force >/dev/null
  echo "Ensured label: $name"
}

create_issue() {
  local title="$1"
  local assignee="$2"
  local labels="$3"
  local body_file="$4"

  gh issue create \
    --repo "$OWNER/$REPO" \
    --title "$title" \
    --assignee "$assignee" \
    --label "$labels" \
    --body-file "$body_file"
}

add_issue_to_project() {
  local issue_url="$1"

  if [[ -n "$PROJECT_NUMBER" ]]; then
    gh project item-add "$PROJECT_NUMBER" --owner "$OWNER" --url "$issue_url" >/dev/null
  fi
}

write_body() {
  local path="$1"
  shift
  printf '%s\n' "$*" >"$path"
}

echo "Creating labels..."
ensure_label "area:setup" "1f6feb" "Repository setup and engineering workflow"
ensure_label "area:data" "0e8a16" "Dataset access, manifests, and loaders"
ensure_label "area:modeling" "5319e7" "Model training and baseline development"
ensure_label "area:evaluation" "d4c5f9" "Metrics, comparison, and error analysis"
ensure_label "area:analysis" "fbca04" "EDA, plots, and interpretation"
ensure_label "area:docs" "0075ca" "README and reproducibility documentation"
ensure_label "area:report" "c2e0c6" "Paper/report and final write-up work"
ensure_label "area:demo" "f9d0c4" "Slides, demo, and presentation assets"
ensure_label "priority:high" "b60205" "High-priority work item"
ensure_label "priority:medium" "d93f0b" "Medium-priority work item"
ensure_label "type:task" "ededed" "Standard execution task"
ensure_label "type:integration" "bfdadc" "Cross-cutting integration or release task"

echo "Creating project..."
if gh project list --owner "$PROJECT_OWNER" --format json | jq -e --arg title "$PROJECT_TITLE" '.projects[] | select(.title == $title)' >/dev/null; then
  PROJECT_NUMBER="$(gh project list --owner "$PROJECT_OWNER" --format json | jq -r --arg title "$PROJECT_TITLE" '.projects[] | select(.title == $title) | .number' | head -n1)"
  PROJECT_URL="$(gh project list --owner "$PROJECT_OWNER" --format json | jq -r --arg title "$PROJECT_TITLE" '.projects[] | select(.title == $title) | .url' | head -n1)"
  echo "Project exists: $PROJECT_URL"
else
  PROJECT_NUMBER="$(gh project create --owner "$PROJECT_OWNER" --title "$PROJECT_TITLE" --format json | jq -r '.number')"
  PROJECT_URL="$(gh project list --owner "$PROJECT_OWNER" --format json | jq -r --arg title "$PROJECT_TITLE" '.projects[] | select(.title == $title) | .url' | head -n1)"
  echo "Created project: $PROJECT_URL"
fi

echo "Preparing issue bodies..."

write_body "$TMP_DIR/01.md" "# Summary
Convert the template repository into a project-ready workspace with clear standards, file structure, and onboarding guidance.

## Deliverables
- Replace template placeholders in top-level project docs.
- Define a stable repository structure for source, experiments, docs, and generated outputs.
- Add or update `.gitignore` rules for notebooks, checkpoints, caches, and local datasets.
- Document contribution expectations and branching/PR usage.

## Acceptance Criteria
- No visible template filler remains in the primary project docs.
- Teammates can understand where code, docs, and outputs belong.
- Repository hygiene rules are captured in writing.

## Notes
This should be treated as a blocking setup task for the rest of the team."

write_body "$TMP_DIR/02.md" "# Summary
Document how the ISIC dataset and split CSVs should be organized locally and create a reproducible partition manifest plan.

## Deliverables
- Expected directory layout for images and partition files.
- Notes on the required columns for train/validation/test CSV files.
- Validation checks for missing images, bad paths, or missing targets.
- Setup notes that can be folded into the README later.

## Acceptance Criteria
- A new teammate can place the dataset correctly without guessing.
- The target column (`dice_score_mean`) and split usage are explicitly documented.
- Known data failure cases are listed."

write_body "$TMP_DIR/03.md" "# Summary
Implement the reusable data loading layer for image regression.

## Deliverables
- PyTorch dataset class for image plus scalar target loading.
- Configurable transforms for train, validation, and test.
- Dataloader helpers that expose consistent batch interfaces.
- A smoke test or lightweight verification that a batch can be loaded successfully.

## Acceptance Criteria
- Batches load successfully from the documented dataset layout.
- Targets have the expected value range and tensor type.
- Image resizing and augmentation behavior are configurable."

write_body "$TMP_DIR/04.md" "# Summary
Run exploratory data analysis to understand the score distribution and identify data risks before model training.

## Deliverables
- Global summary statistics for `dice_score_mean`.
- Split-wise histograms or density plots.
- Notes on outliers, imbalance, and any suspicious records.
- Saved figure outputs for later report use.

## Acceptance Criteria
- The team has a written short-form EDA summary.
- Figures are saved in a reusable location.
- Data quality concerns are clearly documented."

write_body "$TMP_DIR/05.md" "# Summary
Establish simple baselines so learned models can be judged against non-trivial references.

## Deliverables
- Constant-mean predictor.
- At least one lightweight regression baseline.
- Baseline MSE, MAE, and any secondary metrics used later in the report.

## Acceptance Criteria
- Baseline metrics are reproducible.
- The model comparison table can include baseline numbers.
- Results are stored in a consistent format that later evaluation code can consume."

write_body "$TMP_DIR/06.md" "# Summary
Build the primary ResNet-based training pipeline for disagreement prediction.

## Deliverables
- Configurable training script.
- Pretrained ResNet backbone adapted for scalar regression.
- Bounded output strategy appropriate for targets in [0, 1].
- Checkpointing and training log outputs.

## Acceptance Criteria
- Training runs end-to-end on the expected split definitions.
- Validation metrics are recorded automatically.
- Model artifacts can be reused by the evaluation pipeline."

write_body "$TMP_DIR/07.md" "# Summary
Train and compare one or more EfficientNet variants against the ResNet pipeline.

## Deliverables
- EfficientNet configuration integrated into the training flow.
- Run notes for selected backbone variants.
- Validation/test metrics collected in the same format as other models.

## Acceptance Criteria
- At least one EfficientNet model is trained and evaluated.
- Tuning decisions are documented.
- Results are ready for a side-by-side backbone comparison."

write_body "$TMP_DIR/08.md" "# Summary
Standardize the evaluation layer so every baseline and model is scored the same way.

## Deliverables
- Shared evaluation utility for MSE, MAE, and correlation metrics.
- Prediction export format with image identifiers, true score, and predicted score.
- Summary outputs for validation and test evaluation.

## Acceptance Criteria
- All models use the same evaluation code path.
- Metric definitions match what the report will present.
- Exported predictions support downstream plotting and error analysis."

write_body "$TMP_DIR/09.md" "# Summary
Produce the stratified analysis and core figures for the final write-up.

## Deliverables
- Performance breakdown across disagreement ranges.
- Predicted-vs-true scatter plots.
- Selected low/medium/high agreement qualitative examples.
- Figure captions or notes sufficient for report integration.

## Acceptance Criteria
- Figures are publication-ready or reproducibly generated.
- The analysis matches the proposal’s evaluation story.
- Assets are usable in both the report and the demo."

write_body "$TMP_DIR/10.md" "# Summary
Investigate model explainability using Grad-CAM or a comparable saliency method as a stretch goal.

## Deliverables
- Visualization workflow for at least one trained model.
- A small curated set of saliency examples.
- Notes on whether the highlighted regions appear meaningful.

## Acceptance Criteria
- The workflow runs reproducibly on saved checkpoints.
- Outputs are documented as stretch-goal material.
- The team can decide whether the results are strong enough to include."

write_body "$TMP_DIR/11.md" "# Summary
Make the project runnable from documented commands and reproducible for a teammate or TA.

## Deliverables
- Stable command-line entrypoints for training and evaluation.
- Environment setup instructions.
- Clear description of where outputs, logs, and checkpoints are written.

## Acceptance Criteria
- The README can point to real commands rather than placeholders.
- Another teammate can follow the workflow without reverse-engineering scripts.
- Artifact locations are explicitly documented."

write_body "$TMP_DIR/12.md" "# Summary
Rewrite the README from the course template into project-specific documentation.

## Deliverables
- Final project title and acronym.
- Concise project summary.
- Installation, reproduction, and file structure sections.
- Updated links for report/demo/timesheet where available.

## Acceptance Criteria
- No template filler remains in the README.
- Instructions match the actual code and directory layout.
- A reader can understand the project from the README alone."

write_body "$TMP_DIR/13.md" "# Summary
Create the final report skeleton early so experiments and visuals can be slotted in incrementally.

## Deliverables
- Report section outline.
- Ownership mapping for authorship across collaborators.
- Table/figure placeholders.
- Seed bibliography aligned with the proposal references.

## Acceptance Criteria
- Every required major section exists.
- Responsibilities are documented.
- Experimental outputs map cleanly into the report structure."

write_body "$TMP_DIR/14.md" "# Summary
Prepare the project demo and presentation story for the final showcase.

## Deliverables
- Demo storyboard or recording outline.
- Slide structure or presentation flow.
- Selected figures, model outputs, and talking points.

## Acceptance Criteria
- Demo assets are consistent with final reported metrics.
- The story clearly explains the problem, method, and results.
- Materials are ready before the submission deadline."

write_body "$TMP_DIR/15.md" "# Summary
Handle final cross-cutting integration, comparison, and submission readiness checks.

## Deliverables
- Final model comparison table.
- Submission checklist covering code, report, demo, and repository state.
- Summary of unresolved risks or caveats.
- Final integration notes tying together the project outputs.

## Acceptance Criteria
- The team has a single source of truth for final results.
- Required deliverables are explicitly checked off.
- The repository is in a submission-ready state."

echo "Creating issues..."
ISSUE_URLS=()

ISSUE_URLS+=("$(create_issue "Repository bootstrap and project standards" "$MITCH" "area:setup,priority:high,type:task" "$TMP_DIR/01.md")")
ISSUE_URLS+=("$(create_issue "Dataset access and partition manifest" "$AMAN" "area:data,priority:high,type:task" "$TMP_DIR/02.md")")
ISSUE_URLS+=("$(create_issue "Data loading and preprocessing pipeline" "$MATTHEW" "area:data,priority:high,type:task" "$TMP_DIR/03.md")")
ISSUE_URLS+=("$(create_issue "Exploratory data analysis and target distribution audit" "$JAKE" "area:analysis,priority:medium,type:task" "$TMP_DIR/04.md")")
ISSUE_URLS+=("$(create_issue "Constant baseline and lightweight regression baselines" "$BAHADIR" "area:modeling,priority:high,type:task" "$TMP_DIR/05.md")")
ISSUE_URLS+=("$(create_issue "ResNet training pipeline" "$MITCH" "area:modeling,priority:high,type:task" "$TMP_DIR/06.md")")
ISSUE_URLS+=("$(create_issue "EfficientNet training and tuning" "$AMAN" "area:modeling,priority:high,type:task" "$TMP_DIR/07.md")")
ISSUE_URLS+=("$(create_issue "Core evaluation metrics and prediction logging" "$MATTHEW" "area:evaluation,priority:high,type:task" "$TMP_DIR/08.md")")
ISSUE_URLS+=("$(create_issue "Stratified disagreement analysis and report figures" "$JAKE" "area:analysis,area:evaluation,priority:medium,type:task" "$TMP_DIR/09.md")")
ISSUE_URLS+=("$(create_issue "Explainability and saliency investigation" "$BAHADIR" "area:analysis,priority:medium,type:task" "$TMP_DIR/10.md")")
ISSUE_URLS+=("$(create_issue "Reproducibility workflow and command-line entrypoints" "$MITCH" "area:setup,area:docs,priority:high,type:task" "$TMP_DIR/11.md")")
ISSUE_URLS+=("$(create_issue "README rewrite and repository documentation" "$MATTHEW" "area:docs,priority:medium,type:task" "$TMP_DIR/12.md")")
ISSUE_URLS+=("$(create_issue "Final report skeleton and writing ownership" "$JAKE" "area:report,priority:medium,type:task" "$TMP_DIR/13.md")")
ISSUE_URLS+=("$(create_issue "Demo, presentation assets, and final showcase" "$AMAN" "area:demo,area:report,priority:medium,type:task" "$TMP_DIR/14.md")")
ISSUE_URLS+=("$(create_issue "Final integration, ablation summary, and release checklist" "$BAHADIR" "area:evaluation,area:docs,priority:high,type:integration" "$TMP_DIR/15.md")")

echo "Adding issues to project..."
for issue_url in "${ISSUE_URLS[@]}"; do
  add_issue_to_project "$issue_url"
  echo "$issue_url"
done

echo "Done."
echo "Project URL: $PROJECT_URL"
