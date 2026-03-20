# ADAPT: Annotator Disagreement Assessment from Pigmented-lesion Traits

Predict annotator disagreement in medical image segmentation from the image alone.  
ADAPT estimates expected inter-annotator Dice agreement for skin lesion images before segmentation is performed.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/IQAwDBBvbGpdT52UPKvD1LuQAZXBZ11efwcu8i4n4XwBwKw?e=XwOeBo) | [Slack channel](https://cmpt419spring2026.slack.com/archives/C0AAA2MRJ5A) | [Project report](https://www.overleaf.com/5868788237hghbqbrhgzqr#6317e3) |
|-----------|---------------|-------------------------|

- Timesheet: add the team timesheet link once it is finalized.
- Slack channel: add the private project Slack channel link.
- Project report: add the Overleaf or shared report link.

Additional project references:

- GitHub project board: [CMPT 419 - Annotator Disagreement Prediction](https://github.com/users/mitchtjb/projects/6)
- Proposal: [CMPT419_Project_Proposal_Annotator_Disagreement_Prediction.md](./CMPT419_Project_Proposal_Annotator_Disagreement_Prediction.md)
- Reference paper: [Image-Dependent-Annotation-Variability.pdf](./Image-Dependent-Annotation-Variability.pdf)

## Video/demo/GIF

This section is intentionally pending until the training and evaluation pipeline is implemented.

Planned demo content:

- the project problem and dataset,
- predicted versus true disagreement examples,
- model comparison results,
- qualitative examples of ambiguous versus high-agreement cases.

## Table of Contents
1. [Demo](#demo)
2. [Installation](#installation)
3. [Reproducing this project](#repro)
4. [Guidance](#guide)

<a name="demo"></a>
## 1. Demo

This repository currently contains project planning, the proposal, and setup documentation. Model training and evaluation code are still being implemented.

### What to find where

```bash
repository
├── src                          ## source code and future training/evaluation modules
├── scripts                      ## setup and maintenance scripts
├── docs                         ## planning and workflow documentation
├── README.md                    ## project overview and reproduction guide
├── requirements.yml             ## environment definition (currently placeholder)
├── CMPT419_Project_Proposal_Annotator_Disagreement_Prediction.md
└── Image-Dependent-Annotation-Variability.pdf
```

Current notable files:

- `docs/github_project_plan.md`: issue breakdown, ownership, and task dependencies.
- `docs/contributing.md`: repository workflow and collaboration rules.
- `scripts/setup_github_project.sh`: helper script used to create labels, issues, and the GitHub project.

<a name="installation"></a>
## 2. Installation

The environment file has not been finalized yet, so exact dependency installation is still pending.

Current repository bootstrap:

```bash
git clone git@github.com:sfu-cmpt419/2026_1_project_02.git
cd 2026_1_project_02
```

Planned environment workflow:

```bash
conda env create -f requirements.yml
conda activate adapt
```

Update this section once `requirements.yml` contains the actual tested environment.

<a name="repro"></a>
## 3. Reproducing this project

Full end-to-end reproduction is not available yet because several core pieces are still in progress. Current status:

- dataset manifest and local data layout: available,
- dataloaders and preprocessing: in progress,
- baseline code: available (constant + lightweight regression),
- CNN training code: in progress,
- evaluation scripts and saved metrics for full model runs: in progress.

Planned reproduction workflow:

```bash
git clone git@github.com:sfu-cmpt419/2026_1_project_02.git
cd 2026_1_project_02
conda env create -f requirements.yml
conda activate adapt
python -m src.run
```

Current baseline command:

```bash
python -m src.run baselines --dataset-root data --output-dir artifacts/baselines
```

Baseline outputs:

- `artifacts/baselines/baseline_metrics.json`: split-wise MSE, MAE, RMSE, and Pearson correlation for each baseline.
- `artifacts/baselines/predictions_constant_mean_<split>.csv`: per-image predictions for constant baseline.
- `artifacts/baselines/predictions_linear_filesize_regression_<split>.csv`: per-image predictions for linear regression baseline.

Expected data assumptions from the proposal:

- 2,394 dermoscopic RGB skin lesion images,
- 2 to 5 accepted annotations per image,
- official train/validation/test CSV partitions,
- scalar target `dice_score_mean` in `[0, 1]`.

Data will be stored locally and should not be committed to git.

The local dataset contract is documented in [docs/dataset_manifest.md](./docs/dataset_manifest.md). Validate a local dataset layout with:

```bash
python scripts/validate_dataset_manifest.py --dataset-root data
```

<a name="guide"></a>
## 4. Guidance

- Use [git](https://git-scm.com/book/en/v2)
  - Do not rewrite shared history.
  - Keep commit messages informative and issue-linked where practical.
  - Do not commit datasets, checkpoints, local environments, or generated outputs.
- Use GitHub issues and the project board as the source of truth for work tracking.
- Put reusable implementation code in `src/`, human-facing docs in `docs/`, and one-off automation in `scripts/`.
- Read [docs/contributing.md](./docs/contributing.md) before starting work.
- Update this README whenever installation, reproduction, or directory conventions change.
