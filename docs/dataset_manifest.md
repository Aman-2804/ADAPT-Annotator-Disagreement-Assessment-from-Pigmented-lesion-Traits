# Dataset Manifest and Local Layout

## Purpose

This document defines the local dataset contract for ADAPT. The dataset is not committed to git, so every collaborator should use the same directory layout and split-file schema.

## Expected Local Layout

Store dataset files outside git-tracked source code, under a local `data/` directory:

```text
data/
├── images/
│   ├── <image files>
│   └── ...
└── partitions/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Notes:

- `data/` is ignored by git and is intended for local-only storage.
- `images/` contains the dermoscopic RGB images used as model input.
- `partitions/` contains one CSV per split.
- Image paths in the CSVs should be relative to the dataset root, for example `images/ISIC_0000001.jpg`.

## Split Files

The project expects three split manifests:

- `data/partitions/train.csv`
- `data/partitions/val.csv`
- `data/partitions/test.csv`

Each file should contain one row per image.

## Required Columns

Each split CSV must include these columns:

| Column | Type | Meaning |
|---|---|---|
| `image_id` | string | Stable image identifier, typically the ISIC ID |
| `image_path` | string | Relative path from dataset root to the image file |
| `dice_score_mean` | float | Mean inter-annotator Dice score in `[0, 1]` |

## Optional Columns

These columns are allowed but not required:

| Column | Meaning |
|---|---|
| `num_annotations` | Number of accepted annotations available for the image |
| `lesion_id` | Alternate lesion or case identifier if present in upstream metadata |
| `source_split` | Original split label if exported from another source file |

The training pipeline should not assume optional columns exist.

## CSV Example

```csv
image_id,image_path,dice_score_mean,num_annotations
ISIC_0000001,images/ISIC_0000001.jpg,0.8421,3
ISIC_0000002,images/ISIC_0000002.jpg,0.4178,5
```

## Validation Rules

Before training, validate the local dataset against the following rules:

1. All three split CSV files exist.
2. Each split CSV includes the required columns.
3. No split CSV is empty.
4. Every `image_path` resolves to an existing file under the dataset root.
5. Every `dice_score_mean` parses as a float.
6. Every `dice_score_mean` is within `[0, 1]`.
7. `image_id` values are unique within a split.

## Failure Cases to Watch For

- Missing `train.csv`, `val.csv`, or `test.csv`.
- Absolute image paths instead of relative project-local paths.
- CSV rows that point to files that are not present on disk.
- Blank or malformed `dice_score_mean` values.
- Score values outside `[0, 1]`.
- Duplicate `image_id` entries inside the same split.
- Split files with different column names for the same concept.

## Validation Script

Run the validator from the repository root:

```bash
python scripts/validate_dataset_manifest.py --dataset-root data
```

If your local dataset root is stored somewhere else, pass that directory instead:

```bash
python scripts/validate_dataset_manifest.py --dataset-root /path/to/project-data
```

The script checks the split files, required columns, score format, uniqueness, and file existence.
