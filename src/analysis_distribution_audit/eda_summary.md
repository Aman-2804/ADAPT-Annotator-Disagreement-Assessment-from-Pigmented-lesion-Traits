# EDA Summary: Target Distribution Audit

Target column: `dice_score_mean`

## Global Summary Statistics

```
               value
count    2394.000000
missing     0.000000
mean        0.792412
median      0.860132
std         0.202684
min         0.000000
q25         0.754227
q50         0.860132
q75         0.923555
max         0.995012
```

## Split-wise Summary Statistics

```
        count  missing      mean    median       std  min       q25       q50       q75       max
split                                                                                            
test    479.0      0.0  0.797592  0.864066  0.197414  0.0  0.755577  0.864066  0.927938  0.991436
train  1675.0      0.0  0.791267  0.857143  0.205336  0.0  0.751689  0.857143  0.923087  0.995012
val     240.0      0.0  0.790063  0.861277  0.194921  0.0  0.759732  0.861277  0.912125  0.991217
```

## Outliers
- train: outlier bounds [0.4946, 1.1802], outlier count=163.
- val: outlier bounds [0.5311, 1.1407], outlier count=26.
- test: outlier bounds [0.4970, 1.1865], outlier count=46.
- all: outlier bounds [0.5002, 1.1775], outlier count=236.

## Imbalance Notes

Percent share in low/medium/high target buckets per split:

```
dice_score_mean  low (<0.5)  medium (0.5-0.8)  high (>0.8)
split                                                     
test                   9.81             24.01        66.18
train                  9.85             24.06        66.09
val                   10.00             24.17        65.83
```

## Data Quality Findings

- No missing values found in dice_score_mean.
- No target values outside expected [0, 1] range.
- No duplicate full rows detected across all splits.
- Duplicate image IDs across all rows: 0; shared across multiple splits: 0.

## Saved Figures

- `src\analysis_distribution_audit\figures\dice_score_histograms_by_split.png`
- `src\analysis_distribution_audit\figures\dice_score_density_comparison.png`
