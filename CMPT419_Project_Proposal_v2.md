# CMPT 419 Project Proposal (Revised)

## 1. Main Goal (max 2 lines)
Build a reproducible deep-learning pipeline for **3D glioma sub-region segmentation** (WT, TC, ET) from multi-modal brain MRI.
Evaluate performance with clinically relevant metrics (Dice, HD95, sensitivity, specificity) and report volumetric error analysis.

## 2. Why We Chose This Project (~3 short bullets)

## 3. Dataset
**Dataset:** RSNA-ASNR-MICCAI BraTS 2021 (Task 1: tumor sub-region segmentation)

- **Samples:** 2,000 total subjects in the benchmark; challenge split reported as **1,251 train / 219 validation / 570 test**.
- **What I will train on:** the publicly available annotated training set (1,251 subjects), with an internal train/val split for local experiments.
- **Annotations / classes:** voxel-wise tumor annotations with labels **NCR=1**, **ED=2**, **ET=4** (background=0); evaluated as **WT, TC, ET** regions.
- **Dimensionality:** 3D volumes (NIfTI), co-registered and skull-stripped by dataset maintainers.
- **Modality:** Multi-parametric MRI with 4 sequences per case: **T1, T1Gd/T1ce, T2, FLAIR**.
- **Anatomy imaged:** brain (glioma cases).
- **URLs:**
  - Challenge overview: https://www.med.upenn.edu/cbica/brats2021/
  - Benchmark paper: https://arxiv.org/abs/2107.02314
  - Official evaluation/data access platform (Task 1): https://www.synapse.org/

## 4. Key References (~5 most important)
1. **The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification** (Baid et al., 2021)  
   https://arxiv.org/abs/2107.02314
2. **The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)** (Menze et al., 2015)  
   https://doi.org/10.1109/TMI.2014.2377694
3. **nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation** (Isensee et al., 2021)  
   https://doi.org/10.1038/s41592-020-01008-z
4. **3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation** (Cicek et al., 2016)  
   https://arxiv.org/abs/1606.06650
5. **MONAI: An open-source framework for deep learning in healthcare imaging** (MONAI Consortium, 2020)  
   https://arxiv.org/abs/2211.02701

## 5. Methods / Techniques and Why (~3 short bullets)
- **3D U-Net baseline (multi-channel input: T1/T1ce/T2/FLAIR):** strong and interpretable baseline for volumetric medical segmentation.
- **Loss + imbalance handling:** Dice + Cross-Entropy (or Dice + Focal) to improve small-region segmentation (especially ET) under class imbalance.
- **Reproducible training + robust evaluation:** fixed seeds, clear split protocol, augmentation (flip/rotation/intensity), and reporting Dice + HD95 + sensitivity/specificity per region.

## 6. Anticipated Results and Presentation (with made-up numbers)
### 6.1 Planned Result Artifacts
- A labeled qualitative panel: MRI slices with **ground truth vs prediction vs error map**.
- A quantitative table with per-region metrics (WT, TC, ET).
- A volumetric analysis table (predicted vs true tumor volume, absolute and percent error).

### 6.2 Mock Quantitative Results (Illustrative Only)
**Table 1. Segmentation quality on internal validation split (made-up example).**

| Region | Dice (higher better) | HD95 mm (lower better) | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| WT | 0.91 | 4.8 | 0.93 | 0.997 |
| TC | 0.86 | 6.7 | 0.85 | 0.998 |
| ET | 0.79 | 8.9 | 0.77 | 0.999 |
| **Mean** | **0.85** | **6.8** | **0.85** | **0.998** |

**Table 2. Volumetric agreement (made-up example).**

| Case ID | True Volume (mm^3) | Pred Volume (mm^3) | Abs Error (mm^3) | Percent Error |
|---|---:|---:|---:|---:|
| Case-014 | 34,500 | 32,900 | 1,600 | 4.6% |
| Case-087 | 12,200 | 13,100 | 900 | 7.4% |
| Case-233 | 58,000 | 54,700 | 3,300 | 5.7% |

### 6.3 Self-Explanatory Figure Sketch (for final report)
**Figure 1. Qualitative segmentation results for BraTS glioma sub-regions.**
- **Columns:** (A) FLAIR slice, (B) T1ce slice, (C) Ground truth mask, (D) Predicted mask, (E) Error map (FP in red, FN in blue).
- **Rows:** three representative patients (small lesion, diffuse lesion, high-enhancement lesion).
- **Caption includes:** case ID, WT/TC/ET Dice, HD95, and volume error for each row.

---

## Scope and Reproducibility Notes (added to strengthen feasibility)
- Training data only includes public annotations; hidden test labels are unavailable.
- Internal split plan: 80/20 split of the 1,251 training subjects with patient-level separation.
- Baseline first, then one ablation (e.g., remove one modality) if time allows.
