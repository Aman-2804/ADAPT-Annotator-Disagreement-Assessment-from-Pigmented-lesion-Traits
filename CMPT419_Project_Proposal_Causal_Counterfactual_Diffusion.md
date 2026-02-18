# CMPT 419 Project Proposal (Causal Counterfactual Diffusion for Disease Progression)

## 1. Main Goal (max 2 lines)
Build a **2D slice-based conditional diffusion model** that produces patient-specific counterfactual brain MRI slices where disease severity changes while anatomy stays consistent.  
Test whether 2D counterfactual editing can produce controllable and clinically coherent progression/regression scenarios.

## 2. Why We Chose This Project (~3 short bullets)
- We wanted an ambitious project with a tangible outcome. Creating a diffusion model lets us see our work in action.
- The BraTS dataset is readily availble and accessible to us for training. Using this dataset allows for less friction in the completion of our project.
- It provides a unique opportunity at the intersection of generation and interpretation of medical data. It is cool to see there is real world implications for image generation instead of just being a party trick.

## 3. Dataset
**Primary dataset:** RSNA-ASNR-MICCAI BraTS 2021 (brain glioma MRI)

- **Samples:** 2,000 total subjects in the benchmark; reported split is **1,251 train / 219 validation / 570 test**.
- **Classes / annotations:** voxel-level tumor annotations (labels used to derive WT/TC/ET regions); radiogenomic benchmark metadata available in BraTS challenge context.
- **Dimensionality:** source data are 3D volumes (`.nii.gz`), but our model input/output will be **2D axial slices** (slice-based training).
- **Modality:** multi-modal MRI with **T1, T1ce, T2, FLAIR** per case.
- **What is imaged:** brain tumors (glioma).
- **How used here:** convert each 3D case into curated 2D slices; learn anatomy-related and disease-related factors, then condition diffusion generation on edited disease factors per slice.
- **URL(s):**
  - Challenge page: https://www.med.upenn.edu/cbica/brats2021/
  - Benchmark paper: https://arxiv.org/abs/2107.02314
  - Data/evaluation platform: https://www.synapse.org/

## 4. Key References (~5 most important)
1. **The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification** (Baid et al., 2021)  
   https://arxiv.org/abs/2107.02314
2. **Denoising Diffusion Probabilistic Models** (Ho et al., 2020)  
   https://arxiv.org/abs/2006.11239
3. **Diffusion Models Beat GANs on Image Synthesis** (Dhariwal and Nichol, 2021)  
   https://arxiv.org/abs/2105.05233
4. **3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation** (Cicek et al., 2016)  
   https://arxiv.org/abs/1606.06650
5. **A Survey on Causal Representation Learning** (Scholkopf et al., 2021)  
   https://arxiv.org/abs/2102.11107

## 5. Methods / Techniques and Why (~3 short bullets)
- **2D conditional diffusion (main model):** train a U-Net diffusion model on axial slices conditioned on disease attributes (for example WT/ET burden bins) because 2D training is feasible with course-level compute.
- **Disentangled conditioning:** represent anatomy context and disease severity separately so we can edit disease-related factors while preserving patient-specific structure in each slice.
- **Counterfactual control + constraints:** apply anatomy-preservation and lesion-control losses so edited outputs shift targeted disease metrics while limiting off-target anatomical changes.

## 6. Anticipated Results and Presentation (with made-up numbers)
### 6.1 Planned Result Artifacts
- 2D counterfactual slice panels per patient (original slice, regressed disease, progressed disease).
- Quantitative table for realism and controllability.
- Anatomy-preservation vs disease-change tradeoff plot.

### 6.2 Mock Quantitative Results (Illustrative Only)
**Table 1. Counterfactual generation quality (made-up example).**

| Metric | Target behavior | Value (example) |
|---|---|---:|
| Medical FID (lower better) | realistic scans | 21.4 |
| Anatomy Dice (original vs counterfactual non-tumor region) | remain high | 0.94 |
| Tumor volume control error | remain low | 8.7% |
| ET/WT ratio control correlation | remain high | 0.82 |

**Table 2. Intervention validity (made-up example).**

| Intervention | Expected change | Observed (example) |
|---|---|---:|
| `do(disease=larger)` | tumor volume increases | +34% mean |
| `do(disease=smaller)` | tumor volume decreases | -29% mean |
| `do(disease=minimal)` | near-absence of lesion | 76% cases near-zero ET |

### 6.3 Self-Explanatory Figure Sketch
**Figure 1. Patient-specific 2D counterfactual MRI editing.**
- **Columns:** (A) original FLAIR/T1ce slice, (B) generated regression counterfactual slice, (C) generated progression counterfactual slice, (D) tumor mask overlays, (E) quantitative deltas (area, ET ratio).
- **Rows:** representative slices from three patients with different baseline tumor burden.
- **Caption includes:** anatomy preservation score, lesion area change, and intervention setting.

---

## Scope and Feasibility Notes
- **Committed scope for this course project:** 2D slice-based conditional diffusion on BraTS-derived axial slices.
- **Main baseline:** standard 2D conditional diffusion without disentangled anatomy/disease codes; compare controllability and anatomy preservation.
- **Stretch goal (only if time/compute allows):** lightweight 2.5D context conditioning (neighboring slices).

## Limitations (Explicit)
- **No longitudinal ground truth per patient:** BraTS 2021 provides one scan per subject, so we cannot validate true future progression/regression trajectories.
- **Counterfactual, not forecasting:** outputs represent structural what-if edits under modeling assumptions, not clinically validated predictions of actual patient outcomes.
- **2D modeling tradeoff:** slice-based training is feasible but may miss full 3D spatial consistency across adjacent slices.
- **Domain limitation:** results are specific to glioma MRI data and may not generalize to other diseases, scanners, or institutions without additional adaptation.
