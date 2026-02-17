# CMPT 419 Project Proposal (Causal Counterfactual Diffusion for Disease Progression)

## 1. Main Goal (max 2 lines)
Build a conditional generative model that produces **patient-specific counterfactual MRI scans** where disease severity changes while anatomy stays consistent.  
Test whether the model can simulate progression/regression scenarios (for example, larger tumor or treatment response) with clinically coherent outputs.

## 2. Why We Chose This Project (~3 short bullets)

## 3. Dataset
**Primary dataset:** RSNA-ASNR-MICCAI BraTS 2021 (brain glioma MRI)

- **Samples:** 2,000 total subjects in the benchmark; reported split is **1,251 train / 219 validation / 570 test**.
- **Classes / annotations:** voxel-level tumor annotations (labels used to derive WT/TC/ET regions); radiogenomic benchmark metadata available in BraTS challenge context.
- **Dimensionality:** 3D volumes (`.nii.gz`).
- **Modality:** multi-modal MRI with **T1, T1ce, T2, FLAIR** per case.
- **What is imaged:** brain tumors (glioma).
- **How used here:** learn anatomy-related and disease-related latent factors, then condition diffusion generation on edited disease factors.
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
- **Disentangled representation learning:** encode each scan into two latent variables, one primarily for anatomy and one for disease burden/severity, so disease can be intervened on while preserving patient structure.
- **Conditional diffusion generation:** train a diffusion model to reconstruct/generate scans from `(anatomy_code, disease_code)` and then perform interventions such as `do(disease = higher tumor burden)`.
- **Counterfactual control + constraints:** apply losses/regularizers so edited outputs preserve anatomy while changing targeted disease metrics (for example tumor volume or enhancement proportion).

## 6. Anticipated Results and Presentation (with made-up numbers)
### 6.1 Planned Result Artifacts
- Counterfactual progression panels per patient (original scan, regressed disease, progressed disease).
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
**Figure 1. Patient-specific counterfactual MRI editing.**
- **Columns:** (A) original FLAIR/T1ce, (B) generated regression counterfactual, (C) generated progression counterfactual, (D) tumor mask overlays, (E) quantitative deltas (volume, ET ratio).
- **Rows:** three representative patients with different baseline tumor burden.
- **Caption includes:** anatomy preservation score, tumor volume change, and intervention setting.

---

## Scope and Feasibility Notes
- **Primary ambitious track:** 3D latent encoder + conditional diffusion on BraTS.
- **Minimal feasible track (if compute is limited):** 2D slice-based conditional diffusion with tumor-size-guided disease editing.
- **Main baseline:** standard conditional diffusion without disentangled anatomy/disease codes; compare controllability and anatomy preservation.
