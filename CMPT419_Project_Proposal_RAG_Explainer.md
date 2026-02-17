# CMPT 419 Project Proposal (Retrieval-Guided Multimodal Radiology Explainer)

## 1. Main Goal (max 2 lines)
Build a case-based medical image diagnosis assistant that predicts a condition from an input image and explains the decision using retrieved similar annotated cases.  
Evaluate whether retrieval-grounded explanations improve trustworthiness while maintaining strong classification performance.

## 2. Why I Chose This Project (~3 short bullets)
- I want a project that combines biomedical imaging with practical explainability, not only raw prediction accuracy.
- I am interested in modern multimodal AI systems (embeddings, vector search, LLM/VLM prompting) and want to implement an end-to-end pipeline.
- This approach mirrors clinical reasoning (compare with prior similar cases), so it has strong applied motivation and research value.

## 3. Dataset
**Primary dataset:** HAM10000 (dermoscopic skin lesion images)

- **Samples:** 10,015 dermatoscopic images.
- **Classes / annotations:** 7 lesion categories (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) with diagnosis labels.
- **Dimensionality:** 2D color images.
- **Modality:** Dermoscopy (skin lesion photography with magnification/polarization).
- **What is imaged:** pigmented skin lesions.
- **How used in this project:** labeled images are embedded and stored in a vector index with diagnosis labels and metadata; top-k similar cases are retrieved to ground model explanations.
- **URL(s):**
  - Dataset paper page: https://www.nature.com/articles/sdata2018161
  - Kaggle mirror (commonly used access point): https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

## 4. Key References (~5 most important)
1. **The HAM10000 dataset: A large collection of multi-source dermatoscopic images of common pigmented skin lesions** (Tschandl et al., 2018)  
   https://www.nature.com/articles/sdata2018161
2. **Learning Transferable Visual Models From Natural Language Supervision (CLIP)** (Radford et al., 2021)  
   https://arxiv.org/abs/2103.00020
3. **MedCLIP: Contrastive Learning from Unpaired Medical Images and Text** (Wang et al., 2022)  
   https://arxiv.org/abs/2210.10163
4. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)** (Lewis et al., 2020)  
   https://arxiv.org/abs/2005.11401
5. **FAISS: A Library for Efficient Similarity Search and Clustering of Dense Vectors** (Johnson et al., 2017)  
   https://arxiv.org/abs/1702.08734

## 5. Methods / Techniques and Why (~3 short bullets)
- **Image embedding + vector retrieval:** encode query and reference images with a CLIP/MedCLIP-style encoder, then retrieve top-k nearest cases using FAISS for efficient case-based reasoning.
- **Retrieval-grounded explanation module:** pass the query image summary and retrieved case diagnoses/notes into an LLM/VLM prompt that must compare similarities/differences before outputting diagnosis + rationale + uncertainty.
- **Optional visual grounding:** add Grad-CAM heatmaps for the query image and include highlighted regions in the explanation to increase faithfulness.

## 6. Anticipated Results and Presentation (with made-up numbers)
### 6.1 Planned Result Artifacts
- A classification performance table (baseline classifier vs retrieval-guided system).
- A retrieval quality table (Recall@k and diagnosis-match rate).
- A qualitative explanation panel showing query image, top retrieved cases, and generated explanation with confidence.

### 6.2 Mock Quantitative Results (Illustrative Only)
**Table 1. Diagnostic classification performance on held-out test set (made-up example).**

| Model | Macro AUROC | Macro AUPRC | Macro F1 |
|---|---:|---:|---:|
| Image-only classifier | 0.902 | 0.711 | 0.664 |
| Retrieval-guided explainer | 0.916 | 0.744 | 0.689 |

**Table 2. Retrieval quality and explanation grounding (made-up example).**

| Metric | Value |
|---|---:|
| Recall@1 (same diagnosis) | 0.71 |
| Recall@5 (same diagnosis) | 0.89 |
| Mean diagnosis-match in top-5 | 3.8 / 5 |
| % explanations citing >=2 diagnosis-consistent retrieved cases | 84% |

### 6.3 Self-Explanatory Figure Sketch
**Figure 1. Retrieval-grounded diagnostic explanation example.**
- **Panel A:** query dermoscopy image + predicted diagnosis + confidence.
- **Panel B:** top-3 retrieved similar images with diagnosis labels and similarity scores.
- **Panel C:** Grad-CAM heatmap overlay on query image.
- **Panel D:** generated explanation explicitly referencing retrieved cases (e.g., color variation, border irregularity, texture pattern).

---

## Scope and Feasibility Notes
- Baseline: image-only classifier (same encoder family) to enable fair comparison.
- Core experiment: retrieval-guided prediction and explanation with top-k ablation (`k = 1, 3, 5`).
- Optional extension: metadata-aware retrieval filtering (age/sex/site) and confidence calibration.
