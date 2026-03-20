# CMPT 419 Project Proposal: Predicting Annotator Disagreement in Medical Image Segmentation

## 1. Main Goal (max 2 lines)
Build an image regression model that predicts how much expert annotators will disagree on a medical image segmentation task from the image alone.  
Test whether visual characteristics of skin lesion images can predict mean inter-annotator Dice scores before segmentation is performed.

## 2. Why We Chose This Project (~3 short bullets)
- Annotator disagreement is a real issue in medical image segmentation, and modeling it is more meaningful than assuming every ground-truth mask is equally certain.
- The project has a clean and feasible scope for the course: supervised image regression on a modest-sized dataset with standard deep learning tools.
- The results could help identify ambiguous cases, prioritize expert review, and improve how segmentation systems communicate uncertainty.

## 3. Dataset
**Primary dataset:** ISIC Archive skin lesion images with multiple expert annotations per image

- **Samples:** 2,394 RGB skin lesion images resized to **256 x 256**.
- **Annotations:** each image has **2 to 5 accepted annotations** produced by dermatologists or dermatologist-reviewed tools.
- **Target used in this project:** **mean inter-annotator Dice score** per image, provided as `dice_score_mean`.
- **Split information:** use the provided **train / validation / test CSV partitions** from the project data folder.
- **Modality:** dermoscopic color images.
- **What is imaged:** skin lesions for lesion boundary segmentation.
- **How used here:** input is the lesion image; output is a scalar in **[0, 1]** representing expected annotator agreement for that image.
- **Why this dataset fits the question:** the multiple masks per image make it possible to turn segmentation ambiguity into a regression target.
- **URL(s):**
  - ISIC Archive: https://www.isic-archive.com/
  - Project slides provided in this repository: `Image-Dependent-Annotation-Variability.pdf`

## 4. Key References (~5 most important)
1. **Image-Dependent Annotation Variability in Skin Lesion Segmentation**  
   https://www.cs.sfu.ca/~hamarneh/ecopy/miccai_isic2024a.pdf
2. **QUBIQ 2020: Quantifying Uncertainties in Biomedical Image Quantification Challenge**  
   https://arxiv.org/abs/1910.12077
3. **Deep Residual Learning for Image Recognition** (He et al., 2016)  
   https://arxiv.org/abs/1512.03385
4. **Searching for Transferable Visual Models** (Tan and Le, EfficientNet, 2019)  
   https://arxiv.org/abs/1905.11946
5. **Torchvision Model Documentation**  
   https://pytorch.org/vision/stable/models.html

## 5. Methods / Techniques and Why (~3 short bullets)
- **Image regression with pretrained CNN backbones:** fine-tune models such as ResNet and EfficientNet because transfer learning is effective for small-to-medium medical image datasets.
- **Scalar prediction head with bounded output:** replace the classifier head with a regression head and constrain predictions to **[0, 1]** to match Dice-based agreement targets.
- **Stratified evaluation across disagreement ranges:** preserve the target-score distribution across splits or analysis bins so we can tell whether the model works across both easy and ambiguous images.

## 6. Anticipated Results and Presentation (with made-up numbers)
### 6.1 Planned Result Artifacts
- A comparison table of several pretrained backbones on disagreement prediction.
- Scatter plots of predicted versus true mean Dice scores on the test set.
- Example images ranked from low predicted agreement to high predicted agreement, showing qualitatively ambiguous versus easy cases.

### 6.2 Mock Quantitative Results (Illustrative Only)
**Table 1. Test-set regression performance (made-up example).**

| Model | Test MSE | Test MAE | Pearson r |
|---|---:|---:|---:|
| ResNet-18 | 0.018 | 0.102 | 0.61 |
| ResNet-50 | 0.015 | 0.094 | 0.67 |
| EfficientNet-B0 | 0.014 | 0.091 | 0.70 |
| EfficientNet-B2 | 0.013 | 0.088 | 0.72 |

**Table 2. Performance by target disagreement range (made-up example).**

| Mean Dice range | Interpretation | MAE (example) |
|---|---|---:|
| 0.0 to 0.4 | strong disagreement | 0.11 |
| 0.4 to 0.6 | moderate disagreement | 0.09 |
| 0.6 to 0.8 | mild disagreement | 0.08 |
| 0.8 to 1.0 | high agreement | 0.06 |

### 6.3 Self-Explanatory Figure Sketch
**Figure 1. Predicting segmentation disagreement from image appearance alone.**
- **Columns:** (A) input skin lesion image, (B) ground-truth mean Dice score, (C) predicted Dice score, (D) optional example annotations for selected cases.
- **Rows:** representative test images spanning low, medium, and high annotator agreement.
- **Caption includes:** absolute prediction error and a short explanation of which visual properties may have made the image ambiguous.

---

## Scope and Feasibility Notes
- **Committed scope for this course project:** supervised image regression on the provided 2,394-image dataset using pretrained torchvision backbones.
- **Main baseline:** predict a constant global mean Dice score; compare it against CNN regressors.
- **Primary evaluation:** MSE and MAE on the official test split, with correlation analysis as a secondary metric.
- **Stretch goal (only if time allows):** generate saliency maps or Grad-CAM visualizations to inspect what image regions drive disagreement predictions.

## Limitations (Explicit)
- **Target is summary disagreement, not full annotation structure:** predicting only mean Dice loses information about exactly how annotators differ spatially.
- **Single-task scope:** the model predicts disagreement but does not itself perform segmentation.
- **Dataset specificity:** results may transfer poorly to other imaging modalities or other medical segmentation tasks.
- **Potential label noise:** the disagreement score depends on the set of available annotators and annotation tools, not only on intrinsic image ambiguity.
