# Methodology

This project follows a two-stage pipeline: (1) segmentation and (2) patch-based classification. The overall motivation is to constrain the classifier to the relevant anatomy (C3 and C4 vertebrae) rather than relying only on coarse cropping.

## 1. Preprocessing
- Input images are lateral cephalometric X-rays.
- Images and masks are resized to a fixed resolution for segmentation training.
- CVM stage labels are treated as a 6-class classification problem (CS1–CS6).

## 2. Stage 1 — Vertebrae Segmentation
### Goal
Predict a binary mask for the cervical vertebrae region to localize anatomy and reduce background influence.

### Model
An Attention U-Net style architecture was used, with attention gates on skip connections and dropout in the decoder.

### Loss Function
A combined loss function was used:
- Binary Cross Entropy (BCE) loss (for pixel-wise supervision)
- Dice loss (to handle class imbalance between foreground and background)

### Evaluation Metrics
Segmentation was tracked using:
- Dice coefficient

Qualitative panels were also generated showing original image, ground-truth mask, and predicted mask.

## 3. Patch Extraction (C3 and C4)
### Rationale
Instead of manually cropping a fixed ROI, masks are used to extract vertebra-focused patches.

### Procedure (High-Level)
1. Identify connected components in the mask.
2. Sort components by vertical position (top to bottom).
3. Select the first two components as C3 and C4 (assumption based on typical visibility in the dataset).
4. Compute bounding boxes for C3 and C4 and add a small margin.
5. Use these bounding boxes to crop patches from the original image.
6. Resize patches to a fixed size for classification.

### Notes / Limitations
- This approach depends on mask quality. Over- or under-segmentation can affect component extraction.
- The mapping “first two components correspond to C3 and C4” is an approximation and may fail in edge cases (e.g., overlapping anatomy or missing structures).

## 4. Stage 2 — CVM Stage Classification
### Inputs
The classifier takes two inputs per sample:
- C3 patch (grayscale)
- C4 patch (grayscale)

### Baseline Model (Dual-Branch CNN)
A two-branch CNN is used:
- One branch processes the C3 patch.
- One branch processes the C4 patch.
- Feature vectors are concatenated and passed through fully connected layers to predict CS1–CS6.

Other classification models explored during the thesis period are documented in the Results section of this repository.

### Evaluation
Classification is evaluated using:
- Confusion matrix
- Per-class precision/recall/F1
- Macro/weighted averages (important due to class imbalance)

## 5. Class Imbalance
The dataset used during the thesis was imbalanced, with **CS3 and CS4** having substantially more samples than other stages. This affects accuracy and tends to bias predictions toward the majority classes. The thesis experiments did not fully resolve this issue.