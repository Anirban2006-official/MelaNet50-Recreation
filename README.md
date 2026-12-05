# MelaNet50 Recreation

> **Disclaimer:** This repository is an **independent, unofficial re-implementation** of the **MelaNet50** deep learning framework proposed by Ridoy et al. in *"MelaNet50: An Image Enhancement and Explainable Deep Learning Approach for Skin Lesion Classification"* (IEEE ICCIT 2024). It is **not** the official codebase of the original authors. This project recreates the end-to-end MelaNet50 pipeline—from multistage hair removal and contrast enhancement to ResNet50-inspired classification and **LIME / SHAP** Explainable AI (XAI) integration—and documents the experimental results obtained during reproduction on Kaggle GPU.

---

## Table of Contents
- [About This Recreation](#about-this-recreation)
- [Dataset](#dataset)
- [Image Preprocessing Pipeline](#image-preprocessing-pipeline)
- [Model Architecture & Hyperparameters](#model-architecture--hyperparameters)
- [Reproduction Results vs. Paper Benchmarks](#reproduction-results-vs-paper-benchmarks)
- [Explainable AI (XAI) Integration](#explainable-ai-xai-integration)
- [Tech Stack & Setup](#tech-stack--setup)
- [Original Paper & Citation](#original-paper--citation)

---

## About This Recreation
The goal of this repository is to reproduce and evaluate the workflow introduced in the MelaNet50 paper:
1. **Multistage Image Preprocessing:** Removing hair occlusions and noise while enhancing lesion contrast.
2. **MelaNet50 Classification:** Training a 5-block residual CNN architecture to classify dermoscopic images into **Benign** or **Malignant**.
3. **Explainable AI (XAI):** Integrating **LIME** and **SHAP** to verify that model predictions focus on the affected skin lesion rather than background artifacts.



---

## Dataset
This reproduction uses the publicly available **Melanoma Cancer Image Dataset** on Kaggle (`bhaveshmittal/melanoma-cancer-dataset`), following the paper's class distribution and split (**13,879** total images):

| Class | Train | Validation | Test | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Benign (0)** | 5,660 | 629 | 1,000 | 7,289 |
| **Malignant (1)** | 5,031 | 559 | 1,000 | 6,590 |
| **Total** | **10,691** | **1,188** | **2,000** | **13,879** |

---

## Image Preprocessing Pipeline
Following Section III-B of the original paper, every image is processed through a 5-step enhancement pipeline before training:
1. **Resizing:** Images are standardized to **224 × 224 × 3**.
2. **Grayscale Conversion:** Luminance-weighted conversion (`Gray = 0.299R + 0.587G + 0.114B`) to isolate dark hair pixels.
3. **Blackhat Morphological Operation:** `Closing(I) - I` with a **17 × 17** structuring element to detect hair and dark artifacts (such as on-screen scales).
4. **Hair Masking:** Binary thresholding (`intensity > 10 → 255`, otherwise `0`).
5. **Inpainting & Contrast Enhancement:** Hair removal via the **Telea inpainting algorithm** (`radius = 1`), followed by **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to sharpen lesion features.

---

## Model Architecture & Hyperparameters

### Architecture 
- **Feature Extractor:** ResNet50-inspired backbone with 5 convolutional blocks (`Conv1_Block` using 7×7 conv + 3×3 max pooling, followed by bottleneck residual blocks `Conv2_Block` ×3, `Conv3_Block` ×4, `Conv4_Block` ×6, and `Conv5_Block` ×3).
- **Classification Head:** `Average Pooling` → `Flatten` → `Batch Normalization` → `Dense (128, ReLU)` → `Dropout (0.2)` → `Dense (2, Softmax)`.

### Hyperparameters (From Table II)
| Hyperparameter | Value |
| :--- | :--- |
| **Epochs** | 50 |
| **Batch Size** | 32 |
| **Optimizer** | Adam |
| **Learning Rate** | `1e-6` |
| **L2 Regularization** | `2e-3` |
| **Dropout** | `0.2` |
| **Activations** | ReLU, Softmax |

---

## Reproduction Results vs. Paper Benchmarks
The recreated model was trained for **50 epochs** on Kaggle GPU and evaluated on the unseen **2,000-image test set** (1,000 Benign, 1,000 Malignant).

### 1. Training Convergence
- **Training vs. Validation Loss:** Validation loss started near ~21 at Epoch 1, dropped sharply over the initial epochs, and converged smoothly alongside training loss below 1 through Epoch 50 without overfitting.

### 2. Quantitative Comparison
| Metric | This Recreation | Original Paper (Table III & Fig. 6) |
| :--- | :---: | :---: |
| **Overall Accuracy** | **89.80%** | 94.70% |
| **Benign (Prec / Rec / F1)** | **0.8699 / 0.9360 / 0.9017** | 0.9488 / 0.9450 / 0.9469 |
| **Malignant (Prec / Rec / F1)** | **0.9307 / 0.8600 / 0.8940** | 0.9452 / 0.9490 / 0.9471 |
| **Macro Avg (Prec / Rec / F1)** | **0.9003 / 0.8980 / 0.8979** | 0.9470 / 0.9470 / 0.9470 |
| **AUC-ROC (Benign / Malignant)** | **0.9626 / 0.9626** | 0.9839 / 0.9843 |

### 3. Confusion Matrix (2,000 Test Samples)
- **Benign:** **936** correctly classified, **64** misclassified as Malignant *(original paper: 945 / 55)*.
- **Malignant:** **860** correctly classified, **140** misclassified as Benign *(original paper: 949 / 51)*.

### Key Observations from Reproduction
- **Strong Probability Ranking:** Achieving **0.9626 AUC-ROC** on both classes shows the recreated model separates Benign and Malignant lesions effectively.
- **Accuracy Gap Analysis (~4.9%):** The main gap relative to the paper's 94.70% benchmark comes from **140 Malignant false negatives** (86.00% Malignant recall vs. 93.60% Benign recall). Future iterations will focus on backbone weight initialization, data augmentation, and decision-threshold tuning to reduce false negatives.

---

## Explainable AI (XAI) Integration
To replicate the interpretability stage of the paper, both **LIME** and **SHAP** were integrated with the trained model:
- **LIME:** Segments test images into superpixels, perturbs them, and highlights the most influential regions with yellow contours alongside the predicted class and confidence score.
- **SHAP (`GradientExplainer`):** Visualizes pixel-level positive (red) and negative (blue) contributions for both Benign and Malignant predictions.

---

## Tech Stack & Setup
- **Libraries:** TensorFlow / Keras, OpenCV, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, LIME, SHAP, Scikit-image
- **Environment:** Kaggle Notebooks (GPU)

```bash
pip install tensorflow opencv-python-headless numpy pandas scikit-learn matplotlib seaborn lime shap scikit-image
