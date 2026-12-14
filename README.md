# CKD-Detection-PCA-SVM

[![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=JellyCodesBots/CKD-Detection-PCA-SVM&file=CKD_PCA_SVM.mlx)

> [!CAUTION]
> **Disclaimer:** This is an academic project developed for educational purposes only. It is not a certified medical tool and should not be used for clinical diagnosis, patient screening, or medical decision-making.

A MATLAB machine learning pipeline for clinical data preprocessing, dimensionality reduction, and binary classification on the **UCI Chronic Kidney Disease (CKD) dataset** ($N = 400$ patients, $24$ clinical features).

## Overview
This project cleans raw clinical records, analyzes feature correlations and variance via **Principal Component Analysis (PCA)**, and benchmarks four supervised classification models using 5-fold cross-validation.

### Pipeline Workflow
1. **Data Cleaning & Imputation**
   * Strips stray whitespace, tabs, and formatting artifacts from raw CSV entries.
   * Imputes missing numerical values (14 features) using column medians and missing categorical values (10 features) using column modes.
   * Encodes binary clinical indicators (`yes`/`no`, `normal`/`abnormal`, `present`/`notpresent`) and exports the processed dataset to `ckd_cleaned.csv`.
2. **Dimensionality Reduction (PCA)**
   * Standardizes features using Z-score normalization (fitted strictly on the 80% training split to prevent data leakage).
   * Identifies the minimum number of principal components ($k$) required to retain $\ge 90\%$ cumulative variance.
   * Evaluates Linear and RBF SVM accuracy across varying PCA subspace dimensions ($k \in \{2, 4, 6, 8, 10, 12, 15, 20, 24\}$) and visualizes the 2D RBF decision boundary.
3. **Model Benchmarking (5-Fold Cross-Validation)**
   * Compares **K-Nearest Neighbors ($k=5$)**, **Linear SVM**, **Polynomial SVM ($d=2$)**, and **RBF Kernel SVM** using leak-free per-fold standardization.
   * Evaluates models using **Accuracy**, **Sensitivity**, **Specificity**, **Matthews Correlation Coefficient (MCC)**, and **ROC-AUC**.

## Experimental Results (5-Fold Cross-Validation)

| Model | Accuracy | Sensitivity | Specificity | MCC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RBF Kernel SVM** | **99.50%** | **99.20%** | **100.00%** | **0.9894** | **1.0000** |
| Linear Kernel SVM | 99.00% | 98.80% | 99.33% | 0.9788 | 0.9997 |
| K-Nearest Neighbors ($k=5$) | 97.00% | 95.20% | 100.00% | 0.9389 | 0.9975 |
| Polynomial SVM ($d=2$) | 95.50% | 93.60% | 98.67% | 0.9082 | 0.9923 |

### Key Takeaways
* **Overall Winner:** **RBF Kernel SVM** achieved the highest overall generalization performance across 5-fold cross-validation (`99.50%` accuracy, `0.9894` MCC, and `1.0000` ROC-AUC).
* **PCA Subspace Behavior:** In compressed low-dimensional PCA subspaces ($k \le 8$), the non-linear **RBF kernel outperforms the Linear kernel** (reaching `100%` holdout test accuracy at $k = 8$). At higher dimensions ($k \ge 12$), the feature space becomes nearly linearly separable, allowing the Linear SVM to match or slightly edge out RBF on the single holdout split without overfitting minor variance components.

## Visualizations

### Feature Correlation & PCA Variance Analysis
![Correlation Heatmap](output/correlation_heatmap.png)
![PCA Variance Analysis](output/pca_variance.png)

### Model Benchmarking & ROC Curves
![ROC Curve Comparison](output/roc_comparison.png)
![Classification Performance Comparison](output/model_comparison.png)

### Confusion Matrix (RBF Kernel SVM)
![Confusion Matrix](output/confusion_matrix.png)

### PCA Subspace & 2D RBF Decision Boundary
![PCA Subspace and Decision Boundary](output/pca_subspace_decision_boundary.png)

## Repository Contents
* `kidney_disease.csv` — Uncleaned UCI Chronic Kidney Disease dataset (400 instances, 25 attributes + ID).
* `CKD_PCA_SVM.mlx` — Interactive MATLAB Live Script containing code and inline visualizations.
* `CKD_PCA_SVM.m` — Plain-text MATLAB script export for easy browser viewing.
* `ckd_cleaned.csv` — Cleaned and imputed dataset generated automatically upon running the script.
* `LICENSE` — Open-source license governing repository usage.

## Requirements
* **MATLAB** (R2020b or later recommended)
* **Statistics and Machine Learning Toolbox** (required for `cvpartition`, `pca`, `fitcknn`, `fitcsvm`, `perfcurve`, and `confusionchart`)

## How to Run
1. Click the **Open in MATLAB Online** badge above to clone and launch the project directly in your browser—or clone/download this repository locally and open MATLAB.
2. Ensure your MATLAB **Current Folder** is set to the repository directory containing `kidney_disease.csv`.
3. Open `CKD_PCA_SVM.mlx` (or `CKD_PCA_SVM.m`) and click **Run**.

## Dataset Attribution & Credits
* **Original Dataset:** Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). *Chronic Kidney Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5G020
* **GitHub CSV Source:** The uncleaned `kidney_disease.csv` file used in this project was obtained from [rajib1346/MLCkd-Source_Code](https://github.com/rajib1346/MLCkd-Source_Code/blob/main/Datasets/kidney_disease.csv).
