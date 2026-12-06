# Telco Customer Churn Binary Classification
Machine Learning Coursework — Individual Assignment (Part 01)  
**Author**: Dinushi Hasangika  

## 📌 Project Overview
This repository contains an end-to-end supervised Machine Learning pipeline to predict customer churn in telecommunications using the publicly available IBM **Telco Customer Churn** dataset ($N = 7,043$).

The project covers:
1. **Task 1: Exploratory Data Analysis (EDA) & Data Quality Audit** – Duplicate checks, missing/whitespace remediation, IQR outlier inspection, numerical vs. categorical feature breakdown, Pearson correlation heatmap, and bivariate churn visualizations (Figures 1–4).
2. **Task 2: Machine Learning Pipeline** – One-hot encoding, stratified 80/20 splitting, leakage-free feature standardization, and model evaluation across **K-Nearest Neighbors (KNN)**, **Logistic Regression (LR)**, and **Random Forest (RF)** under two experimental settings (Baseline vs. 5-Fold Stratified Cross-Validated GridSearchCV) (Figures 5–6).
3. **Task 3: Explainability, AI Ethics & Post-Deployment MLOps** – Gini feature importance analysis (including redundant dummy effects), subgroup demographic fairness auditing (predicted churn rates, TPR, and FPR across age and gender), and post-deployment drift monitoring/retraining architecture (Figures 7–8).

---

## 📂 Repository Structure
```text
├── Telco-Customer-Churn.csv          # Raw dataset (7,043 rows, 21 attributes)
├── telco_churn_classification.py     # Main executable Python script (full pipeline)
├── telco_churn_coursework.ipynb      # Synchronized Jupyter Notebook (Colab & local compatible)
├── model_comparison_results.csv      # Exported quantitative benchmark metrics
├── Coursework_Report.md              # Markdown version of the coursework report & appendix
├── requirements.txt                  # Python package dependencies
├── figures/                          # High-resolution (300 DPI) report figures
│   ├── fig1_churn_distribution.png
│   ├── fig2_contract_and_tenure_churn.png
│   ├── fig3_charges_and_internetservice.png
│   ├── fig4_correlation_heatmap.png
│   ├── fig5_confusion_matrices.png
│   ├── fig6_roc_curves.png
│   ├── fig7_feature_importance.png
│   └── fig8_ethics_fairness_audit.png
└── README.md                         # Project documentation
```

---

## ⚙️ Installation & Usage

1. **Clone this repository**:
   ```bash
   git clone https://github.com/hasangikadinushi/telco-customer-churn-ml-.git
   cd telco-customer-churn-ml-
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete pipeline**:
   ```bash
   python telco_churn_classification.py
   ```

---

## 📊 Summary of Experimental Results ($N_{\text{test}} = 1,409$)

| Model | Setting | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN** | Baseline ($k=5$, Euclidean) | 74.73% | 52.53% | 50.00% | 0.5123 | 0.7718 |
| **Logistic Regression** | Baseline (Default, $C=1.0$) | **80.70%** | **65.84%** | 56.68% | 0.6092 | 0.8418 |
| **Random Forest** | Baseline (Default, 100 trees) | 78.50% | 61.79% | 49.73% | 0.5511 | 0.8253 |
| **KNN** | Tuned ($k=21$, Manhattan, uniform) | 77.08% | 57.22% | 54.01% | 0.5557 | 0.8154 |
| **Logistic Regression** | Tuned ($C=10.0$, lbfgs, unweighted) | 80.27% | 65.09% | 55.35% | 0.5983 | 0.8410 |
| **Random Forest** | Tuned (`balanced`, depth=6, min\_split=2, 100 trees) | 74.10% | 50.75% | **81.55%** | **0.6256** | **0.8422** |

*Key finding: Tuned Random Forest (`class_weight='balanced'`) raises churn recall from 49.73% to 81.55% (305/374 churners detected) and leads on F1-score (0.6256) and ROC-AUC (0.8422, though virtually tied with Baseline Logistic Regression at 0.8418), trading off overall accuracy (74.10%) and generating 296 false positives.*
