# Telco Customer Churn Binary Classification
Machine Learning Coursework — Individual Assignment (Part 01)  
**Author**: Dinushi Hasangika  

## 📌 Project Overview
This repository contains an end-to-end, leakage-free supervised Machine Learning pipeline to predict customer churn in telecommunications using the publicly available IBM **Telco Customer Churn** dataset ($N = 7,043$).

The project covers:
1. **Task 1: Exploratory Data Analysis (EDA) & Data Quality Audit** – Duplicate checks, whitespace remediation, IQR outlier inspection, numerical vs. categorical feature breakdown, Pearson correlation heatmap, and bivariate visualizations (Figures 1–4).
2. **Task 2: Leakage-Free Pipeline Modeling, Multi-Metric Tuning & Cost Analysis** – `StandardScaler` wrapped inside scikit-learn `Pipeline` objects for KNN and Logistic Regression (eliminating CV fold leakage), a `DummyClassifier` majority-class baseline, 5-fold Stratified Cross-Validation mean ± std across all models, consistent multi-metric `GridSearchCV` tuning (`refit='f1'`), ROC and Precision–Recall curves, and threshold/cost sensitivity analysis ($C_{\text{FN}} = \$500$, $C_{\text{FP}} = \$50$) (Figures 5–6).
3. **Task 3: Explainability, AI Ethics & Post-Deployment MLOps** – Side-by-side Gini vs. test-set Permutation Importance (15 repeats), full Demographic Parity and Equalized Odds (TPR & FPR) subgroup fairness audit across age and gender, and post-deployment drift monitoring & Git governance (Figures 7–9).

---

## 📂 Repository Structure
```text
├── Telco-Customer-Churn.csv          # Raw dataset (7,043 rows, 21 attributes)
├── telco_churn_classification.py     # Main executable Python script (full pipeline)
├── telco_churn_coursework.ipynb      # Synchronized Jupyter Notebook (Colab & local compatible)
├── model_comparison_results.csv      # Exported 5-fold CV & hold-out test benchmark metrics
├── threshold_cost_analysis.csv       # Threshold (0.30–0.60) & expected cost comparison
├── Coursework_Report.md              # Markdown version of the coursework report & appendix
├── requirements.txt                  # Python package dependencies
├── figures/                          # High-resolution (300 DPI) report figures
│   ├── fig1_churn_distribution.png
│   ├── fig2_contract_and_tenure_churn.png
│   ├── fig3_charges_and_internetservice.png
│   ├── fig4_correlation_heatmap.png
│   ├── fig5_confusion_matrices.png
│   ├── fig6_roc_and_pr_curves.png
│   ├── fig7_feature_importance.png
│   ├── fig8_ethics_fairness_audit.png
│   └── fig9_git_commit_history.png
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

## 📊 Summary of Experimental Results (5-Fold CV & Hold-Out Test, $N_{\text{test}} = 1,409$)

| Model | Setting | 5-Fold CV F1 (Mean ± SD) | 5-Fold CV AUC (Mean ± SD) | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Test Cost ($500 FN / $50 FP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Majority)** | Baseline | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 73.46% | 0.00% | 0.00% | 0.0000 | 0.5000 | \$187,000 |
| **KNN** | Baseline | 0.5343 ± 0.0057 | 0.7745 ± 0.0084 | 74.73% | 52.53% | 50.00% | 0.5123 | 0.7718 | \$101,950 |
| **Logistic Regression** | Baseline | 0.5936 ± 0.0304 | **0.8462 ± 0.0126** | **80.70%** | **65.84%** | 56.68% | 0.6092 | **0.8418** | \$86,500 |
| **Random Forest** | Baseline | 0.5494 ± 0.0237 | 0.8247 ± 0.0111 | 78.50% | 61.79% | 49.73% | 0.5511 | 0.8253 | \$99,750 |
| **KNN** | Tuned (F1) | 0.5935 ± 0.0213 | 0.8267 ± 0.0067 | 77.08% | 57.02% | 55.35% | 0.5617 | 0.8104 | \$91,300 |
| **Logistic Regression** | Tuned (F1) | 0.6290 ± 0.0173 | 0.8442 ± 0.0113 | 74.31% | 51.05% | **78.07%** | 0.6173 | 0.8380 | **\$55,000** |
| **Random Forest** | Tuned (F1) | **0.6392 ± 0.0140** | 0.8445 ± 0.0108 | 75.51% | 52.65% | 77.01% | **0.6254** | 0.8415 | \$55,950 |

*Key finding: Tuning all models fairly on F1 inside leakage-free `Pipeline`s enabled both LR and RF to adopt `class_weight='balanced'`. Tuned RF leads on 5-fold CV F1 (0.6392 ± 0.0140), test F1 (0.6254), and PR-AUC (0.6460), while lowering the decision threshold to 0.30 reduces expected churn cost from \$187,000 (Dummy) to \$36,650 (Tuned LR, 93.05% recall) or \$40,600 (Tuned RF, 89.57% recall).*
