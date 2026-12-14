# Telco Customer Churn Binary Classification
Machine Learning Coursework — Individual Assignment (Part 01)  
**Author**: Dinushi Hasangika  
**Tested Environment**: Python 3.14.3 · scikit-learn 1.9.0 (`requirements.txt`); Python 3.10–3.14 / Google Colab compatible (`requirements-flexible.txt`)

## 📌 Project Overview
End-to-end, leakage-free supervised Machine Learning pipeline predicting customer churn on the IBM sample **Telco Customer Churn** dataset ($N = 7,043$).

1. **Task 1: Exploratory Data Analysis (EDA) & Data Quality Audit** – Duplicate checks, whitespace remediation, 1.5×IQR outlier inspection, Mann-Whitney U tests for numeric predictors, Chi-Square & Cramér's V for categorical associations, Pearson correlation heatmap, and bivariate visualizations (Figures 1–4).
2. **Task 2: Leakage-Free Pipeline Modeling, Paired Bootstrap & Cost-Optimal Thresholding** – `StandardScaler` wrapped inside scikit-learn `Pipeline` objects for KNN and LR, both trivial baselines (**Dummy No-Action** & **Dummy Flag-All**), 5-fold Stratified CV mean ± SD, expanded `GridSearchCV` (`refit='f1'`), secondary 70/30 split check, 2,000-resample paired bootstrap tests (Tuned RF vs. Tuned LR), leakage-free out-of-fold (`cross_val_predict`) threshold optimization (`0.10–0.60`, step `0.05`) under `500·FN + 50·(TP + FP)` with partial-retention break-even sensitivity (`r = 26.1%`), Top-5%/10%/20% capped-outreach lift, and 5-fold isotonic calibration diagnostics (Figures 5–7).
3. **Task 3: Explainability, Equal-FPR Mitigation & MLOps Governance** – 3-panel explainability (RF Gini, 15-repeat test-set permutation importance, and L2-shrunk Tuned LR standardized coefficients/odds ratios), 1,000-resample bootstrap 95% CI fairness audit across both recommended Tuned LR (`t*=0.25`) and Tuned RF (`0.50`), protected-attribute ablation, OOF equal-FPR per-group threshold mitigation (with explicit discussion of direction-of-harm and legal trade-offs), and MLOps drift/uplift governance (Figures 8–9).

---

## 📂 Repository Structure
```text
├── Telco-Customer-Churn.csv          # IBM sample dataset (7,043 rows, 21 attributes)
├── telco_churn_classification.py     # Main executable PEP-8 Python script (<=90 chars/line)
├── telco_churn_coursework.ipynb      # Fully executed Jupyter Notebook with saved outputs & plots
├── model_comparison_results.csv      # 5-fold CV & hold-out test metrics + Brier + cost
├── oof_threshold_curve.csv           # OOF threshold sweep (0.10–0.60) on X_train
├── threshold_cost_analysis.csv       # Frozen OOF t* evaluated once on unseen X_test
├── fairness_mitigation_results.csv   # Before / Ablated / Mitigated fairness & bootstrap 95% CIs
├── Coursework_Report.md              # Markdown report, verbatim Git log & plain-text code appendix
├── requirements.txt                  # Exact pinned dependencies (Python 3.14.3)
├── requirements-flexible.txt         # Flexible version ranges (Python 3.10–3.14 / Google Colab)
├── figures/                          # High-resolution (300 DPI) report figures (Figures 1–9)
│   ├── fig1_churn_distribution.png
│   ├── fig2_contract_and_tenure_churn.png
│   ├── fig3_charges_and_categorical_churn.png
│   ├── fig4_correlation_heatmap.png
│   ├── fig5_confusion_matrices.png
│   ├── fig6_roc_pr_calibration.png
│   ├── fig7_oof_cost_curve.png
│   ├── fig8_explainability_rf_lr.png
│   └── fig9_ethics_fairness_mitigation.png
└── README.md                         # Project documentation
```

---

## ⚙️ Installation & Usage

```bash
git clone https://github.com/hasangikadinushi/telco-customer-churn-ml-.git
cd telco-customer-churn-ml-

# Exact local reproduction (Python 3.14.3):
pip install -r requirements.txt

# Or on Python 3.10–3.13 / Google Colab:
pip install -r requirements-flexible.txt

python telco_churn_classification.py
```

---

## 📊 Summary of Experimental Results (5-Fold CV & Hold-Out Test, Cutoff 0.50)

| Model | Setting | 5-Fold CV F1 (Mean ± SD) | 5-Fold CV AUC (Mean ± SD) | Test Acc | Test Rec | Test F1 | Test AUC | Brier | Test Cost ($500 FN / $50 Offer) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (No Action)** | Baseline | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 73.46% | 0.00% | 0.0000 | 0.5000 | 0.2654 | \$187,000 |
| **Dummy (Flag All)** | Baseline | 0.4194 ± 0.0001 | 0.5000 ± 0.0000 | 26.54% | 100.00% | 0.4195 | 0.5000 | 0.7346 | \$70,450 |
| **KNN** | Baseline | 0.5343 ± 0.0057 | 0.7745 ± 0.0084 | 74.73% | 50.00% | 0.5123 | 0.7718 | 0.1696 | \$111,300 |
| **Logistic Regression** | Baseline | 0.5936 ± 0.0304 | **0.8462 ± 0.0126** | **80.70%** | 56.68% | 0.6092 | **0.8418** | **0.1382** | \$97,100 |
| **Random Forest** | Baseline | 0.5494 ± 0.0237 | 0.8247 ± 0.0111 | 78.50% | 49.73% | 0.5511 | 0.8253 | 0.1435 | \$109,050 |
| **KNN** | Tuned (`k=31`, manhattan) | 0.6003 ± 0.0195 | 0.8326 ± 0.0081 | 78.07% | 58.29% | 0.5852 | 0.8271 | 0.1446 | \$96,550 |
| **Logistic Regression** | Tuned (`C=0.001`, liblinear) | 0.6313 ± 0.0188 | 0.8396 ± 0.0104 | 78.42% | 66.04% | 0.6190 | 0.8323 | 0.1563 | \$84,700 |
| **Random Forest** | Tuned (`balanced`, `d=10`) | **0.6392 ± 0.0140** | 0.8445 ± 0.0108 | 75.51% | **77.01%** | **0.6254** | 0.8415 | 0.1592 | **\$70,350** |

*Out-of-fold cost optimization (`0.10–0.60`, step `0.05`, full sweep in `oof_threshold_curve.csv`) selects interior minima `t* = 0.25` for Tuned LR (unseen test cost **\$53,600**, 96.5% recall, saving **23.9%** vs. Flag-All \$70,450 and **71.3%** vs. No-Action \$187,000; dominates Flag-All across all $r \in [0, 1]$ and breaks even vs. No-Action at $r = 26.1\%$) and `t* = 0.20` for Tuned RF (test cost **\$55,550**, saving **21.1%** vs. Flag-All). Paired test-set bootstrap (2,000 resamples, conditional on fixed trained models) confirms the LR vs. RF F1 and cost differences are within sampling noise (95% CIs span 0). Under capped outreach, Top-10% targeting achieves 73.0%–73.8% precision (2.75×–2.78× lift). Five-fold isotonic calibration reduces test Brier scores (RF `0.159 → 0.136`; LR `0.156 → 0.142`) and shifts both OOF optima (grid extended to `0.05`) to the theoretical `0.10` Bayes cutoff without improving test cost. Release tag: `v1.2-submission`.*
