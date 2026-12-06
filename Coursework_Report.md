# Predicting Customer Churn in Telecommunications Using Supervised Machine Learning

**Module**: Machine Learning — Individual Coursework (Part 01)  
**Author**: Dinushi Hasangika  
**Project Git Repository**: [https://github.com/hasangikadinushi/telco-customer-churn-ml-](https://github.com/hasangikadinushi/telco-customer-churn-ml-)  

---

## AI Use Declaration (Level 5: Full AI)
In accordance with the coursework brief (AI Use Scale, page 10 — *Level 5: Full AI*), generative AI tools supported Python code scaffolding, debugging, chart refinement, and editorial polishing. All experiments were executed locally and in Google Colab by the author; all datasets, outputs, figures, metrics, and fairness diagnostics were independently verified, and the author takes full responsibility for all methodology, code, and findings defended in the viva.

---

## Executive Summary
Subscriber retention is critical in subscription telecommunications, where acquisition costs vastly outweigh retention costs. This study implements a Git-governed binary classification pipeline on the IBM Telco Customer Churn corpus ($N = 7,043$). Following exploratory data analysis (EDA) and data-quality auditing, K-Nearest Neighbors (KNN), Logistic Regression (LR), and Random Forest (RF) models were compared across baseline and 5-fold stratified cross-validated tuned settings. Tuned RF (`class_weight='balanced'`, `max_depth=6`) delivered the highest recall (81.55%), F1-score (0.6256), and ROC-AUC (0.8422, negligibly ahead of Baseline LR at 0.8418), trading off accuracy (74.10%) and precision (50.75%). Ethical auditing identified a 29.6 percentage-point senior-citizen predicted-churn disparity requiring targeted mitigation alongside post-deployment drift monitoring.

---

## 1. Introduction & Problem Formulation
In saturated telecommunications markets, subscriber attrition ("churn") severely erodes recurring revenue. Empirical evidence shows acquiring a new customer costs five to twenty-five times more than retaining an existing one (Gallo, 2014). Supervised machine learning enables proactive identification of at-risk accounts prior to cancellation.

Formally, churn prediction is a supervised binary classification problem: given $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, where $\mathbf{x}_i \in \mathbb{R}^D$ encodes demographic, service, and billing attributes and $y_i \in \{0, 1\}$ denotes retention ($0$) or churn ($1$), we learn $f: \mathbb{R}^D \to \{0, 1\}$. Misclassification costs are asymmetric—missing a churner (False Negative) forfeits lifetime value, whereas contacting a loyal subscriber (False Positive) carries minor outreach cost—necessitating evaluation beyond raw accuracy.

---

## 2. Corpus Preparation & Exploratory Data Analysis (Task 1)

### 2.1 Dataset Composition, Data Quality Audit & Feature Types
The IBM Telco Customer Churn corpus (Blastchar, 2018) contains $N = 7,043$ customers and 21 attributes across demographics, subscribed services, and billing details. Pre-modeling auditing verified:

* **Feature Type Split**: Dropping the arbitrary identifier `customerID` (7,043 unique strings) and isolating target `Churn` leaves 19 predictors: **4 numerical features**—three continuous (`tenure`, `MonthlyCharges`, `TotalCharges`) plus binary integer `SeniorCitizen` (0/1)—and **15 categorical features** (`gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`).
* **Missing Values**: Zero explicit `NaN` values appeared, but `TotalCharges` loaded as text due to 11 hidden blank spaces (`" "`). All 11 records had `tenure = 0` (new accounts prior to first billing); `TotalCharges` was coerced to `float64` and those 11 values were imputed with `0.0`.
* **Duplicates**: Inspection found **0 exact duplicate rows** across all 21 columns and **22 feature-level duplicates** excluding `customerID`, which were retained as valid distinct subscribers on standard basic plans.
* **Outliers**: Applying the $1.5 \times \text{IQR}$ rule across `tenure` (0–72 months, median 29), `MonthlyCharges` (\$18.25–\$118.75, median \$70.35), and `TotalCharges` (\$0.00–\$8,684.80, median \$1,394.55) revealed **0 IQR outliers**, though `TotalCharges` is naturally right-skewed.

### 2.2 Class Distribution & Imbalance
The target is notably imbalanced: **5,174 retained (73.46%)** versus **1,869 churned (26.54%)** (Figure 1). Predicting the majority class universally yields 73.46% accuracy while catching zero churners, confirming accuracy alone is misleading.

![Figure 1: Target Class Distribution (Customer Churn)](figures/fig1_churn_distribution.png)

### 2.3 Behavioral Drivers & Numerical Correlations

![Figure 2: Impact of Contract Structure and Customer Tenure on Churn](figures/fig2_contract_and_tenure_churn.png)

* **Contract & Tenure (Figure 2)**: Month-to-month subscribers churned at **42.71%** (1,655 / 3,875), versus **11.27%** for One-year and **2.83%** for Two-year contracts. Bounded KDE (`cut=0`, 0–72 months) shows churn peaking sharply in months 1–6 before declining steadily with tenure.

![Figure 3: Financial and Service-Tier Drivers of Customer Churn](figures/fig3_charges_and_internetservice.png)

* **Pricing & Services (Figure 3)**: Churned accounts had higher median monthly charges (\$79.65 vs. \$64.43). Fiber Optic subscribers churned at **41.89%**, exceeding DSL (**18.96%**) and no-internet users (**7.40%**). Accounts lacking Online Security or Tech Support churned above 41% versus under 16% with active support.

![Figure 4: Correlation Heatmap of Numerical Features and Churn](figures/fig4_correlation_heatmap.png)

* **Numerical Correlations (Figure 4)**: Pearson correlations reveal strong collinearity between `tenure` and `TotalCharges` ($r = 0.83$) and between `MonthlyCharges` and `TotalCharges` ($r = 0.65$), since cumulative spend approximates `tenure × MonthlyCharges`. Against `Churn`, `tenure` correlates negatively ($r = -0.35$), followed by `TotalCharges` ($r = -0.20$), while `MonthlyCharges` ($r = +0.19$) and `SeniorCitizen` ($r = +0.15$) correlate positively. Collinearity motivates $L_2$ regularization in LR and informs RF importance interpretation.

---

## 3. Solution Methodology & Preprocessing Pipeline (Task 2)

### 3.1 Preprocessing & Imbalance Handling
Implemented in Python via Scikit-Learn (Pedregosa et al., 2011):
1. **Encoding**: `Churn` was mapped to $\{0, 1\}$. The 15 categorical predictors were One-Hot Encoded (`drop_first=True`) to avoid multicollinearity (dummy trap), yielding 30 predictors (4 numeric, 26 binary).
2. **Stratified Splitting**: An 80/20 split ($N_{\text{train}} = 5,634$; $N_{\text{test}} = 1,409$; `stratify=y`, `random_state=42`) preserved the 26.54% churn ratio across both partitions.
3. **Standardization**: Features for KNN and LR were standardized via `StandardScaler` ($z = (x-\mu)/\sigma$), fitted strictly on $X_{\text{train}}$ and applied to $X_{\text{test}}$ to prevent leakage.
4. **Class Imbalance**: Rather than SMOTE oversampling (Chawla et al., 2002)—which interpolates linearly in continuous space and can synthesize unrealistic fractional combinations across one-hot categorical dummies—cost-sensitive weighting (`class_weight='balanced'`) was evaluated during tuning to penalize missed churners directly on authentic customer records.

### 3.2 Selected Algorithms
* **K-Nearest Neighbors (KNN)**: Instance-based classifier (Cover and Hart, 1967) classifying by majority vote over the $k$ closest neighbors under Euclidean or Manhattan distance; standardization is mandatory so `TotalCharges` does not dominate binary indicators.
* **Logistic Regression (LR)**: Parametric linear classifier (Hosmer, Lemeshow and Sturdivant, 2013) mapping log-odds through the sigmoid $P(y=1\mid\mathbf{x}) = (1+e^{-(\mathbf{w}^T\mathbf{x}+b)})^{-1}$, trained by minimizing $L_2$-regularized log-loss controlled by inverse strength $C$.
* **Random Forest (RF)**: Bagging ensemble of randomized decision trees (Breiman, 2001) minimizing Gini impurity across bootstrap samples and random feature subsets ($m \approx \sqrt{D}$); scale-invariant and adept at non-linear interactions.

---

## 4. Evaluation Criteria, Experimental Setup & Results (Task 2)

### 4.1 Evaluation Criteria
Under 73.46%/26.54% class skew and asymmetric retention costs, evaluation prioritizes four metrics beyond accuracy: **Recall** ($\text{TP}/(\text{TP}+\text{FN})$) to minimize unaddressed churners; **Precision** ($\text{TP}/(\text{TP}+\text{FP})$) to limit wasted retention offers; **F1-Score** to balance Precision and Recall; and **ROC-AUC** (Fawcett, 2006) to measure threshold-independent ranking separability. **Confusion Matrices** audit operational FN/FP trade-offs at the 0.50 cutoff, while **ROC Curves** compare discrimination across all thresholds.

### 4.2 Experimental Protocols & Hyperparameter Tuning
All models were compared on the identical test set ($N_{\text{test}} = 1,409$) across two settings:
* **Setting 1 (Baseline)**: Default Scikit-Learn settings (KNN: $k=5$, Euclidean; LR: $C=1.0$, `lbfgs`; RF: 100 trees, unbounded depth, `min_samples_split=2`).
* **Setting 2 (Tuned)**: 5-fold Stratified `GridSearchCV` optimizing ROC-AUC over:
  * *KNN*: `n_neighbors` $\in \{5, 9, 13, 17, 21\}$, `weights` $\in \{\text{'uniform'}, \text{'distance'}\}$, `metric` $\in \{\text{'euclidean'}, \text{'manhattan'}\}$.
  * *LR*: `C` $\in \{0.01, 0.1, 1.0, 10.0\}$, `solver` $\in \{\text{'liblinear'}, \text{'lbfgs'}\}$, `class_weight` $\in \{\text{None}, \text{'balanced'}\}$.
  * *RF*: `n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{6, 10, \text{None}\}$, `min_samples_split` $\in \{2, 5\}$, `class_weight` $\in \{\text{None}, \text{'balanced'}\}$.

**Optimal Tuned Parameters**: KNN (`n_neighbors=21`, `metric='manhattan'`, `weights='uniform'`); LR (`C=10.0`, `solver='lbfgs'`, `class_weight=None`); RF (`n_estimators=100`, `max_depth=6`, `min_samples_split=2`, `class_weight='balanced'`).

### 4.3 Quantitative Comparison & Diagnostic Evaluation

**Table 1: Comparative Performance Across Experimental Settings ($N_{\text{test}} = 1,409$)**

| Model | Setting | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN** | Baseline ($k=5$, Euclidean) | 74.73% | 52.53% | 50.00% | 0.5123 | 0.7718 |
| **Logistic Regression** | Baseline (Default, $C=1.0$) | **80.70%** | **65.84%** | 56.68% | 0.6092 | 0.8418 |
| **Random Forest** | Baseline (Default, 100 trees) | 78.50% | 61.79% | 49.73% | 0.5511 | 0.8253 |
| **KNN** | Tuned ($k=21$, Manhattan) | 77.08% | 57.22% | 54.01% | 0.5557 | 0.8154 |
| **Logistic Regression** | Tuned ($C=10.0$, lbfgs) | 80.27% | 65.09% | 55.35% | 0.5983 | 0.8410 |
| **Random Forest** | **Tuned (`balanced`, depth=6)** | 74.10% | 50.75% | **81.55%** | **0.6256** | **0.8422** |

![Figure 5: Confusion Matrix Comparison Across Models & Settings](figures/fig5_confusion_matrices.png)

![Figure 6: Receiver Operating Characteristic (ROC) Curves](figures/fig6_roc_curves.png)

Key experimental insights (Table 1; Figures 5–6):
* **ROC-AUC Comparison**: Tuned RF achieved the top ROC-AUC (**0.8422**), followed immediately by **Baseline Logistic Regression (0.8418)**—the true runner-up ahead of Tuned LR (**0.8410**)—while Tuned KNN rose from 0.7718 to **0.8154**. Notably, RF's AUC margin over Baseline LR ($\Delta = 0.0004$) is **negligible**, indicating virtually equivalent ranking quality.
* **Recall vs. Accuracy Trade-Off**: Baseline models achieved higher accuracy (up to 80.70%) but missed 43%–50% of churners (162–188 False Negatives of 374). Tuned RF's recall leap (**49.73% to 81.55%**, detecting **305/374 churners**, 69 False Negatives) and top F1 (**0.6256**) stem primarily from `class_weight='balanced'` shifting the decision boundary alongside `max_depth=6` pruning. However, this comes at an explicit cost: overall accuracy drops to **74.10%** (barely above the 73.46% majority baseline), precision falls to **50.75%**, and **296 retained accounts are falsely flagged** (28.6% FPR). Tuned RF fits low-cost, high-value retention campaigns, whereas Baseline LR (110 FP, 65.84% precision) suits strictly capped outreach budgets.

---

## 5. AI Ethics & Post-Deployment Strategies (Task 3)

### 5.1 AI Ethics in Model Development
1. **Explainability & Redundant Dummies (Figure 7)**: Tuned RF Gini importances show predictions hinge on contractual behavior—`tenure` (0.1727), `Contract_Two year` (0.1509), `TotalCharges` (0.1102), and `InternetService_Fiber optic` (0.0924)—rather than demographics. However, two top-10 features—`DeviceProtection_No internet service` (0.0310) and `OnlineSecurity_No internet service` (0.0234)—represent the **same underlying state** ("no internet service", perfectly collinear with `InternetService_No` and four other add-on dummies), splitting impurity credit across redundant columns. Production explanations should therefore combine permutation importance and local SHAP values.
2. **Privacy & Governance**: Following GDPR minimization, `customerID` was stripped pre-modeling; production requires pseudonymization, access controls, and profiling opt-outs.

![Figure 7: Top 10 Most Important Features (Random Forest Tuned)](figures/fig7_feature_importance.png)

![Figure 8: AI Ethics & Fairness Audit across Demographic Subgroups](figures/fig8_ethics_fairness_audit.png)

3. **Demographic Fairness Audit & Mitigation (Figure 8; Table 2)**: Subgroup evaluation audited predicted churn, TPR, and FPR across `gender` and `SeniorCitizen`:

**Table 2: Subgroup Fairness Audit on Hold-Out Test Set (Tuned Random Forest)**

| Demographic Subgroup | Count ($N$) | Actual Churn | Predicted Churn | TPR (Recall) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Non-Senior Citizen | 1,187 | 23.25% | 37.99% | 77.90% | 25.91% |
| Senior Citizen | 222 | 44.14% | 67.57% | 91.84% | 48.39% |
| Female | 687 | 28.09% | 42.21% | 79.27% | 27.73% |
| Male | 722 | 25.07% | 43.07% | 83.98% | 29.39% |

* *Gender Equity*: Strong parity holds (42.21% vs. 43.07%; **0.86 pp** gap; FPR gap 1.66 pp; TPR gap 4.71 pp).
* *Senior Citizen Disparity*: Seniors show higher actual churn (44.14% vs. 23.25%), which `class_weight='balanced'` amplifies into a **67.57% vs. 37.99% predicted-churn gap (29.58 pp)** and a **22.48 pp FPR gap** (48.39% vs. 25.91%). **This 29.6 pp disparity breaches a strict $\le 5\%$ demographic-parity gate.** Before deployment, mitigations must include: (i) **per-group probability calibration and threshold tuning** (or Equalized Odds post-processing) to equalize subgroup FPR; (ii) **bias-mitigation ablation checks** excluding `SeniorCitizen` and auditing proxy correlations; (iii) restricting predictions strictly to **supportive retention offers** (never punitive charges or service degradation); and (iv) monitoring **subgroup error-rate bounds (FPR/TPR)** under formal ethics review rather than a naive parity gate alone.

### 5.2 Post-Deployment Strategies (MLOps)
1. **Drift Monitoring**: Weekly Kolmogorov–Smirnov tests (`MonthlyCharges`, `tenure`) and Population Stability Index (PSI) checks detect data drift, while rolling F1, Recall, and Brier scores track concept drift from competitor tariffs.
2. **Automated Retraining**: Monthly orchestrated pipelines (e.g., MLflow) should retrain on recent labeled cohorts, enforcing quality gates (AUC $\ge 0.82$ and calibrated subgroup FPR/TPR bounds) before promotion.
3. **Human-in-the-Loop & Rollback**: High-risk predictions ($P > 0.85$) should route to human retention agents; candidates must undergo shadow or canary deployment with instant rollback if calibration or fairness degrades.

---

## 6. Limitations & Further Enhancements

### 6.1 Limitations
* **Static Cross-Sectional Data**: Lacks longitudinal billing trends, network outage logs, and support call records.
* **No Financial Cost Matrix**: Tuned on ROC-AUC rather than expected profit linking customer lifetime value to retention cost.
* **Gini-Importance Bias**: Impurity importance favors continuous and correlated predictors (Strobl et al., 2007), exacerbated by `tenure`/`TotalCharges` ($r = 0.83$) and redundant `No internet service` dummies.
* **Single Dataset & No External Validation**: Unvalidated on external telecom carriers or future cohorts, limiting generalizability.
* **Fixed 0.50 Threshold**: Probabilities were not post-hoc threshold-optimized to operational precision–recall targets.
* **Single Train–Test Split**: Final test estimates reflect one 80/20 split rather than nested cross-validation.

### 6.2 Further Enhancements
Future work should evaluate gradient boosting (XGBoost, LightGBM), consolidate redundant `No internet service` dummies, adopt nested cross-validation, and calibrate probabilities (Platt Scaling/Isotonic Regression) to tune cost-optimal and fairness-aware decision thresholds.

---

## 7. Conclusion
This study established a Git-governed binary classification pipeline for telecom churn. Tuned Random Forest (`class_weight='balanced'`, `max_depth=6`) maximized recall (81.55%) and F1 (0.6256) and essentially tied Baseline LR on ROC-AUC (0.8422 vs. 0.8418), highlighting clear recall versus accuracy/false-positive trade-offs. Combined with rigorous corpus auditing, transparent senior-citizen fairness mitigation, and MLOps drift safeguards, the workflow delivers an accountable foundation for predictive retention.

---

## 8. References
1. Blastchar, 2018. *Telco Customer Churn* [Dataset]. Kaggle / IBM Sample Data Sets. Available at: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Breiman, L., 2001. Random forests. *Machine Learning*, 45(1), pp. 5–32.
3. Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P., 2002. SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, pp. 321–357.
4. Cover, T. and Hart, P., 1967. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), pp. 21–27.
5. Fawcett, T., 2006. An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), pp. 861–874.
6. Gallo, A., 2014. The value of keeping the right customers. *Harvard Business Review*, 29 October. Available at: https://hbr.org/2014/10/the-value-of-keeping-the-right-customers
7. Hosmer Jr, D.W., Lemeshow, S. and Sturdivant, R.X., 2013. *Applied Logistic Regression*. 3rd ed. Hoboken: John Wiley & Sons.
8. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M. and Duchesnay, E., 2011. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, pp. 2825–2830.
9. Strobl, C., Boulesteix, A.-L., Zeileis, A. and Hothorn, T., 2007. Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8(1), p. 25.

---

## 9. Appendix: Complete Source Code (Plain Text)

```python
"""
================================================================================
MACHINE LEARNING COURSEWORK: BINARY CLASSIFICATION FOR TELCO CUSTOMER CHURN
================================================================================
Student: Dinushi Hasangika
Dataset: Telco Customer Churn (IBM / Kaggle)
Models: K-Nearest Neighbors (KNN), Logistic Regression, Random Forest
Tasks Covered:
  - Task 1: Exploratory Data Analysis (EDA), Data Quality Audit & Visualizations
  - Task 2: Preprocessing, Baseline & Tuned Models (5-Fold CV) & Evaluation
  - Task 3: Explainability (Feature Importance) & AI Ethics Fairness Audit
================================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn modules for preprocessing, modeling, tuning, and evaluation
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# ------------------------------------------------------------------------------
# 1. SETUP OUTPUT DIRECTORIES & VISUALIZATION STYLE
# ------------------------------------------------------------------------------
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 11, 'figure.autolayout': True})

print("=" * 80)
print("STARTING TELCO CUSTOMER CHURN MACHINE LEARNING PIPELINE")
print("=" * 80)

# ------------------------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------------------------
data_path = "Telco-Customer-Churn.csv"
df = pd.read_csv(data_path)

print(f"\n[INFO] Dataset loaded successfully.")
print(f"       Total Samples: {df.shape[0]}, Total Attributes: {df.shape[1]}")
print(f"\n[INFO] First 3 rows preview:")
print(df.head(3))

# ------------------------------------------------------------------------------
# 3. TASK 1: EXPLORATORY DATA ANALYSIS (EDA) & DATA QUALITY AUDIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 1: EXPLORATORY DATA ANALYSIS (EDA) & DATA QUALITY AUDIT")
print("=" * 80)

# 3.1 Duplicate & Missing Value Checks
exact_dups = df.duplicated().sum()
feature_dups = df.drop(columns=['customerID']).duplicated().sum()
explicit_nulls = df.isnull().sum().sum()
whitespace_count = (df['TotalCharges'].str.strip() == '').sum()

print(f"\n[AUDIT] Exact duplicate rows (all columns): {exact_dups}")
print(f"[AUDIT] Feature-level duplicates (excl. customerID): {feature_dups}")
print(f"        -> Retained as valid distinct subscribers sharing identical plans.")
print(f"[AUDIT] Explicit NaN values across all columns: {explicit_nulls}")
print(f"[AUDIT] Hidden blank strings in 'TotalCharges': {whitespace_count}")

# Convert TotalCharges to numeric float and impute 11 blank entries (all have tenure = 0) with 0.0
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
print(f"        -> Coerced 'TotalCharges' to float64 and imputed {whitespace_count} entries with 0.0.")

# 3.2 Numerical vs. Categorical Feature Breakdown & Outlier Inspection (1.5*IQR)
continuous_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
numeric_cols = ['SeniorCitizen'] + continuous_cols
categorical_cols_raw = (
    df.drop(columns=['customerID', 'Churn'])
      .select_dtypes(exclude=[np.number])
      .columns.tolist()
)
print(f"\n[AUDIT] Feature Type Split:")
print(f"        Numerical predictors ({len(numeric_cols)}): {numeric_cols}")
print(f"        Categorical predictors ({len(categorical_cols_raw)}): {categorical_cols_raw}")

print("\n[AUDIT] Continuous Feature Summary & IQR Outlier Check:")
for col in continuous_cols:
    q1, med, q3 = df[col].quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    print(f"        {col:15s} | Min: {df[col].min():6.2f} | Med: {med:7.2f} | "
          f"Max: {df[col].max():7.2f} | IQR Outliers: {n_outliers}")

# 3.3 Class Distribution (Target Imbalance)
churn_counts = df['Churn'].value_counts()
churn_pct = df['Churn'].value_counts(normalize=True) * 100
print(f"\n[EDA] Target Class Distribution:")
print(f"      No Churn (0): {churn_counts['No']} ({churn_pct['No']:.2f}%)")
print(f"      Churned  (1): {churn_counts['Yes']} ({churn_pct['Yes']:.2f}%)")

# Figure 1: Target Class Distribution (integer bar labels)
plt.figure(figsize=(7, 5))
ax = sns.countplot(x='Churn', hue='Churn', data=df, palette=['#4C72B0', '#C44E52'], legend=False)
plt.title("Figure 1: Target Class Distribution (Customer Churn)", fontsize=13, weight='bold')
plt.xlabel("Churn Status", fontsize=11)
plt.ylabel("Customer Count", fontsize=11)
for p in ax.patches:
    height = int(round(p.get_height()))
    pct = (height / len(df)) * 100
    ax.annotate(f"{height} ({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2., height / 2),
                ha='center', va='center', color='white', weight='bold', fontsize=11)
plt.savefig("figures/fig1_churn_distribution.png", dpi=300)
plt.close()
print("      [Saved] figures/fig1_churn_distribution.png")

# Figure 2: Contract Structure & Customer Tenure Density (cut=0 prevents tail below 0)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(x='Contract', hue='Churn', data=df, ax=axes[0], palette=['#4C72B0', '#C44E52'])
axes[0].set_title("Churn Distribution by Contract Type", fontsize=12, weight='bold')
axes[0].set_xlabel("Contract Type", fontsize=11)
axes[0].set_ylabel("Number of Customers", fontsize=11)

sns.kdeplot(data=df, x='tenure', hue='Churn', fill=True, common_norm=False,
            cut=0, palette=['#4C72B0', '#C44E52'], ax=axes[1], alpha=0.5)
axes[1].set_title("Customer Tenure (Months) Density by Churn", fontsize=12, weight='bold')
axes[1].set_xlabel("Tenure (Months)", fontsize=11)
axes[1].set_ylabel("Density", fontsize=11)
axes[1].set_xlim(0, 72)

plt.suptitle("Figure 2: Impact of Contract Structure and Customer Tenure on Churn", fontsize=14, weight='bold')
plt.savefig("figures/fig2_contract_and_tenure_churn.png", dpi=300)
plt.close()
print("      [Saved] figures/fig2_contract_and_tenure_churn.png")

# Figure 3: Monthly Charges Boxplot & Internet Service Churn Breakdown
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.boxplot(x='Churn', y='MonthlyCharges', hue='Churn', data=df,
            ax=axes[0], palette=['#4C72B0', '#C44E52'], legend=False)
axes[0].set_title("Monthly Charges vs. Churn Status", fontsize=12, weight='bold')
axes[0].set_xlabel("Churn Status", fontsize=11)
axes[0].set_ylabel("Monthly Charges ($)", fontsize=11)

sns.countplot(x='InternetService', hue='Churn', data=df, ax=axes[1], palette=['#4C72B0', '#C44E52'])
axes[1].set_title("Churn by Internet Service Type", fontsize=12, weight='bold')
axes[1].set_xlabel("Internet Service Type", fontsize=11)
axes[1].set_ylabel("Number of Customers", fontsize=11)

plt.suptitle("Figure 3: Financial and Service-Tier Drivers of Customer Churn", fontsize=14, weight='bold')
plt.savefig("figures/fig3_charges_and_internetservice.png", dpi=300)
plt.close()
print("      [Saved] figures/fig3_charges_and_internetservice.png")

# 3.4 Numeric Correlation Matrix & Figure 4: Correlation Heatmap
corr_df = df[numeric_cols].copy()
corr_df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
corr_matrix = corr_df.corr()
print("\n[EDA] Numerical Feature Correlation Matrix:")
print(corr_matrix.round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.8,
            cbar_kws={"shrink": 0.85, "label": "Pearson Correlation (r)"})
plt.title("Figure 4: Correlation Heatmap of Numerical Features and Churn", fontsize=13, weight='bold')
plt.xticks(rotation=25, ha='right')
plt.yticks(rotation=0)
plt.savefig("figures/fig4_correlation_heatmap.png", dpi=300)
plt.close()
print("      [Saved] figures/fig4_correlation_heatmap.png")


# ------------------------------------------------------------------------------
# 4. TASK 2: DATA PREPROCESSING PIPELINE
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: DATA PREPROCESSING PIPELINE")
print("=" * 80)

# 4.1 Drop non-predictive identifier
df_clean = df.drop(columns=['customerID']).copy()
print("  [Step 1] Dropped identifier column 'customerID'.")

# 4.2 Encode Target Variable
df_clean['Churn'] = df_clean['Churn'].map({'No': 0, 'Yes': 1})
print("  [Step 2] Mapped target 'Churn' to binary: No -> 0, Yes -> 1.")

# 4.3 One-Hot Encoding for categorical features (drop_first=True avoids dummy trap)
categorical_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"  [Step 3] One-Hot Encoding {len(categorical_cols)} categorical features...")
df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True, dtype=int)
print(f"           Dataset shape after One-Hot Encoding: {df_encoded.shape}")

# 4.4 Separate Features (X) and Target (y)
X = df_encoded.drop(columns=['Churn'])
y = df_encoded['Churn']

# 4.5 Stratified Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  [Step 4] Stratified Train-Test Split (80% Train, 20% Test):")
print(f"           X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"           Train Churn Rate: {y_train.mean():.4f}, Test Churn Rate: {y_test.mean():.4f}")

# 4.6 Feature Standardization (fit strictly on training data to prevent leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("  [Step 5] Feature Scaling completed using StandardScaler (mean=0, std=1).")


# ------------------------------------------------------------------------------
# 5. TASK 2: MODEL IMPLEMENTATION & EXPERIMENTAL SETTINGS
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: MODEL TRAINING & HYPERPARAMETER TUNING")
print("=" * 80)

results = []
trained_models = {}

def evaluate_model(model_name, setting_name, y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)

    results.append({
        'Model': model_name,
        'Setting': setting_name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })
    print(f"  [{setting_name:8s}] {model_name:20s} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
          f"Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f}")

# ------------------------------------------------------------------------------
# EXPERIMENTAL SETTING 1: BASELINE MODELS (Default Hyperparameters)
# ------------------------------------------------------------------------------
print("\n--- EXPERIMENTAL SETTING 1: BASELINE MODELS (DEFAULT PARAMETERS) ---")

# 1. Baseline K-Nearest Neighbors (KNN)
knn_base = KNeighborsClassifier()
knn_base.fit(X_train_scaled, y_train)
y_pred_knn_base = knn_base.predict(X_test_scaled)
y_prob_knn_base = knn_base.predict_proba(X_test_scaled)[:, 1]
evaluate_model("KNN", "Baseline", y_test, y_pred_knn_base, y_prob_knn_base)
trained_models["KNN_Baseline"] = (knn_base, y_pred_knn_base, y_prob_knn_base)

# 2. Baseline Logistic Regression
lr_base = LogisticRegression(random_state=42, max_iter=1000)
lr_base.fit(X_train_scaled, y_train)
y_pred_lr_base = lr_base.predict(X_test_scaled)
y_prob_lr_base = lr_base.predict_proba(X_test_scaled)[:, 1]
evaluate_model("Logistic Regression", "Baseline", y_test, y_pred_lr_base, y_prob_lr_base)
trained_models["LR_Baseline"] = (lr_base, y_pred_lr_base, y_prob_lr_base)

# 3. Baseline Random Forest
rf_base = RandomForestClassifier(random_state=42)
rf_base.fit(X_train, y_train)
y_pred_rf_base = rf_base.predict(X_test)
y_prob_rf_base = rf_base.predict_proba(X_test)[:, 1]
evaluate_model("Random Forest", "Baseline", y_test, y_pred_rf_base, y_prob_rf_base)
trained_models["RF_Baseline"] = (rf_base, y_pred_rf_base, y_prob_rf_base)


# ------------------------------------------------------------------------------
# EXPERIMENTAL SETTING 2: HYPERPARAMETER TUNED MODELS (5-Fold Stratified CV)
# ------------------------------------------------------------------------------
print("\n--- EXPERIMENTAL SETTING 2: HYPERPARAMETER TUNING (GRID SEARCH CV) ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 1. Tuned K-Nearest Neighbors
print("  [Tuning] K-Nearest Neighbors (GridSearchCV)...")
knn_param_grid = {
    'n_neighbors': [5, 9, 13, 17, 21],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}
grid_knn = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
grid_knn.fit(X_train_scaled, y_train)
knn_best = grid_knn.best_estimator_
y_pred_knn_tuned = knn_best.predict(X_test_scaled)
y_prob_knn_tuned = knn_best.predict_proba(X_test_scaled)[:, 1]
evaluate_model("KNN", "Tuned", y_test, y_pred_knn_tuned, y_prob_knn_tuned)
trained_models["KNN_Tuned"] = (knn_best, y_pred_knn_tuned, y_prob_knn_tuned)
print(f"           Best KNN Params: {grid_knn.best_params_}")

# 2. Tuned Logistic Regression
print("  [Tuning] Logistic Regression (GridSearchCV)...")
lr_param_grid = {
    'C': [0.01, 0.1, 1.0, 10.0],
    'solver': ['liblinear', 'lbfgs'],
    'class_weight': [None, 'balanced']
}
grid_lr = GridSearchCV(LogisticRegression(random_state=42, max_iter=1000),
                       lr_param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
grid_lr.fit(X_train_scaled, y_train)
lr_best = grid_lr.best_estimator_
y_pred_lr_tuned = lr_best.predict(X_test_scaled)
y_prob_lr_tuned = lr_best.predict_proba(X_test_scaled)[:, 1]
evaluate_model("Logistic Regression", "Tuned", y_test, y_pred_lr_tuned, y_prob_lr_tuned)
trained_models["LR_Tuned"] = (lr_best, y_pred_lr_tuned, y_prob_lr_tuned)
print(f"           Best LR Params: {grid_lr.best_params_}")

# 3. Tuned Random Forest
print("  [Tuning] Random Forest (GridSearchCV)...")
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [6, 10, None],
    'min_samples_split': [2, 5],
    'class_weight': [None, 'balanced']
}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42),
                       rf_param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
grid_rf.fit(X_train, y_train)
rf_best = grid_rf.best_estimator_
y_pred_rf_tuned = rf_best.predict(X_test)
y_prob_rf_tuned = rf_best.predict_proba(X_test)[:, 1]
evaluate_model("Random Forest", "Tuned", y_test, y_pred_rf_tuned, y_prob_rf_tuned)
trained_models["RF_Tuned"] = (rf_best, y_pred_rf_tuned, y_prob_rf_tuned)
print(f"           Best RF Params: {grid_rf.best_params_}")


# ------------------------------------------------------------------------------
# 6. MODEL COMPARISON, METRICS EXPORT & DIAGNOSTIC VISUALIZATIONS
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: RESULTS SUMMARY & MODEL COMPARISON")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df.to_csv("model_comparison_results.csv", index=False)
print("\n[SUMMARY TABLE: MODEL BENCHMARK COMPARISON]")
print(results_df.to_string(index=False))
print("\n[Exported] Saved metrics to 'model_comparison_results.csv'")

# Figure 5: Confusion Matrices Comparison (Baseline vs. Tuned)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
models_to_plot = [
    ("KNN (Baseline)", "KNN_Baseline"),
    ("Logistic Reg (Baseline)", "LR_Baseline"),
    ("Random Forest (Baseline)", "RF_Baseline"),
    ("KNN (Tuned)", "KNN_Tuned"),
    ("Logistic Reg (Tuned)", "LR_Tuned"),
    ("Random Forest (Tuned)", "RF_Tuned")
]

for idx, (title, key) in enumerate(models_to_plot):
    row = idx // 3
    col = idx % 3
    _, y_pred, _ = trained_models[key]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[row, col],
                annot_kws={'size': 12, 'weight': 'bold'})
    axes[row, col].set_title(title, fontsize=12, weight='bold')
    axes[row, col].set_xlabel("Predicted Label", fontsize=10)
    axes[row, col].set_ylabel("Actual Label", fontsize=10)
    axes[row, col].set_xticklabels(['No Churn (0)', 'Churn (1)'])
    axes[row, col].set_yticklabels(['No Churn (0)', 'Churn (1)'])

plt.suptitle("Figure 5: Confusion Matrix Comparison Across Models & Settings", fontsize=14, weight='bold')
plt.savefig("figures/fig5_confusion_matrices.png", dpi=300)
plt.close()
print("      [Saved] figures/fig5_confusion_matrices.png")

# Figure 6: ROC Curves Comparison
plt.figure(figsize=(9, 6))
colors = {
    'KNN_Baseline': ('#55A868', '--', 'KNN (Baseline)'),
    'LR_Baseline': ('#4C72B0', '--', 'Logistic Regression (Baseline)'),
    'RF_Baseline': ('#C44E52', '--', 'Random Forest (Baseline)'),
    'KNN_Tuned': ('#2ca02c', '-', 'KNN (Tuned)'),
    'LR_Tuned': ('#1f77b4', '-', 'Logistic Regression (Tuned)'),
    'RF_Tuned': ('#d62728', '-', 'Random Forest (Tuned)')
}

for key, (color, linestyle, label) in colors.items():
    _, _, y_prob = trained_models[key]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{label} (AUC = {auc_val:.4f})", color=color, linestyle=linestyle, lw=2)

plt.plot([0, 1], [0, 1], 'k:', lw=1.5, label='Random Chance (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
plt.title("Figure 6: Receiver Operating Characteristic (ROC) Curves", fontsize=13, weight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.savefig("figures/fig6_roc_curves.png", dpi=300)
plt.close()
print("      [Saved] figures/fig6_roc_curves.png")


# ------------------------------------------------------------------------------
# 7. TASK 3: EXPLAINABILITY (FEATURE IMPORTANCE) & AI ETHICS FAIRNESS AUDIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 3: AI ETHICS AUDIT & FEATURE IMPORTANCE")
print("=" * 80)

# 7.1 Figure 7: Feature Importance from Tuned Random Forest Model
rf_best_model, _, _ = trained_models["RF_Tuned"]
importances = rf_best_model.feature_importances_
feature_imp_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 5.2))
sns.barplot(x='Importance', y='Feature', hue='Feature', data=feature_imp_df,
            palette='viridis', legend=False)
plt.title("Figure 7: Top 10 Most Important Features (Random Forest Tuned)", fontsize=13, weight='bold')
plt.xlabel("Mean Decrease in Impurity (Gini Feature Importance)", fontsize=11)
plt.ylabel("Feature Name", fontsize=11)
plt.savefig("figures/fig7_feature_importance.png", dpi=300)
plt.close()
print("      [Saved] figures/fig7_feature_importance.png")

print("\n[INFO] Top 10 Most Predictive Features for Churn:")
for _, r in feature_imp_df.iterrows():
    print(f"       - {r['Feature']:38s}: {r['Importance']:.4f}")

# 7.2 AI Ethics: Demographic Subgroup Fairness Audit (Rates, TPR & FPR)
print("\n[ETHICS AUDIT] Evaluating Model Fairness across Demographic Subgroups...")
test_subgroup = df.loc[X_test.index].copy()
test_subgroup['Actual_Churn'] = y_test
test_subgroup['Pred_Churn'] = trained_models["RF_Tuned"][1]

def compute_subgroup_fairness(data, group_col, label_map=None):
    rows = []
    for val, grp in data.groupby(group_col):
        tn, fp, fn, tp = confusion_matrix(grp['Actual_Churn'], grp['Pred_Churn']).ravel()
        rows.append({
            group_col: label_map[val] if label_map else val,
            'Customer_Count': len(grp),
            'Actual_Churn_Rate': grp['Actual_Churn'].mean(),
            'Predicted_Churn_Rate': grp['Pred_Churn'].mean(),
            'TPR_Recall': tp / (tp + fn),
            'FPR': fp / (fp + tn)
        })
    return pd.DataFrame(rows)

senior_stats = compute_subgroup_fairness(
    test_subgroup, 'SeniorCitizen', {0: 'Non-Senior Citizen', 1: 'Senior Citizen'}
)
gender_stats = compute_subgroup_fairness(test_subgroup, 'gender')

print("\nDemographic Fairness Audit Table (Senior Citizen Status):")
print(senior_stats.to_string(index=False))
print("\nDemographic Fairness Audit Table (Gender):")
print(gender_stats.to_string(index=False))

# Figure 8: Fairness Audit Visualization (y-axis extended to 0.85, clean legend, bar labels)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

senior_melted = senior_stats.melt(
    id_vars='SeniorCitizen',
    value_vars=['Actual_Churn_Rate', 'Predicted_Churn_Rate'],
    var_name='Metric', value_name='Rate'
)
senior_melted['Metric'] = senior_melted['Metric'].replace({
    'Actual_Churn_Rate': 'Actual Churn Rate',
    'Predicted_Churn_Rate': 'Predicted Churn Rate'
})

sns.barplot(x='SeniorCitizen', y='Rate', hue='Metric', data=senior_melted,
            ax=axes[0], palette=['#4C72B0', '#C44E52'])
axes[0].set_title("Actual vs. Predicted Churn by Senior Citizen Status", fontsize=12, weight='bold')
axes[0].set_xlabel("Senior Citizen Status", fontsize=11)
axes[0].set_ylabel("Churn Proportion", fontsize=11)
axes[0].set_ylim(0, 0.85)
axes[0].legend(title="", loc="upper left", frameon=True)
for container in axes[0].containers:
    axes[0].bar_label(container, fmt=lambda v: f"{v * 100:.1f}%", padding=3, fontsize=10, weight='bold')

gender_melted = gender_stats.melt(
    id_vars='gender',
    value_vars=['Actual_Churn_Rate', 'Predicted_Churn_Rate'],
    var_name='Metric', value_name='Rate'
)
gender_melted['Metric'] = gender_melted['Metric'].replace({
    'Actual_Churn_Rate': 'Actual Churn Rate',
    'Predicted_Churn_Rate': 'Predicted Churn Rate'
})

sns.barplot(x='gender', y='Rate', hue='Metric', data=gender_melted,
            ax=axes[1], palette=['#4C72B0', '#C44E52'])
axes[1].set_title("Actual vs. Predicted Churn by Gender", fontsize=12, weight='bold')
axes[1].set_xlabel("Gender", fontsize=11)
axes[1].set_ylabel("Churn Proportion", fontsize=11)
axes[1].set_ylim(0, 0.85)
axes[1].legend(title="", loc="upper left", frameon=True)
for container in axes[1].containers:
    axes[1].bar_label(container, fmt=lambda v: f"{v * 100:.1f}%", padding=3, fontsize=10, weight='bold')

plt.suptitle("Figure 8: AI Ethics & Fairness Audit across Demographic Subgroups", fontsize=14, weight='bold')
plt.savefig("figures/fig8_ethics_fairness_audit.png", dpi=300)
plt.close()
print("      [Saved] figures/fig8_ethics_fairness_audit.png")

print("\n" + "=" * 80)
print("MACHINE LEARNING PIPELINE COMPLETED SUCCESSFULLY!")
print("All 8 figures saved in 'figures/' and metrics saved in 'model_comparison_results.csv'.")
print("=" * 80)
```
