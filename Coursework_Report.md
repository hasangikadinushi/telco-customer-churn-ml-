# Predicting Customer Churn in Telecommunications Using Supervised Machine Learning

**Module**: Machine Learning — Individual Coursework (Part 01)  
**Author**: Dinushi Hasangika  
**Project Git Repository**: [https://github.com/hasangikadinushi/telco-customer-churn-ml-](https://github.com/hasangikadinushi/telco-customer-churn-ml-)  

---

## AI Use Declaration (Level 5: Full AI)
In accordance with the coursework brief (AI Use Scale, page 10 — *Level 5: Full AI*), generative AI tools supported Python code scaffolding, debugging, chart refinement, and editorial polishing. All experiments were executed locally and verified independently by the author, who takes full academic responsibility for all methodology, code, and findings defended in the viva.

---

## Executive Summary
Subscriber retention is pivotal in telecommunications, where acquisition costs vastly exceed retention investments. This study implements a Git-governed, leakage-free binary classification pipeline on the IBM Telco Customer Churn corpus ($N = 7,043$). Following exploratory data analysis (EDA) and auditing, a majority-class `DummyClassifier`, K-Nearest Neighbors (KNN), Logistic Regression (LR), and Random Forest (RF) were benchmarked across baseline and 5-fold stratified CV (`refit='f1'`) tuned settings using `StandardScaler` inside scikit-learn `Pipeline` objects. Tuned RF (`class_weight='balanced'`, `max_depth=10`) led on 5-fold CV F1 (`0.6392 ± 0.0140`), test F1 (`0.6254`), and PR-AUC (`0.6460`), while Tuned LR (`C=0.01`, `class_weight='balanced'`) closely matched CV AUC (`0.8442` vs. `0.8445`) and minimized 10:1 expected churn cost at threshold 0.30 (\$36,650 vs. \$187,000 Dummy baseline). Test-set permutation importance corrected Gini bias, and fairness auditing exposed senior-citizen Equalized Odds gaps requiring mitigation alongside MLOps drift controls.

---

## 1. Introduction & Problem Formulation
In saturated telecommunications markets, subscriber attrition ("churn") directly erodes recurring revenue. Acquiring a new subscriber costs five to twenty-five times more than retaining an existing one (Gallo, 2014), motivating proactive predictive retention.

Formally, churn prediction is supervised binary classification: given $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ with $\mathbf{x}_i \in \mathbb{R}^D$ (demographic, service, and billing features) and $y_i \in \{0, 1\}$ (retention vs. churn), learn $f: \mathbb{R}^D \to \{0, 1\}$. Misclassification costs are asymmetric—a missed churner (False Negative) forfeits lifetime value, whereas an unnecessary offer (False Positive) carries minor outreach cost—necessitating imbalance-aware and cost-sensitive evaluation beyond accuracy.

---

## 2. Corpus Preparation & Exploratory Data Analysis (Task 1)

### 2.1 Dataset Composition, Data Quality Audit & Feature Types
The IBM Telco Customer Churn corpus (Blastchar, 2018) contains $N = 7,043$ accounts and 21 attributes across demographics, services, and billing:
* **Feature Split**: Dropping `customerID` (7,043 unique IDs) and target `Churn` leaves 19 predictors: **4 numerical**—continuous `tenure`, `MonthlyCharges`, `TotalCharges` plus binary `SeniorCitizen`—and **15 categorical** (`gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`).
* **Missing Values**: Zero explicit `NaN` values appeared, but `TotalCharges` loaded as text due to 11 blank spaces (`" "`) where `tenure = 0`; it was coerced to `float64` and imputed with `0.0`.
* **Duplicates & Outliers**: Auditing found **0 exact duplicates**, **22 feature-level duplicates** excluding `customerID` (retained as valid accounts on identical plans), and **0 outliers** ($1.5 \times \text{IQR}$) across `tenure` (0–72, median 29), `MonthlyCharges` (\$18.25–\$118.75, median \$70.35), and `TotalCharges` (\$0–\$8,684.80, median \$1,394.55; right-skewed).

### 2.2 Class Distribution & Imbalance
Target classes are imbalanced: **5,174 retained (73.46%)** versus **1,869 churned (26.54%)** (Figure 1), making naive accuracy deceptive.

![Figure 1: Target Class Distribution (Customer Churn)](figures/fig1_churn_distribution.png)

### 2.3 Behavioral Drivers & Numerical Correlations

![Figure 2: Impact of Contract Structure and Customer Tenure on Churn](figures/fig2_contract_and_tenure_churn.png)

* **Contract & Tenure (Figure 2)**: Month-to-month contracts churned at **42.71%** (1,655/3,875) versus **11.27%** (One-year) and **2.83%** (Two-year). Bounded KDE (`cut=0`, 0–72 months) shows churn peaking in months 1–6 before decaying steadily.

![Figure 3: Financial and Service-Tier Drivers of Customer Churn](figures/fig3_charges_and_internetservice.png)

* **Pricing & Services (Figure 3)**: Churned subscribers paid higher median monthly bills (\$79.65 vs. \$64.43). Fiber Optic users churned at **41.89%** versus **18.96%** (DSL) and **7.40%** (no internet); subscribers lacking Online Security or Tech Support churned above 41% versus under 16% with support.

![Figure 4: Correlation Heatmap of Numerical Features and Churn](figures/fig4_correlation_heatmap.png)

* **Numerical Correlations (Figure 4)**: Strong collinearity links `tenure` and `TotalCharges` ($r = 0.83$) and `MonthlyCharges` and `TotalCharges` ($r = 0.65$). Against `Churn`, `tenure` ($r = -0.35$) and `TotalCharges` ($r = -0.20$) correlate negatively, while `MonthlyCharges` ($r = +0.19$) and `SeniorCitizen` ($r = +0.15$) correlate positively—motivating $L_2$ regularization in LR and permutation explainability in RF.

---

## 3. Solution Methodology & Preprocessing Pipeline (Task 2)

### 3.1 Leakage-Free Preprocessing & Imbalance Handling
Implemented in Scikit-Learn (Pedregosa et al., 2011):
1. **Encoding**: Mapped `Churn` to $\{0, 1\}$ and One-Hot Encoded all 15 categorical attributes (`drop_first=True`), yielding 30 predictors (4 numeric, 26 binary).
2. **Stratified Split**: 80/20 split ($N_{\text{train}} = 5,634$; $N_{\text{test}} = 1,409$; `stratify=y`, `random_state=42`) preserving 26.54% churn prevalence.
3. **Leakage-Free `Pipeline` Scaling**: `StandardScaler` ($z = (x-\mu)/\sigma$) was wrapped inside scikit-learn `Pipeline` objects for KNN and LR so scaling parameters fit strictly within each CV training fold, eliminating validation-fold and test-set leakage.
4. **Class Imbalance**: Rather than SMOTE (Chawla et al., 2002)—which interpolates linearly in continuous space and can synthesize unrealistic fractional combinations across one-hot categorical dummies—`class_weight='balanced'` was included in both LR and RF grids to reweight missed churners on real accounts.

### 3.2 Selected Classification Algorithms
A majority-class `DummyClassifier` provides a no-skill reference alongside **KNN** (Cover and Hart, 1967; distance-based, scaling-dependent), **Logistic Regression** (Hosmer, Lemeshow and Sturdivant, 2013; $L_2$-regularized linear classifier), and **Random Forest** (Breiman, 2001; scale-invariant bagging tree ensemble).

---

## 4. Evaluation Criteria, Experimental Setup & Results (Task 2)

### 4.1 Evaluation Criteria & Cost Model
Evaluation prioritizes **Recall** ($\text{TP}/(\text{TP}+\text{FN})$), **Precision** ($\text{TP}/(\text{TP}+\text{FP})$), **F1-Score**, **ROC-AUC** (Fawcett, 2006), and **PR-AUC**. **Confusion Matrices** audit FN/FP counts, while **ROC and PR Curves** evaluate threshold-free discrimination. Grounded in the ~\$70 median monthly bill, a **10:1 cost model** assigns **\$500 per missed churner (FN)** (~7 months lost lifetime value) versus **\$50 per retention offer (FP)**: $\text{Cost} = 500\,\text{FN} + 50\,\text{FP}$.

### 4.2 Experimental Protocols & Like-for-Like Hyperparameter Tuning
All models were evaluated via 5-fold Stratified CV (`shuffle=True`, `random_state=42`) on $X_{\text{train}}$ and scored on $X_{\text{test}}$ ($N = 1,409$):
* **Setting 1 (Baselines)**: Majority-class `DummyClassifier` plus default KNN ($k=5$, Euclidean), LR ($C=1.0$, `lbfgs`), and RF (100 trees, unbounded depth, `min_samples_split=2`).
* **Setting 2 (F1-Aligned Tuning)**: `GridSearchCV` with `scoring={'roc_auc', 'f1', 'recall'}` and **`refit='f1'`** aligned tuning directly with our recall-sensitive objective while controlling false positives—guaranteeing a like-for-like comparison across grids:
  * *KNN*: `n_neighbors` $\in \{5,9,13,17,21\}$, `weights` $\in \{\text{'uniform'},\text{'distance'}\}$, `metric` $\in \{\text{'euclidean'},\text{'manhattan'}\}$.
  * *LR*: `C` $\in \{0.01,0.1,1.0,10.0\}$, `solver` $\in \{\text{'liblinear'},\text{'lbfgs'}\}$, `class_weight` $\in \{\text{None},\text{'balanced'}\}$.
  * *RF*: `n_estimators` $\in \{100,200\}$, `max_depth` $\in \{6,10,\text{None}\}$, `min_samples_split` $\in \{2,5\}$, `class_weight` $\in \{\text{None},\text{'balanced'}\}$.

**Best Tuned Configurations & CV Scores (`grid.best_score_`, 5-Fold F1)**:
* *Tuned KNN*: `n_neighbors=21`, `metric='euclidean'`, `weights='uniform'` (**best CV F1 = 0.5935**).
* *Tuned LR*: `C=0.01`, `solver='lbfgs'`, `class_weight='balanced'` (**best CV F1 = 0.6290**).
* *Tuned RF*: `n_estimators=100`, `max_depth=10`, `min_samples_split=5`, `class_weight='balanced'` (**best CV F1 = 0.6392**).

### 4.3 Quantitative Comparison Across 5-Fold CV & Hold-Out Test

**Table 1: 5-Fold CV (Mean ± SD) and Hold-Out Test Comparison ($N_{\text{test}} = 1,409$)**

| Model | Setting | CV F1 (Mean ± SD) | CV AUC (Mean ± SD) | Acc | Prec | Rec | F1 | AUC | PR-AUC | Cost ($) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy** | Baseline | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 73.46% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.2654 | 187,000 |
| **KNN** | Baseline | 0.5343 ± 0.0057 | 0.7745 ± 0.0084 | 74.73% | 52.53% | 50.00% | 0.5123 | 0.7718 | 0.5035 | 101,950 |
| **LR** | Baseline | 0.5936 ± 0.0304 | **0.8462 ± 0.0126** | **80.70%** | **65.84%** | 56.68% | 0.6092 | **0.8418** | 0.6324 | 86,500 |
| **RF** | Baseline | 0.5494 ± 0.0237 | 0.8247 ± 0.0111 | 78.50% | 61.79% | 49.73% | 0.5511 | 0.8253 | 0.6264 | 99,750 |
| **KNN** | Tuned | 0.5935 ± 0.0213 | 0.8267 ± 0.0067 | 77.08% | 57.02% | 55.35% | 0.5617 | 0.8104 | 0.5755 | 91,300 |
| **LR** | Tuned | 0.6290 ± 0.0173 | 0.8442 ± 0.0113 | 74.31% | 51.05% | **78.07%** | 0.6173 | 0.8380 | 0.6292 | **55,000** |
| **RF** | **Tuned** | **0.6392 ± 0.0140** | 0.8445 ± 0.0108 | 75.51% | 52.65% | 77.01% | **0.6254** | 0.8415 | **0.6460** | 55,950 |

![Figure 5: Confusion Matrix Comparison Across Baseline & F1-Tuned Models](figures/fig5_confusion_matrices.png)

![Figure 6: ROC and Precision-Recall Curves Across Models & Settings](figures/fig6_roc_and_pr_curves.png)

The `DummyClassifier` confirms accuracy's deception: **73.46% accuracy**, **0.0000 F1**, and **\$187,000** churn cost (Table 1; Figures 5–6). Five-fold CV ROC-AUC for Baseline LR (**0.8462 ± 0.0126**), Tuned RF (**0.8445 ± 0.0108**), and Tuned LR (**0.8442 ± 0.0113**) overlap within 1 SD, indicating virtually identical ranking power. Under fair F1 tuning, **both LR and RF chose `class_weight='balanced'`**: **Tuned RF** led on CV F1 (**0.6392 ± 0.0140**), test F1 (**0.6254**), and PR-AUC (**0.6460**; 288 TP, 86 FN, 259 FP), while **Tuned LR** closely trailed on F1 (**0.6173**) with slightly higher recall (**78.07%**; 292 TP, 82 FN, 280 FP). Both trade ~5–6 pp accuracy vs. Baseline LR (80.70%) yet cut cost by >\$30,500 vs. Baseline LR (\$86,500) and ~70% vs. Dummy.

### 4.4 Threshold & Cost-Based Analysis

**Table 2: Threshold & Cost Sensitivity — Tuned LR vs. Tuned RF (\$500 FN / \$50 FP)**

| Model | Cutoff | Acc | Prec | Rec | F1 | TP | FN | FP | Cost ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tuned LR | 0.30 | 64.58% | 42.39% | **93.05%** | 0.5824 | 348 | 26 | 473 | **36,650** |
| Tuned LR | 0.40 | 70.12% | 46.59% | 85.83% | 0.6040 | 321 | 53 | 368 | 44,900 |
| Tuned LR | 0.50 | 74.31% | 51.05% | 78.07% | 0.6173 | 292 | 82 | 280 | 55,000 |
| Tuned LR | 0.60 | 76.58% | 54.62% | 69.52% | 0.6118 | 260 | 114 | 216 | 67,800 |
| Tuned RF | 0.30 | 67.28% | 44.25% | 89.57% | 0.5924 | 335 | 39 | 422 | 40,600 |
| Tuned RF | 0.40 | 71.75% | 48.17% | 84.22% | 0.6128 | 315 | 59 | 339 | 46,450 |
| Tuned RF | 0.50 | 75.51% | 52.65% | 77.01% | **0.6254** | 288 | 86 | 259 | 55,950 |
| Tuned RF | 0.60 | **78.00%** | **57.37%** | 66.58% | 0.6163 | 249 | 125 | 185 | 71,750 |

Adjusting the probability cutoff yields clear operational recommendations (Table 2). Under the 10:1 cost model, lowering the threshold to **0.30** lets **Tuned LR** reach **93.05% recall** (26 FN, 473 FP), minimizing total cost to **\$36,650**—saving **\$150,350 (80.4%)** versus Dummy and beating Tuned RF at 0.30 (\$40,600). Where outreach capacity is tightly capped, **Tuned RF at 0.50** offers optimal F1 (**0.6254**) with higher precision (52.65%) and 21 fewer false alarms than Tuned LR.

---

## 5. AI Ethics, Explainability & Post-Deployment Strategies (Task 3)

### 5.1 Permutation Explainability & Equalized Odds Fairness Audit
1. **Gini vs. Permutation Importance (Figure 7)**: Comparing Gini against **15-repeat test-set permutation importance (ROC-AUC drop)** on Tuned RF empirically demonstrates Gini's bias toward continuous features (Strobl et al., 2007). Gini ranked `tenure` (0.1764), `TotalCharges` (0.1297), and `MonthlyCharges` (0.1051) heavily and included redundant `DeviceProtection_No internet service` (0.0206, collinear with six identical dummies). Under permutation scoring, **`Contract_Two year` rises to #1 (`0.0345 ± 0.0046`)** above `tenure` (`0.0326 ± 0.0036`) and `InternetService_Fiber optic` (`0.0179 ± 0.0044`), `MonthlyCharges` collapses (`0.0032 ± 0.0037`), and all redundant `No internet service` dummies vanish from the top 10.
2. **Privacy**: Per GDPR minimization, `customerID` was stripped; production requires pseudonymization, access controls, and profiling opt-outs.

![Figure 7: Gini vs. Permutation Feature Importance (Tuned Random Forest)](figures/fig7_feature_importance.png)

![Figure 8: AI Ethics — Demographic Parity & Equalized Odds Audit (Tuned RF)](figures/fig8_ethics_fairness_audit.png)

3. **Demographic Parity & Equalized Odds Audit (Figure 8; Table 3)**: Subgroup metrics were audited on Tuned RF across `SeniorCitizen` and `gender`:

**Table 3: Subgroup Fairness & Equalized Odds Audit (Tuned Random Forest)**

| Subgroup | $N$ | Actual | Predicted | TPR (Recall) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Non-Senior | 1,187 | 23.25% | 34.04% | 73.19% | 22.17% |
| Senior Citizen | 222 | 44.14% | **64.41%** | **87.76%** | **45.97%** |
| Female | 687 | 28.09% | 38.72% | 74.09% | 24.90% |
| Male | 722 | 25.07% | 38.92% | 80.11% | 25.14% |

* *Gender*: Near-exact demographic parity (**0.20 pp** gap) and FPR (**0.24 pp**), with a modest **6.02 pp TPR gap** (`80.11% vs. 74.09%`).
* *Senior Citizen Disparity*: Higher empirical churn (44.14% vs. 23.25%) plus balanced weighting yields a **30.37 pp predicted-churn gap** (`64.41% vs. 34.04%`), **23.80 pp FPR gap** (`45.97% vs. 22.17%`), and **14.57 pp TPR gap** (`87.76% vs. 73.19%`). Since **Equalized Odds** requires **both TPR and FPR** parity (Hardt, Price and Srebro, 2016), this breaches both ≤ 5% demographic parity and Equalized Odds. Pre-deployment mitigations: (i) **per-group threshold calibration / Equalized Odds post-processing** bounding TPR and FPR gaps; (ii) **ablation audits** excluding `SeniorCitizen` and checking proxies; (iii) restricting outputs strictly to **supportive retention offers** (never punitive pricing).

### 5.2 Post-Deployment MLOps & Git Governance
1. **Drift Monitoring**: Weekly Kolmogorov–Smirnov tests (`MonthlyCharges`, `tenure`) and PSI checks detect data drift; rolling F1, Recall, and Brier scores track concept drift.
2. **Automated Retraining**: Monthly pipelines (e.g., MLflow) should retrain on new cohorts, enforcing quality gates (CV AUC ≥ 0.82 and subgroup TPR/FPR bounds) before promotion.
3. **Human-in-the-Loop & Shadow Rollout**: High-risk alerts ($P > 0.85$) should route to retention agents; candidates must run in shadow/canary mode with instant rollback.
4. **Git Governance (Figure 9)**: All code, audits, figures, and docs were developed iteratively in Git across descriptive, modular commits (initial pipeline, Colab fix, EDA/fairness audit, leakage-free `Pipeline` & cost refactoring, notebook/README sync, and reporting).

![Figure 9: Git Repository Commit History Demonstrating Iterative Version Control](figures/fig9_git_commit_history.png)

---

## 6. Limitations & Further Enhancements

### 6.1 Limitations
* **Static Snapshot**: Lacks longitudinal billing trajectories, outage telemetry, and support-call logs.
* **Stylized Cost Matrix**: Real customer lifetime value varies across subscription tiers beyond a flat 10:1 ratio.
* **Single Dataset & No External Validation**: Unvalidated on external telecom carriers or future cohorts.
* **Single Outer Test Split**: Outer test metrics reflect one 80/20 partition rather than nested CV.
* **Uncalibrated Probabilities**: Threshold analysis used raw class-weighted scores rather than calibrated probabilities.

### 6.2 Further Enhancements
Future work should evaluate gradient boosting (XGBoost, LightGBM), collapse the seven collinear `No internet service` dummies, adopt nested CV, and pair Platt/Isotonic calibration with Equalized Odds post-processing and account-level CLV optimization.

---

## 7. Conclusion
This study delivered a Git-governed, leakage-free churn classification pipeline. Under consistent F1-aligned 5-fold CV tuning inside `Pipeline` objects, Tuned RF achieved top CV F1 (`0.6392 ± 0.0140`), test F1 (`0.6254`), and PR-AUC (`0.6460`), while Tuned LR closely matched ranking power and cut 10:1 expected cost to \$36,650 at threshold 0.30 (80.4% below the \$187,000 Dummy baseline). Paired with permutation explainability, Equalized Odds fairness mitigation, and MLOps drift safeguards, the workflow provides a rigorous, ethically accountable retention blueprint.

---

## 8. References
1. Blastchar, 2018. *Telco Customer Churn* [Dataset]. Kaggle / IBM Sample Data Sets. Available at: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Breiman, L., 2001. Random forests. *Machine Learning*, 45(1), pp. 5–32.
3. Chawla, N.V., Bowyer, K.W., Hall, L.O. and Kegelmeyer, W.P., 2002. SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, pp. 321–357.
4. Cover, T. and Hart, P., 1967. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), pp. 21–27.
5. Fawcett, T., 2006. An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), pp. 861–874.
6. Gallo, A., 2014. The value of keeping the right customers. *Harvard Business Review*, 29 October. Available at: https://hbr.org/2014/10/the-value-of-keeping-the-right-customers
7. Hardt, M., Price, E. and Srebro, N., 2016. Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems*, 29, pp. 3315–3323.
8. Hosmer Jr, D.W., Lemeshow, S. and Sturdivant, R.X., 2013. *Applied Logistic Regression*. 3rd ed. Hoboken: John Wiley & Sons.
9. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M. and Duchesnay, E., 2011. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, pp. 2825–2830.
10. Strobl, C., Boulesteix, A.-L., Zeileis, A. and Hothorn, T., 2007. Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8(1), p. 25.

---

## 9. Appendix: Complete Source Code (Plain Text)

```python
"""
================================================================================
MACHINE LEARNING COURSEWORK: BINARY CLASSIFICATION FOR TELCO CUSTOMER CHURN
================================================================================
Student: Dinushi Hasangika
Dataset: Telco Customer Churn (IBM / Kaggle)
Models: Dummy (Majority), K-Nearest Neighbors (KNN), Logistic Regression (LR),
        and Random Forest (RF)
Tasks Covered:
  - Task 1: Data Quality Audit, EDA, Correlation Heatmap & Visualizations
  - Task 2: Leakage-Free Pipeline Preprocessing, 5-Fold Stratified CV,
            Multi-Metric Hyperparameter Tuning (refit='f1'), Threshold & Cost
            Sensitivity Analysis, ROC & Precision-Recall Curves
  - Task 3: Gini vs. Test-Set Permutation Importance & Equalized Odds Fairness
            Audit (Demographic Parity, TPR & FPR)
================================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn modules for leakage-free pipelines, tuning, evaluation & XAI
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_validate
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# ------------------------------------------------------------------------------
# 1. SETUP OUTPUT DIRECTORIES, CONSTANTS & VISUALIZATION STYLE
# ------------------------------------------------------------------------------
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 11, 'figure.autolayout': True})

# Business cost model (grounded in ~$70 median monthly charge; 10:1 cost ratio)
COST_FN = 500  # Missed churner (~7 months lost customer value / acquisition cost)
COST_FP = 50   # Unnecessary retention offer / outreach cost on a loyal account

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

# Convert TotalCharges to numeric float and impute 11 blank entries (tenure = 0)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
print(f"        -> Coerced 'TotalCharges' to float64 and imputed {whitespace_count} entries with 0.0.")

# 3.2 Numerical vs. Categorical Feature Breakdown & IQR Outlier Inspection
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

# Figure 2: Contract Structure & Bounded Tenure KDE (cut=0 prevents negative tail)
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
print("TASK 2: DATA PREPROCESSING & LEAKAGE-FREE SPLIT")
print("=" * 80)

# 4.1 Drop non-predictive identifier and map binary target
df_clean = df.drop(columns=['customerID']).copy()
df_clean['Churn'] = df_clean['Churn'].map({'No': 0, 'Yes': 1})

# 4.2 One-Hot Encoding for categorical predictors (drop_first=True avoids dummy trap)
categorical_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True, dtype=int)
print(f"  [Step 1] Dropped 'customerID', mapped 'Churn', and one-hot encoded {len(categorical_cols)} features.")
print(f"           Encoded dataset shape: {df_encoded.shape}")

# 4.3 Separate features (X) and target (y)
X = df_encoded.drop(columns=['Churn'])
y = df_encoded['Churn']

# 4.4 Stratified Train-Test Split (80% Train, 20% Hold-Out Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  [Step 2] Stratified Train-Test Split (80/20): X_train={X_train.shape}, X_test={X_test.shape}")
print(f"           Train Churn Rate: {y_train.mean():.4f}, Test Churn Rate: {y_test.mean():.4f}")
print("  [Step 3] StandardScaler is wrapped inside scikit-learn Pipelines for KNN and LR")
print("           so scaling parameters are fitted strictly inside each CV fold (zero leakage).")


# ------------------------------------------------------------------------------
# 5. TASK 2: MODEL TRAINING, 5-FOLD CV & MULTI-METRIC TUNING (REFIT='f1')
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: MODEL BENCHMARKING & LIKE-FOR-LIKE HYPERPARAMETER TUNING")
print("=" * 80)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scoring = {'roc_auc': 'roc_auc', 'f1': 'f1', 'recall': 'recall'}

results = []
trained_models = {}

def evaluate_and_record(model_name, setting_name, estimator, cv_results, best_index=None):
    y_pred = estimator.predict(X_test)
    y_prob = estimator.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    expected_cost = fn * COST_FN + fp * COST_FP

    if best_index is not None:
        cv_f1_mean = cv_results['mean_test_f1'][best_index]
        cv_f1_std = cv_results['std_test_f1'][best_index]
        cv_auc_mean = cv_results['mean_test_roc_auc'][best_index]
        cv_auc_std = cv_results['std_test_roc_auc'][best_index]
    else:
        cv_f1_mean = cv_results['test_f1'].mean()
        cv_f1_std = cv_results['test_f1'].std()
        cv_auc_mean = cv_results['test_roc_auc'].mean()
        cv_auc_std = cv_results['test_roc_auc'].std()

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    results.append({
        'Model': model_name,
        'Setting': setting_name,
        'CV_F1_Mean': cv_f1_mean,
        'CV_F1_Std': cv_f1_std,
        'CV_AUC_Mean': cv_auc_mean,
        'CV_AUC_Std': cv_auc_std,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'PR-AUC': pr_auc,
        'TP': tp,
        'FN': fn,
        'FP': fp,
        'TN': tn,
        'Expected_Cost_USD': expected_cost
    })
    print(f"  [{setting_name:8s}] {model_name:20s} | CV F1: {cv_f1_mean:.4f}±{cv_f1_std:.4f} | "
          f"CV AUC: {cv_auc_mean:.4f}±{cv_auc_std:.4f} | Test Acc: {acc:.4f} | "
          f"Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {roc_auc:.4f} | Cost: ${expected_cost:,}")
    return y_pred, y_prob

# ------------------------------------------------------------------------------
# EXPERIMENTAL SETTING 1: BASELINE MODELS + MAJORITY DUMMY REFERENCE
# ------------------------------------------------------------------------------
print("\n--- EXPERIMENTAL SETTING 1: BASELINE MODELS & DUMMY REFERENCE ---")

# 0. Majority-Class Dummy Classifier Baseline
dummy_base = DummyClassifier(strategy='most_frequent')
dummy_cv = cross_validate(dummy_base, X_train, y_train, cv=cv, scoring=cv_scoring)
dummy_base.fit(X_train, y_train)
y_pred_dum, y_prob_dum = evaluate_and_record("Dummy (Majority)", "Baseline", dummy_base, dummy_cv)
trained_models["Dummy_Baseline"] = (dummy_base, y_pred_dum, y_prob_dum)

# 1. Baseline KNN (inside leakage-free Pipeline)
knn_base = Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier())])
knn_base_cv = cross_validate(knn_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
knn_base.fit(X_train, y_train)
y_pred_knn_b, y_prob_knn_b = evaluate_and_record("KNN", "Baseline", knn_base, knn_base_cv)
trained_models["KNN_Baseline"] = (knn_base, y_pred_knn_b, y_prob_knn_b)

# 2. Baseline Logistic Regression (inside leakage-free Pipeline)
lr_base = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(random_state=42, max_iter=1000))])
lr_base_cv = cross_validate(lr_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
lr_base.fit(X_train, y_train)
y_pred_lr_b, y_prob_lr_b = evaluate_and_record("Logistic Regression", "Baseline", lr_base, lr_base_cv)
trained_models["LR_Baseline"] = (lr_base, y_pred_lr_b, y_prob_lr_b)

# 3. Baseline Random Forest (scale-invariant)
rf_base = RandomForestClassifier(random_state=42)
rf_base_cv = cross_validate(rf_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
rf_base.fit(X_train, y_train)
y_pred_rf_b, y_prob_rf_b = evaluate_and_record("Random Forest", "Baseline", rf_base, rf_base_cv)
trained_models["RF_Baseline"] = (rf_base, y_pred_rf_b, y_prob_rf_b)


# ------------------------------------------------------------------------------
# EXPERIMENTAL SETTING 2: HYPERPARAMETER TUNING (5-FOLD CV, REFIT='f1')
# ------------------------------------------------------------------------------
print("\n--- EXPERIMENTAL SETTING 2: MULTI-METRIC GRID SEARCH CV (REFIT='f1') ---")

# 1. Tuned KNN (Pipeline)
knn_pipe = Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier())])
knn_param_grid = {
    'clf__n_neighbors': [5, 9, 13, 17, 21],
    'clf__weights': ['uniform', 'distance'],
    'clf__metric': ['euclidean', 'manhattan']
}
grid_knn = GridSearchCV(knn_pipe, knn_param_grid, cv=cv, scoring=cv_scoring, refit='f1', n_jobs=-1)
grid_knn.fit(X_train, y_train)
knn_best = grid_knn.best_estimator_
y_pred_knn_t, y_prob_knn_t = evaluate_and_record(
    "KNN", "Tuned", knn_best, grid_knn.cv_results_, grid_knn.best_index_
)
trained_models["KNN_Tuned"] = (knn_best, y_pred_knn_t, y_prob_knn_t)
print(f"           Best KNN Params: {grid_knn.best_params_} | Best CV F1 (best_score_): {grid_knn.best_score_:.4f}")

# 2. Tuned Logistic Regression (Pipeline)
lr_pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(random_state=42, max_iter=1000))])
lr_param_grid = {
    'clf__C': [0.01, 0.1, 1.0, 10.0],
    'clf__solver': ['liblinear', 'lbfgs'],
    'clf__class_weight': [None, 'balanced']
}
grid_lr = GridSearchCV(lr_pipe, lr_param_grid, cv=cv, scoring=cv_scoring, refit='f1', n_jobs=-1)
grid_lr.fit(X_train, y_train)
lr_best = grid_lr.best_estimator_
y_pred_lr_t, y_prob_lr_t = evaluate_and_record(
    "Logistic Regression", "Tuned", lr_best, grid_lr.cv_results_, grid_lr.best_index_
)
trained_models["LR_Tuned"] = (lr_best, y_pred_lr_t, y_prob_lr_t)
print(f"           Best LR Params:  {grid_lr.best_params_} | Best CV F1 (best_score_): {grid_lr.best_score_:.4f}")

# 3. Tuned Random Forest
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [6, 10, None],
    'min_samples_split': [2, 5],
    'class_weight': [None, 'balanced']
}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), rf_param_grid,
                       cv=cv, scoring=cv_scoring, refit='f1', n_jobs=-1)
grid_rf.fit(X_train, y_train)
rf_best = grid_rf.best_estimator_
y_pred_rf_t, y_prob_rf_t = evaluate_and_record(
    "Random Forest", "Tuned", rf_best, grid_rf.cv_results_, grid_rf.best_index_
)
trained_models["RF_Tuned"] = (rf_best, y_pred_rf_t, y_prob_rf_t)
print(f"           Best RF Params:  {grid_rf.best_params_} | Best CV F1 (best_score_): {grid_rf.best_score_:.4f}")


# ------------------------------------------------------------------------------
# 6. BENCHMARK SUMMARY, THRESHOLD/COST SENSITIVITY & DIAGNOSTIC PLOTS
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: RESULTS SUMMARY, THRESHOLD & COST SENSITIVITY ANALYSIS")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df.to_csv("model_comparison_results.csv", index=False)
print("\n[SUMMARY TABLE: MODEL BENCHMARK COMPARISON]")
print(results_df[['Model', 'Setting', 'CV_F1_Mean', 'CV_AUC_Mean', 'Accuracy',
                  'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC',
                  'Expected_Cost_USD']].to_string(index=False))

# Threshold & Cost Sensitivity Analysis for Tuned LR vs. Tuned RF
threshold_rows = []
for m_label, key in [("Tuned Logistic Regression", "LR_Tuned"), ("Tuned Random Forest", "RF_Tuned")]:
    _, _, y_prob = trained_models[key]
    for thresh in [0.30, 0.40, 0.50, 0.60]:
        y_hat = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_hat).ravel()
        cost = fn * COST_FN + fp * COST_FP
        threshold_rows.append({
            'Model': m_label,
            'Threshold': thresh,
            'Accuracy': accuracy_score(y_test, y_hat),
            'Precision': precision_score(y_test, y_hat, zero_division=0),
            'Recall': recall_score(y_test, y_hat, zero_division=0),
            'F1-Score': f1_score(y_test, y_hat, zero_division=0),
            'TP': tp,
            'FN': fn,
            'FP': fp,
            'Expected_Cost_USD': cost
        })

threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv("threshold_cost_analysis.csv", index=False)
print(f"\n[THRESHOLD & COST ANALYSIS] (FN = ${COST_FN}, FP = ${COST_FP}; Dummy Cost = ${374 * COST_FN:,})")
print(threshold_df.to_string(index=False))

# Figure 5: Confusion Matrices Comparison (Baseline vs. F1-Tuned)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
models_to_plot = [
    ("KNN (Baseline)", "KNN_Baseline"),
    ("Logistic Reg (Baseline)", "LR_Baseline"),
    ("Random Forest (Baseline)", "RF_Baseline"),
    ("KNN (Tuned - F1)", "KNN_Tuned"),
    ("Logistic Reg (Tuned - F1)", "LR_Tuned"),
    ("Random Forest (Tuned - F1)", "RF_Tuned")
]

for idx, (title, key) in enumerate(models_to_plot):
    row, col = idx // 3, idx % 3
    _, y_pred, _ = trained_models[key]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[row, col],
                annot_kws={'size': 12, 'weight': 'bold'})
    axes[row, col].set_title(title, fontsize=12, weight='bold')
    axes[row, col].set_xlabel("Predicted Label", fontsize=10)
    axes[row, col].set_ylabel("Actual Label", fontsize=10)
    axes[row, col].set_xticklabels(['No Churn (0)', 'Churn (1)'])
    axes[row, col].set_yticklabels(['No Churn (0)', 'Churn (1)'])

plt.suptitle("Figure 5: Confusion Matrix Comparison Across Baseline & F1-Tuned Models", fontsize=14, weight='bold')
plt.savefig("figures/fig5_confusion_matrices.png", dpi=300)
plt.close()
print("      [Saved] figures/fig5_confusion_matrices.png")

# Figure 6: Side-by-Side ROC Curves & Precision-Recall Curves
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
curve_styles = {
    'KNN_Baseline': ('#55A868', '--', 'KNN (Baseline)'),
    'LR_Baseline': ('#4C72B0', '--', 'Logistic Regression (Baseline)'),
    'RF_Baseline': ('#C44E52', '--', 'Random Forest (Baseline)'),
    'KNN_Tuned': ('#2ca02c', '-', 'KNN (Tuned)'),
    'LR_Tuned': ('#1f77b4', '-', 'Logistic Regression (Tuned)'),
    'RF_Tuned': ('#d62728', '-', 'Random Forest (Tuned)')
}

# Panel A: ROC Curves
for key, (color, ls, label) in curve_styles.items():
    _, _, y_prob = trained_models[key]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, label=f"{label} (AUC = {auc_val:.4f})", color=color, linestyle=ls, lw=2)
axes[0].plot([0, 1], [0, 1], 'k:', lw=1.5, label='Dummy / Chance (AUC = 0.5000)')
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.04])
axes[0].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
axes[0].set_ylabel("True Positive Rate (Recall)", fontsize=11)
axes[0].set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12, weight='bold')
axes[0].legend(loc="lower right", fontsize=8.8)

# Panel B: Precision-Recall Curves
for key, (color, ls, label) in curve_styles.items():
    _, _, y_prob = trained_models[key]
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
    ap_val = average_precision_score(y_test, y_prob)
    axes[1].plot(rec_curve, prec_curve, label=f"{label} (PR-AUC = {ap_val:.4f})", color=color, linestyle=ls, lw=2)
axes[1].axhline(y_test.mean(), color='k', linestyle=':', lw=1.5, label=f'Dummy Prevalence ({y_test.mean():.4f})')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.04])
axes[1].set_xlabel("Recall (Sensitivity)", fontsize=11)
axes[1].set_ylabel("Precision", fontsize=11)
axes[1].set_title("Precision-Recall (PR) Curves", fontsize=12, weight='bold')
axes[1].legend(loc="lower left", fontsize=8.8)

plt.suptitle("Figure 6: ROC and Precision-Recall Curves Across Models & Settings", fontsize=14, weight='bold')
plt.savefig("figures/fig6_roc_and_pr_curves.png", dpi=300)
plt.close()
print("      [Saved] figures/fig6_roc_and_pr_curves.png")


# ------------------------------------------------------------------------------
# 7. TASK 3: GINI vs. PERMUTATION IMPORTANCE & EQUALIZED ODDS FAIRNESS AUDIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 3: EXPLAINABILITY (GINI vs. PERMUTATION) & FAIRNESS AUDIT")
print("=" * 80)

# 7.1 Gini Feature Importance vs. Unbiased Test-Set Permutation Importance
rf_best_model = trained_models["RF_Tuned"][0]
gini_df = pd.DataFrame({
    'Feature': X.columns,
    'Gini_Importance': rf_best_model.feature_importances_
}).sort_values(by='Gini_Importance', ascending=False).head(10)

perm_result = permutation_importance(
    rf_best_model, X_test, y_test, n_repeats=15, random_state=42, scoring='roc_auc', n_jobs=-1
)
perm_df = pd.DataFrame({
    'Feature': X.columns,
    'Perm_Mean': perm_result.importances_mean,
    'Perm_Std': perm_result.importances_std
}).sort_values(by='Perm_Mean', ascending=False).head(10)

print("\n[XAI] Top 10 Features — Gini (MDI):")
print(gini_df.to_string(index=False))
print("\n[XAI] Top 10 Features — Test-Set Permutation Importance (ROC-AUC Drop, 15 repeats):")
print(perm_df.to_string(index=False))

# Figure 7: Side-by-Side Gini vs. Permutation Importance
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

sns.barplot(x='Gini_Importance', y='Feature', hue='Feature', data=gini_df,
            ax=axes[0], palette='viridis', legend=False)
axes[0].set_title("Gini Importance (Mean Decrease in Impurity)", fontsize=12, weight='bold')
axes[0].set_xlabel("Gini Impurity Reduction", fontsize=11)
axes[0].set_ylabel("Feature Name", fontsize=11)

y_pos = np.arange(len(perm_df))
colors_perm = sns.color_palette('magma', len(perm_df))
axes[1].barh(y_pos, perm_df['Perm_Mean'], xerr=perm_df['Perm_Std'],
             color=colors_perm, capsize=3, alpha=0.9)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(perm_df['Feature'])
axes[1].invert_yaxis()
axes[1].set_title("Test-Set Permutation Importance (15 Repeats)", fontsize=12, weight='bold')
axes[1].set_xlabel("Mean ROC-AUC Decrease (± 1 SD)", fontsize=11)
axes[1].set_ylabel("")

plt.suptitle("Figure 7: Gini vs. Permutation Feature Importance (Tuned Random Forest)", fontsize=14, weight='bold')
plt.savefig("figures/fig7_feature_importance.png", dpi=300)
plt.close()
print("      [Saved] figures/fig7_feature_importance.png")

# 7.2 AI Ethics: Demographic Parity & Equalized Odds (TPR & FPR) Subgroup Audit
print("\n[ETHICS AUDIT] Evaluating Demographic Parity & Equalized Odds (Tuned RF)...")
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

print("\nDemographic Fairness & Equalized Odds Audit (Senior Citizen Status):")
print(senior_stats.to_string(index=False))
print("\nDemographic Fairness & Equalized Odds Audit (Gender):")
print(gender_stats.to_string(index=False))

# Figure 8: Fairness Audit Visualization (Actual, Predicted, TPR & FPR — no clipping/overlap)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
metric_cols = ['Actual_Churn_Rate', 'Predicted_Churn_Rate', 'TPR_Recall', 'FPR']
metric_labels = {
    'Actual_Churn_Rate': 'Actual Churn',
    'Predicted_Churn_Rate': 'Predicted Churn',
    'TPR_Recall': 'TPR (Recall)',
    'FPR': 'FPR'
}
bar_palette = ['#4C72B0', '#C44E52', '#55A868', '#DD8452']

for ax, stats_df, col, xlabel, title in [
    (axes[0], senior_stats, 'SeniorCitizen', 'Senior Citizen Status', 'Fairness Metrics by Senior Citizen Status'),
    (axes[1], gender_stats, 'gender', 'Gender', 'Fairness Metrics by Gender')
]:
    melted = stats_df.melt(id_vars=col, value_vars=metric_cols, var_name='Metric', value_name='Rate')
    melted['Metric'] = melted['Metric'].replace(metric_labels)
    sns.barplot(x=col, y='Rate', hue='Metric', data=melted, ax=ax, palette=bar_palette)
    ax.set_title(title, fontsize=12, weight='bold')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Proportion / Rate", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.legend(title="", loc="upper left", ncol=2, frameon=True, fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt=lambda v: f"{v * 100:.1f}%", padding=3, fontsize=8.5, weight='bold')

plt.suptitle("Figure 8: AI Ethics — Demographic Parity & Equalized Odds Audit (Tuned RF)", fontsize=14, weight='bold')
plt.savefig("figures/fig8_ethics_fairness_audit.png", dpi=300)
plt.close()
print("      [Saved] figures/fig8_ethics_fairness_audit.png")

print("\n" + "=" * 80)
print("MACHINE LEARNING PIPELINE COMPLETED SUCCESSFULLY!")
print("Figures saved in 'figures/' | Metrics saved in 'model_comparison_results.csv'")
print("and 'threshold_cost_analysis.csv'.")
print("=" * 80)
```
