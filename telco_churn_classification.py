"""
================================================================================
MACHINE LEARNING COURSEWORK: BINARY CLASSIFICATION FOR TELCO CUSTOMER CHURN
================================================================================
Student: Dinushi Hasangika (Python 3.14.3 / scikit-learn 1.9.0)
Dataset: Telco Customer Churn (IBM Sample Dataset via Kaggle)
Models: Dummy (No-Action & Flag-All), KNN, Logistic Regression, Random Forest
Tasks Covered:
  - Task 1: Data Quality Audit, Mann-Whitney U, Chi-Square/Cramer's V & EDA
  - Task 2: Leakage-Free Pipelines, 5-Fold Stratified CV, Expanded F1 Tuning,
            Paired Bootstrap Tests, OOF Cost Thresholding & Sensitivity,
            Top-K Lift, 70/30 Split Check & Isotonic Calibration
  - Task 3: Gini vs. Permutation Importance, LR Standardized Odds Ratios,
            Bootstrap Fairness Audit (95% CI), Protected-Attribute Ablation,
            and OOF Equal-FPR Per-Group Post-Processing Mitigation
================================================================================
"""

import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# 1. SETUP OUTPUT DIRECTORIES, COST MODEL & VISUALIZATION STYLE
# ------------------------------------------------------------------------------
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 10.5, "figure.autolayout": True})

# Corrected 10:1 cost model (grounded in ~$70 median monthly bill):
# Every flagged customer (TP + FP) receives a $50 offer; each missed churner
# (FN) forfeits $500 (assuming full retention on flagged churners).
COST_FN = 500
COST_OFFER = 50

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def compute_cost(y_true, y_pred):
    """Return total business cost 500*FN + 50*(TP + FP) and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(fn * COST_FN + (tp + fp) * COST_OFFER)
    return total_cost, (int(tn), int(fp), int(fn), int(tp))


print("=" * 80)
print("STARTING TELCO CUSTOMER CHURN MACHINE LEARNING PIPELINE")
print("=" * 80)

# ------------------------------------------------------------------------------
# 2. LOAD DATASET (WITH AUTO-DOWNLOAD FALLBACK FOR CLEAN ENVIRONMENTS)
# ------------------------------------------------------------------------------
data_path = "Telco-Customer-Churn.csv"
if not os.path.exists(data_path):
    urllib.request.urlretrieve(DATA_URL, data_path)
    print(f"[INFO] Downloaded '{data_path}' from IBM sample repository.")

df = pd.read_csv(data_path)
print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} attributes.")

# ------------------------------------------------------------------------------
# 3. TASK 1: DATA QUALITY AUDIT, CRAMER'S V & EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 1: DATA QUALITY AUDIT & EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# 3.1 Duplicate & missing value checks
exact_dups = int(df.duplicated().sum())
feature_dups = int(df.drop(columns=["customerID"]).duplicated().sum())
explicit_nulls = int(df.isnull().sum().sum())
blank_tc = int((df["TotalCharges"].str.strip() == "").sum())

print(f"[AUDIT] Exact duplicates: {exact_dups} | Feature duplicates: {feature_dups}")
print(f"[AUDIT] Explicit NaNs: {explicit_nulls} | Blank TotalCharges: {blank_tc}")

# Coerce TotalCharges to float64 and impute the 11 tenure=0 entries with 0.0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

# 3.2 Numerical vs. categorical split & 1.5*IQR outlier inspection
continuous_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
numeric_cols = ["SeniorCitizen"] + continuous_cols
cat_cols_raw = (
    df.drop(columns=["customerID", "Churn"])
    .select_dtypes(exclude=[np.number])
    .columns.tolist()
)
print(f"[AUDIT] Predictors: {len(numeric_cols)} numeric, {len(cat_cols_raw)} categorical")

for col in continuous_cols:
    q1, med, q3 = df[col].quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    g1 = df.loc[df["Churn"] == "Yes", col]
    g0 = df.loc[df["Churn"] == "No", col]
    u_stat, u_p = mannwhitneyu(g1, g0, alternative="two-sided")
    print(
        f"        {col:15s} | Med:{med:7.2f} | Outliers:{n_out} | "
        f"MW-U={u_stat:,.0f}, p={u_p:.2e}"
    )

# 3.3 Chi-square & Cramer's V for categorical predictors vs. Churn
cramer_rows = []
for col in cat_cols_raw:
    ct = pd.crosstab(df[col], df["Churn"])
    chi2, p_val, _, _ = chi2_contingency(ct)
    n_tot = ct.values.sum()
    k_dim = min(ct.shape) - 1
    cramer_v = float(np.sqrt(chi2 / (n_tot * k_dim)))
    cramer_rows.append({"Feature": col, "Cramers_V": cramer_v, "Chi2": chi2, "p": p_val})

cramer_df = pd.DataFrame(cramer_rows).sort_values("Cramers_V", ascending=False)
print("\n[EDA] Top 6 Categorical Associations with Churn (Chi-Square & Cramer's V):")
print(cramer_df.head(6).to_string(index=False))

# Figure 1: Target class distribution (integer bar labels)
plt.figure(figsize=(7, 4.8))
ax = sns.countplot(
    x="Churn", hue="Churn", data=df, palette=["#4C72B0", "#C44E52"], legend=False
)
plt.title("Figure 1: Target Class Distribution (Customer Churn)", weight="bold")
plt.xlabel("Churn Status")
plt.ylabel("Customer Count")
for patch in ax.patches:
    h = int(round(patch.get_height()))
    pct = 100.0 * h / len(df)
    ax.annotate(
        f"{h} ({pct:.1f}%)",
        (patch.get_x() + patch.get_width() / 2.0, h / 2.0),
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=11,
    )
plt.savefig("figures/fig1_churn_distribution.png", dpi=300)
plt.close()

# Figure 2: Contract structure & bounded tenure KDE (cut=0 prevents negative tail)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
sns.countplot(
    x="Contract", hue="Churn", data=df, ax=axes[0], palette=["#4C72B0", "#C44E52"]
)
axes[0].set_title("Churn Distribution by Contract Type", weight="bold")
axes[0].set_xlabel("Contract Type")
axes[0].set_ylabel("Number of Customers")

sns.kdeplot(
    data=df,
    x="tenure",
    hue="Churn",
    fill=True,
    common_norm=False,
    cut=0,
    palette=["#4C72B0", "#C44E52"],
    ax=axes[1],
    alpha=0.5,
)
axes[1].set_title("Customer Tenure Density by Churn (Bounded 0-72)", weight="bold")
axes[1].set_xlabel("Tenure (Months)")
axes[1].set_ylabel("Density")
axes[1].set_xlim(0, 72)

plt.suptitle(
    "Figure 2: Impact of Contract Structure and Customer Tenure on Churn",
    fontsize=13,
    weight="bold",
)
plt.savefig("figures/fig2_contract_and_tenure_churn.png", dpi=300)
plt.close()

# Figure 3: Monthly charges boxplot & key categorical churn rates with Cramer's V
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
sns.boxplot(
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    data=df,
    ax=axes[0],
    palette=["#4C72B0", "#C44E52"],
    legend=False,
)
axes[0].set_title("Monthly Charges vs. Churn Status", weight="bold")
axes[0].set_xlabel("Churn Status")
axes[0].set_ylabel("Monthly Charges ($)")

v_map = dict(zip(cramer_df["Feature"], cramer_df["Cramers_V"]))
cat_highlights = [
    (
        "PaymentMethod",
        "Electronic check",
        f"Electronic Check (V={v_map['PaymentMethod']:.2f})",
    ),
    ("Contract", "Month-to-month", f"Month-to-Month (V={v_map['Contract']:.2f})"),
    ("InternetService", "Fiber optic", f"Fiber Optic (V={v_map['InternetService']:.2f})"),
    ("OnlineSecurity", "No", f"No Online Security (V={v_map['OnlineSecurity']:.2f})"),
    ("TechSupport", "No", f"No Tech Support (V={v_map['TechSupport']:.2f})"),
    ("PaperlessBilling", "Yes", f"Paperless Billing (V={v_map['PaperlessBilling']:.2f})"),
    ("OnlineSecurity", "Yes", "Has Online Security"),
    ("TechSupport", "Yes", "Has Tech Support"),
    ("PaymentMethod", "Credit card (automatic)", "Auto Credit Card"),
    ("Contract", "Two year", "Two-Year Contract"),
]
rate_rows = []
for col, val, lbl in cat_highlights:
    rate = float((df.loc[df[col] == val, "Churn"] == "Yes").mean())
    rate_rows.append({"Category": lbl, "Churn_Rate": rate})
rate_df = pd.DataFrame(rate_rows)

bar_cols = ["#C44E52" if r >= 0.30 else "#4C72B0" for r in rate_df["Churn_Rate"]]
axes[1].barh(rate_df["Category"], rate_df["Churn_Rate"] * 100.0, color=bar_cols)
axes[1].invert_yaxis()
axes[1].set_xlim(0, 54)
axes[1].set_xlabel("Churn Rate (%)")
axes[1].set_title("Churn Rates Across Key Categories (with Cramer's V)", weight="bold")
for idx, val in enumerate(rate_df["Churn_Rate"] * 100.0):
    axes[1].text(val + 0.8, idx, f"{val:.1f}%", va="center", fontsize=9.2, weight="bold")

plt.suptitle(
    "Figure 3: Financial Burden and Categorical Churn Drivers (Chi-Square p < 0.001)",
    fontsize=13,
    weight="bold",
)
plt.savefig("figures/fig3_charges_and_categorical_churn.png", dpi=300)
plt.close()

# Figure 4: Numerical correlation heatmap
corr_df = df[numeric_cols].copy()
corr_df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
corr_matrix = corr_df.corr()

plt.figure(figsize=(7.8, 5.6))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.8,
    cbar_kws={"shrink": 0.85, "label": "Pearson Correlation (r)"},
)
plt.title("Figure 4: Correlation Heatmap of Numerical Features and Churn", weight="bold")
plt.xticks(rotation=25, ha="right")
plt.yticks(rotation=0)
plt.savefig("figures/fig4_correlation_heatmap.png", dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# 4. TASK 2: PREPROCESSING & LEAKAGE-FREE SPLIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 2: PREPROCESSING, EXPANDED F1 TUNING & OOF THRESHOLDING")
print("=" * 80)

df_clean = df.drop(columns=["customerID"]).copy()
df_clean["Churn"] = df_clean["Churn"].map({"No": 0, "Yes": 1})
cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()
df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True, dtype=int)

X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[SPLIT] Stratified 80/20: X_train={X_train.shape}, X_test={X_test.shape}")

# ------------------------------------------------------------------------------
# 5. TASK 2: BASELINES & EXPANDED-GRID F1 TUNING (LEAKAGE-FREE PIPELINES)
# ------------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scoring = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"}

results = []
trained_models = {}


def evaluate_model(name, setting, est, cv_res, best_idx=None):
    """Score estimator on CV and hold-out X_test at default 0.50 cutoff."""
    y_pred = est.predict(X_test)
    y_prob = est.predict_proba(X_test)[:, 1]
    cost, (tn, fp, fn, tp) = compute_cost(y_test, y_pred)

    if best_idx is not None:
        cv_f1_m = float(cv_res["mean_test_f1"][best_idx])
        cv_f1_s = float(cv_res["std_test_f1"][best_idx])
        cv_auc_m = float(cv_res["mean_test_roc_auc"][best_idx])
        cv_auc_s = float(cv_res["std_test_roc_auc"][best_idx])
    else:
        cv_f1_m = float(cv_res["test_f1"].mean())
        cv_f1_s = float(cv_res["test_f1"].std())
        cv_auc_m = float(cv_res["test_roc_auc"].mean())
        cv_auc_s = float(cv_res["test_roc_auc"].std())

    row = {
        "Model": name,
        "Setting": setting,
        "CV_F1_Mean": cv_f1_m,
        "CV_F1_Std": cv_f1_s,
        "CV_AUC_Mean": cv_auc_m,
        "CV_AUC_Std": cv_auc_s,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
        "Brier": brier_score_loss(y_test, y_prob),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Expected_Cost_USD": cost,
    }
    results.append(row)
    print(
        f"  [{setting:8s}] {name:19s} | CV F1:{cv_f1_m:.4f}+/-{cv_f1_s:.4f} | "
        f"Test F1:{row['F1-Score']:.4f} | AUC:{row['ROC-AUC']:.4f} | "
        f"Brier:{row['Brier']:.4f} | Cost:${cost:,}"
    )
    return y_pred, y_prob


# Setting 1: Trivial Baselines (No-Action & Flag-All) + Default Classifiers
dummy_base = DummyClassifier(strategy="most_frequent")
dummy_cv = cross_validate(dummy_base, X_train, y_train, cv=cv, scoring=cv_scoring)
dummy_base.fit(X_train, y_train)
trained_models["Dummy_Baseline"] = (
    dummy_base,
    *evaluate_model("Dummy (No Action)", "Baseline", dummy_base, dummy_cv),
)

dummy_all = DummyClassifier(strategy="constant", constant=1)
dummy_all_cv = cross_validate(dummy_all, X_train, y_train, cv=cv, scoring=cv_scoring)
dummy_all.fit(X_train, y_train)
trained_models["Dummy_FlagAll"] = (
    dummy_all,
    *evaluate_model("Dummy (Flag All)", "Baseline", dummy_all, dummy_all_cv),
)

knn_base = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())])
knn_b_cv = cross_validate(
    knn_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1
)
knn_base.fit(X_train, y_train)
trained_models["KNN_Baseline"] = (
    knn_base,
    *evaluate_model("KNN", "Baseline", knn_base, knn_b_cv),
)

lr_base = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42, max_iter=1000)),
    ]
)
lr_b_cv = cross_validate(lr_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
lr_base.fit(X_train, y_train)
trained_models["LR_Baseline"] = (
    lr_base,
    *evaluate_model("Logistic Regression", "Baseline", lr_base, lr_b_cv),
)

rf_base = RandomForestClassifier(random_state=42)
rf_b_cv = cross_validate(rf_base, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
rf_base.fit(X_train, y_train)
trained_models["RF_Baseline"] = (
    rf_base,
    *evaluate_model("Random Forest", "Baseline", rf_base, rf_b_cv),
)

# Setting 2: Expanded-grid multi-metric tuning (refit='f1') — interior optima
knn_grid = {
    "clf__n_neighbors": [5, 9, 13, 17, 21, 25, 31, 41, 51],
    "clf__weights": ["uniform", "distance"],
    "clf__metric": ["euclidean", "manhattan"],
}
grid_knn = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
    knn_grid,
    cv=cv,
    scoring=cv_scoring,
    refit="f1",
    n_jobs=-1,
).fit(X_train, y_train)
trained_models["KNN_Tuned"] = (
    grid_knn.best_estimator_,
    *evaluate_model(
        "KNN",
        "Tuned",
        grid_knn.best_estimator_,
        grid_knn.cv_results_,
        grid_knn.best_index_,
    ),
)
print(f"    Best KNN: {grid_knn.best_params_} | best_score_={grid_knn.best_score_:.4f}")

lr_grid = {
    "clf__C": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
    "clf__solver": ["liblinear", "lbfgs"],
    "clf__class_weight": [None, "balanced"],
}
grid_lr = GridSearchCV(
    Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    ),
    lr_grid,
    cv=cv,
    scoring=cv_scoring,
    refit="f1",
    n_jobs=-1,
).fit(X_train, y_train)
trained_models["LR_Tuned"] = (
    grid_lr.best_estimator_,
    *evaluate_model(
        "Logistic Regression",
        "Tuned",
        grid_lr.best_estimator_,
        grid_lr.cv_results_,
        grid_lr.best_index_,
    ),
)
print(f"    Best LR:  {grid_lr.best_params_} | best_score_={grid_lr.best_score_:.4f}")

rf_grid = {
    "n_estimators": [100, 200],
    "max_depth": [6, 8, 10, 14, None],
    "min_samples_split": [2, 5, 10],
    "class_weight": [None, "balanced"],
}
grid_rf = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_grid,
    cv=cv,
    scoring=cv_scoring,
    refit="f1",
    n_jobs=-1,
).fit(X_train, y_train)
trained_models["RF_Tuned"] = (
    grid_rf.best_estimator_,
    *evaluate_model(
        "Random Forest",
        "Tuned",
        grid_rf.best_estimator_,
        grid_rf.cv_results_,
        grid_rf.best_index_,
    ),
)
print(f"    Best RF:  {grid_rf.best_params_} | best_score_={grid_rf.best_score_:.4f}")

results_df = pd.DataFrame(results)
results_df.to_csv("model_comparison_results.csv", index=False)

# Secondary 70/30 stratified split stability check
X_tr70, X_te30, y_tr70, y_te30 = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
lr_70 = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=grid_lr.best_params_["clf__C"],
                solver=grid_lr.best_params_["clf__solver"],
                class_weight=grid_lr.best_params_["clf__class_weight"],
                random_state=42,
                max_iter=1000,
            ),
        ),
    ]
).fit(X_tr70, y_tr70)
rf_70 = RandomForestClassifier(**grid_rf.best_params_, random_state=42).fit(
    X_tr70, y_tr70
)
print(
    f"\n[70/30 CHECK] LR F1={f1_score(y_te30, lr_70.predict(X_te30)):.4f} "
    f"AUC={roc_auc_score(y_te30, lr_70.predict_proba(X_te30)[:, 1]):.4f} | "
    f"RF F1={f1_score(y_te30, rf_70.predict(X_te30)):.4f} "
    f"AUC={roc_auc_score(y_te30, rf_70.predict_proba(X_te30)[:, 1]):.4f}"
)

# ------------------------------------------------------------------------------
# 6. LEAKAGE-FREE OUT-OF-FOLD THRESHOLD SELECTION (0.10-0.60) & DIAGNOSTICS
# ------------------------------------------------------------------------------
thresholds = np.round(np.arange(0.10, 0.61, 0.05), 2)
dummy_noact_cost = int(y_test.sum()) * COST_FN
dummy_all_cost = len(y_test) * COST_OFFER
oof_rows = []
oof_best_t = {}
oof_probs_cache = {}
test_opt_rows = []

for label, key in [("Tuned LR", "LR_Tuned"), ("Tuned RF", "RF_Tuned")]:
    est = trained_models[key][0]
    oof_p = cross_val_predict(
        est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    oof_probs_cache[key] = oof_p

    best_t, best_cost = 0.50, 10**12
    for t in thresholds:
        y_oof_hat = (oof_p >= t).astype(int)
        c_oof, (tn, fp, fn, tp) = compute_cost(y_train, y_oof_hat)
        oof_rows.append(
            {
                "Model": label,
                "Threshold": t,
                "OOF_Precision": precision_score(y_train, y_oof_hat, zero_division=0),
                "OOF_Recall": recall_score(y_train, y_oof_hat, zero_division=0),
                "OOF_F1": f1_score(y_train, y_oof_hat, zero_division=0),
                "OOF_Cost_Per_Cust": c_oof / len(y_train),
                "OOF_Total_Cost": c_oof,
            }
        )
        if c_oof < best_cost:
            best_cost, best_t = c_oof, float(t)

    oof_best_t[key] = best_t
    # Freeze OOF-selected threshold t* and evaluate ONCE on unseen X_test
    test_p = trained_models[key][2]
    y_te_hat = (test_p >= best_t).astype(int)
    c_test, (tn, fp, fn, tp) = compute_cost(y_test, y_te_hat)
    test_opt_rows.append(
        {
            "Model": label,
            "OOF_Selected_t": best_t,
            "Test_Acc": accuracy_score(y_test, y_te_hat),
            "Test_Prec": precision_score(y_test, y_te_hat, zero_division=0),
            "Test_Rec": recall_score(y_test, y_te_hat, zero_division=0),
            "Test_F1": f1_score(y_test, y_te_hat, zero_division=0),
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "Test_Cost_USD": c_test,
            "Cost_Per_Cust": c_test / len(y_test),
        }
    )

pd.DataFrame(oof_rows).to_csv("oof_threshold_curve.csv", index=False)
test_opt_df = pd.DataFrame(test_opt_rows)
test_opt_df.to_csv("threshold_cost_analysis.csv", index=False)

print(
    f"\n[OOF THRESHOLD OPTIMIZATION] No-Action=${dummy_noact_cost:,} | "
    f"Flag-All=${dummy_all_cost:,}"
)
print(test_opt_df.to_string(index=False))

# 6.2 Paired Bootstrap (2,000 resamples): Tuned RF vs. Tuned LR
rng_b = np.random.default_rng(42)
yt_np = y_test.values
p_lr_np = trained_models["LR_Tuned"][2]
p_rf_np = trained_models["RF_Tuned"][2]
t_lr_star = oof_best_t["LR_Tuned"]
t_rf_star = oof_best_t["RF_Tuned"]
b_f1, b_auc, b_cost = [], [], []
for _ in range(2000):
    bi = rng_b.integers(0, len(yt_np), size=len(yt_np))
    yb = yt_np[bi]
    if yb.sum() == 0 or yb.sum() == len(yb):
        continue
    plb, prb = p_lr_np[bi], p_rf_np[bi]
    b_f1.append(
        f1_score(yb, (prb >= 0.5).astype(int)) - f1_score(yb, (plb >= 0.5).astype(int))
    )
    b_auc.append(roc_auc_score(yb, prb) - roc_auc_score(yb, plb))
    pred_lr_b = (plb >= t_lr_star).astype(int)
    pred_rf_b = (prb >= t_rf_star).astype(int)
    fn_lr = int(((yb == 1) & (pred_lr_b == 0)).sum())
    fn_rf = int(((yb == 1) & (pred_rf_b == 0)).sum())
    c_lr_b = fn_lr * COST_FN + int(pred_lr_b.sum()) * COST_OFFER
    c_rf_b = fn_rf * COST_FN + int(pred_rf_b.sum()) * COST_OFFER
    b_cost.append(c_lr_b - c_rf_b)

print("\n[PAIRED BOOTSTRAP (2,000 RESAMPLES): TUNED RF vs. TUNED LR]")
for lbl_b, arr_b in [
    ("RF - LR F1 @0.50", np.array(b_f1)),
    ("RF - LR ROC-AUC ", np.array(b_auc)),
    ("LR@t* - RF@t* $ ", np.array(b_cost)),
]:
    lo, hi = np.percentile(arr_b, [2.5, 97.5])
    p2 = 2.0 * min(float((arr_b <= 0).mean()), float((arr_b >= 0).mean()))
    print(
        f"  {lbl_b}: mean={arr_b.mean():+.4f} | "
        f"95% CI=[{lo:+.4f}, {hi:+.4f}] | p={p2:.3f}"
    )

# 6.3 Capped-Outreach Lift (Top 5%, 10%, 20%) & High-Score Range Check
print(
    f"\n[SCORE RANGE] Tuned LR max P={p_lr_np.max():.4f} (n>0.85: "
    f"{int((p_lr_np > 0.85).sum())}) | Tuned RF max P={p_rf_np.max():.4f} "
    f"(n>0.85: {int((p_rf_np > 0.85).sum())})"
)
base_rate = float(yt_np.mean())
for m_lbl, probs_m in [("Tuned LR", p_lr_np), ("Tuned RF", p_rf_np)]:
    order = np.argsort(-probs_m)
    for frac in (0.05, 0.10, 0.20):
        k_top = int(round(len(yt_np) * frac))
        cut_k = float(probs_m[order[k_top - 1]])
        prec_k = float(yt_np[order[:k_top]].mean())
        rec_k = float(yt_np[order[:k_top]].sum() / yt_np.sum())
        print(
            f"  {m_lbl} Top {int(frac * 100):2d}% (n={k_top:3d}, P>={cut_k:.3f}): "
            f"Prec={prec_k:.1%}, Rec={rec_k:.1%}, Lift={prec_k / base_rate:.2f}x"
        )

# 6.4 5-Fold Isotonic Calibration Check & Bayes-Cutoff Sanity Check (50/500 = 0.10)
cal_lr_est = CalibratedClassifierCV(
    trained_models["LR_Tuned"][0], method="isotonic", cv=5
)
cal_rf_est = CalibratedClassifierCV(
    trained_models["RF_Tuned"][0], method="isotonic", cv=5
)
cal_grid = np.round(np.arange(0.05, 0.51, 0.05), 2)
for c_lbl, c_est in [("Calibrated LR", cal_lr_est), ("Calibrated RF", cal_rf_est)]:
    c_oof = cross_val_predict(
        c_est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    t_cal_best, c_cal_best = min(
        ((t, compute_cost(y_train, (c_oof >= t).astype(int))[0]) for t in cal_grid),
        key=lambda z: z[1],
    )
    c_est.fit(X_train, y_train)
    p_te_c = c_est.predict_proba(X_test)[:, 1]
    c_te_val, _ = compute_cost(y_test, (p_te_c >= t_cal_best).astype(int))
    print(
        f"  [{c_lbl}] OOF best t*={t_cal_best:.2f} "
        f"(${c_cal_best / len(y_train):.2f}/cust) | Test Cost=${c_te_val:,}"
    )

p_lr_cal = cal_lr_est.predict_proba(X_test)[:, 1]
p_rf_cal = cal_rf_est.predict_proba(X_test)[:, 1]
b_lr_0, b_lr_1 = brier_score_loss(y_test, p_lr_np), brier_score_loss(y_test, p_lr_cal)
b_rf_0, b_rf_1 = brier_score_loss(y_test, p_rf_np), brier_score_loss(y_test, p_rf_cal)
print(
    f"[ISOTONIC BRIER] Tuned LR: {b_lr_0:.4f} -> {b_lr_1:.4f} | "
    f"Tuned RF: {b_rf_0:.4f} -> {b_rf_1:.4f}"
)

# 6.5 Partial-Retention Offer-Success Sensitivity & Break-Even Rate (Tuned LR @ t*)
lr_row = test_opt_df.loc[test_opt_df["Model"] == "Tuned LR"].iloc[0]
tp_lr, fn_lr, fp_lr = int(lr_row["TP"]), int(lr_row["FN"]), int(lr_row["FP"])
be_rate = (COST_OFFER * (tp_lr + fp_lr)) / (COST_FN * tp_lr)
print(f"\n[OFFER-SUCCESS SENSITIVITY] Break-even vs. No-Action: r = {be_rate:.1%}")
for r_val in (0.30, 0.50, 1.00):
    c_r = COST_FN * fn_lr + COST_FN * (1.0 - r_val) * tp_lr + COST_OFFER * (tp_lr + fp_lr)
    sav_r = (dummy_noact_cost - c_r) / dummy_noact_cost * 100.0
    print(f"  r={r_val:.2f}: Tuned LR Cost=${c_r:,.0f} (vs. No-Action: {sav_r:+.1f}%)")

# Figure 5: Confusion matrices comparison (at default 0.50 cutoff)
fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
cm_items = [
    ("KNN (Baseline)", "KNN_Baseline"),
    ("Logistic Reg (Baseline)", "LR_Baseline"),
    ("Random Forest (Baseline)", "RF_Baseline"),
    ("KNN (Tuned, k=31)", "KNN_Tuned"),
    ("Logistic Reg (Tuned, C=0.001)", "LR_Tuned"),
    ("Random Forest (Tuned, d=10)", "RF_Tuned"),
]
for idx, (title, key) in enumerate(cm_items):
    r_i, c_i = idx // 3, idx % 3
    cm = confusion_matrix(y_test, trained_models[key][1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axes[r_i, c_i],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[r_i, c_i].set_title(title, fontsize=11.5, weight="bold")
    axes[r_i, c_i].set_xlabel("Predicted Label")
    axes[r_i, c_i].set_ylabel("Actual Label")
    axes[r_i, c_i].set_xticklabels(["No Churn (0)", "Churn (1)"])
    axes[r_i, c_i].set_yticklabels(["No Churn (0)", "Churn (1)"])

plt.suptitle(
    "Figure 5: Confusion Matrices Across Baseline & F1-Tuned Models (Cutoff 0.50)",
    fontsize=13.5,
    weight="bold",
)
plt.savefig("figures/fig5_confusion_matrices.png", dpi=300)
plt.close()

# Figure 6: 3-Panel Diagnostic Plot — ROC, Precision-Recall & Calibration Curves
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
styles = {
    "KNN_Baseline": ("#55A868", "--", "KNN (Base)"),
    "LR_Baseline": ("#4C72B0", "--", "LR (Base)"),
    "RF_Baseline": ("#C44E52", "--", "RF (Base)"),
    "KNN_Tuned": ("#2ca02c", "-", "KNN (Tuned)"),
    "LR_Tuned": ("#1f77b4", "-", "LR (Tuned)"),
    "RF_Tuned": ("#d62728", "-", "RF (Tuned)"),
}

for key, (col, ls, lbl) in styles.items():
    yp = trained_models[key][2]
    fpr, tpr, _ = roc_curve(y_test, yp)
    axes[0].plot(
        fpr,
        tpr,
        label=f"{lbl} ({roc_auc_score(y_test, yp):.3f})",
        color=col,
        ls=ls,
        lw=1.9,
    )
    pc, rc, _ = precision_recall_curve(y_test, yp)
    axes[1].plot(
        rc,
        pc,
        label=f"{lbl} ({average_precision_score(y_test, yp):.3f})",
        color=col,
        ls=ls,
        lw=1.9,
    )
    if key in ("LR_Baseline", "LR_Tuned", "RF_Baseline", "RF_Tuned"):
        frac_pos, mean_pred = calibration_curve(y_test, yp, n_bins=8, strategy="uniform")
        brier = brier_score_loss(y_test, yp)
        axes[2].plot(
            mean_pred,
            frac_pos,
            marker="o",
            ms=4.5,
            label=f"{lbl} (Brier={brier:.3f})",
            color=col,
            ls=ls,
            lw=1.9,
        )

axes[0].plot([0, 1], [0, 1], "k:", lw=1.4, label="Dummy (0.500)")
axes[0].set_title("ROC Curves (AUC)", weight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right", fontsize=8.3)

axes[1].axhline(
    y_test.mean(), color="k", ls=":", lw=1.4, label=f"Dummy ({y_test.mean():.3f})"
)
axes[1].set_title("Precision-Recall Curves (PR-AUC)", weight="bold")
axes[1].set_xlabel("Recall (Sensitivity)")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left", fontsize=8.3)

frac_lr_cal, mean_lr_cal = calibration_curve(
    y_test, p_lr_cal, n_bins=8, strategy="uniform"
)
axes[2].plot(
    mean_lr_cal,
    frac_lr_cal,
    marker="^",
    ms=4.5,
    label=f"LR (Isotonic, Brier={b_lr_1:.3f})",
    color="#17becf",
    ls="-.",
    lw=1.9,
)
frac_rf_cal, mean_rf_cal = calibration_curve(
    y_test, p_rf_cal, n_bins=8, strategy="uniform"
)
axes[2].plot(
    mean_rf_cal,
    frac_rf_cal,
    marker="s",
    ms=4.5,
    label=f"RF (Isotonic, Brier={b_rf_1:.3f})",
    color="#9467bd",
    ls="-.",
    lw=1.9,
)
axes[2].plot([0, 1], [0, 1], "k:", lw=1.4, label="Perfect Calibration")
axes[2].set_title("Calibration Curves (Reliability)", weight="bold")
axes[2].set_xlabel("Mean Predicted Probability")
axes[2].set_ylabel("Observed Churn Fraction")
axes[2].legend(loc="upper left", fontsize=7.8)

plt.suptitle(
    "Figure 6: ROC, Precision-Recall, and Calibration Diagnostics Across Models",
    fontsize=13.5,
    weight="bold",
)
plt.savefig("figures/fig6_roc_pr_calibration.png", dpi=300)
plt.close()

# Figure 7: OOF Cost-vs-Threshold Curve & Partial-Retention Break-Even Sensitivity
oof_df = pd.DataFrame(oof_rows)
fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9))

for m_lbl, col, mk in [("Tuned LR", "#1f77b4", "o"), ("Tuned RF", "#d62728", "s")]:
    sub = oof_df[oof_df["Model"] == m_lbl]
    axes[0].plot(
        sub["Threshold"],
        sub["OOF_Cost_Per_Cust"],
        marker=mk,
        lw=2.1,
        color=col,
        label=m_lbl,
    )
    b_row = sub.loc[sub["OOF_Cost_Per_Cust"].idxmin()]
    axes[0].scatter(
        [b_row["Threshold"]],
        [b_row["OOF_Cost_Per_Cust"]],
        s=95,
        color=col,
        zorder=5,
        edgecolor="black",
    )
    ann_txt = (
        f"{m_lbl.split()[1]} t*={b_row['Threshold']:.2f}\n"
        f"(${b_row['OOF_Cost_Per_Cust']:.2f})"
    )
    axes[0].annotate(
        ann_txt,
        (b_row["Threshold"], b_row["OOF_Cost_Per_Cust"]),
        xytext=(36, -24) if "LR" in m_lbl else (-32, -28),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        weight="bold",
        color=col,
    )

axes[0].axvspan(0.15, 0.30, color="#d62728", alpha=0.07, label="RF flat band (~$1)")
axes[0].axhline(
    COST_OFFER, color="#555555", ls="--", lw=1.4, label=f"Flag-All (${COST_OFFER}/cust)"
)
axes[0].set_title("Out-of-Fold Cost vs. Threshold (X_train)", weight="bold")
axes[0].set_xlabel("Decision Threshold")
axes[0].set_ylabel("Expected Cost per Customer ($)")
axes[0].set_ylim(34, 72)
axes[0].legend(loc="upper left", fontsize=8.5)

r_grid = np.linspace(0.0, 1.0, 101)
c_lr_r = (COST_FN * fn_lr + COST_FN * (1 - r_grid) * tp_lr + COST_OFFER * (tp_lr + fp_lr))
c_all_r = COST_FN * (1 - r_grid) * int(y_test.sum()) + dummy_all_cost
axes[1].plot(
    r_grid * 100, c_lr_r / 1000, lw=2.2, color="#1f77b4", label="Tuned LR (t*=0.25)"
)
axes[1].plot(
    r_grid * 100,
    c_all_r / 1000,
    lw=1.8,
    color="#777777",
    ls="--",
    label="Flag-All (r-dependent)",
)
axes[1].axhline(
    dummy_noact_cost / 1000, color="#C44E52", ls=":", lw=1.8, label="No-Action ($187k)"
)
axes[1].axvline(be_rate * 100, color="#2ca02c", ls="-.", lw=1.4)
axes[1].scatter(
    [be_rate * 100], [dummy_noact_cost / 1000], s=80, color="#2ca02c", zorder=5
)
axes[1].annotate(
    f"Break-even\nr = {be_rate * 100:.1f}%",
    (be_rate * 100, dummy_noact_cost / 1000),
    xytext=(-78, -34),
    textcoords="offset points",
    fontsize=8.8,
    weight="bold",
    color="#1f7a1f",
)
axes[1].set_title("Partial-Retention Sensitivity on X_test", weight="bold")
axes[1].set_xlabel("Offer Acceptance / Retention Rate r (%)")
axes[1].set_ylabel("Total Test Cost ($ Thousands)")
axes[1].legend(loc="lower left", fontsize=8.5)

plt.suptitle(
    "Figure 7: OOF Cost-Threshold Curve and Partial-Retention Break-Even Analysis",
    fontsize=13,
    weight="bold",
)
plt.savefig("figures/fig7_oof_cost_curve.png", dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# 7. TASK 3: EXPLAINABILITY (RF & LR), FAIRNESS AUDIT, ABLATION & MITIGATION
# ------------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TASK 3: EXPLAINABILITY, BOOTSTRAP FAIRNESS, ABLATION & MITIGATION")
print("=" * 80)

# 7.1 Figure 8: 3-Panel Explainability (RF Gini | RF Permutation | LR Coefs)
rf_best = trained_models["RF_Tuned"][0]
lr_best = trained_models["LR_Tuned"][0]

gini_df = (
    pd.DataFrame({"Feature": X.columns, "Gini": rf_best.feature_importances_})
    .sort_values("Gini", ascending=False)
    .head(10)
)
perm_res = permutation_importance(
    rf_best, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc", n_jobs=-1
)
perm_df = (
    pd.DataFrame(
        {
            "Feature": X.columns,
            "Perm_Mean": perm_res.importances_mean,
            "Perm_Std": perm_res.importances_std,
        }
    )
    .sort_values("Perm_Mean", ascending=False)
    .head(10)
)

lr_coefs = lr_best.named_steps["clf"].coef_[0]
lr_coef_df = pd.DataFrame(
    {"Feature": X.columns, "Coef": lr_coefs, "Odds_Ratio": np.exp(lr_coefs)}
)
lr_coef_df["Abs"] = lr_coef_df["Coef"].abs()
lr_top = lr_coef_df.sort_values("Abs", ascending=False).head(10)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
sns.barplot(
    x="Gini",
    y="Feature",
    hue="Feature",
    data=gini_df,
    ax=axes[0],
    palette="viridis",
    legend=False,
)
axes[0].set_title("RF Gini Importance (MDI)", weight="bold")
axes[0].set_xlabel("Mean Decrease in Impurity")
axes[0].set_ylabel("Feature")

y_pos = np.arange(len(perm_df))
axes[1].barh(
    y_pos,
    perm_df["Perm_Mean"],
    xerr=perm_df["Perm_Std"],
    color=sns.color_palette("magma", len(perm_df)),
    capsize=3,
    alpha=0.9,
)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(perm_df["Feature"])
axes[1].invert_yaxis()
axes[1].set_title("RF Test Permutation (15 Repeats)", weight="bold")
axes[1].set_xlabel("Mean ROC-AUC Drop (+/- 1 SD)")

lr_colors = ["#C44E52" if c > 0 else "#4C72B0" for c in lr_top["Coef"]]
axes[2].barh(lr_top["Feature"], lr_top["Coef"], color=lr_colors)
axes[2].invert_yaxis()
axes[2].axvline(0, color="black", lw=1.0)
axes[2].set_title("Tuned LR Standardized Coefficients", weight="bold")
axes[2].set_xlabel("Log-Odds Coef (+ Increases Churn)")

plt.suptitle(
    "Figure 8: Model Explainability — RF Gini, RF Permutation, and Tuned LR Coefficients",
    fontsize=13.5,
    weight="bold",
)
plt.savefig("figures/fig8_explainability_rf_lr.png", dpi=300)
plt.close()

# 7.2 Bootstrap Fairness Audit (95% CI), Protected-Attribute Ablation & Mitigation
sen_tr = df.loc[X_train.index, "SeniorCitizen"].values
sen_te = df.loc[X_test.index, "SeniorCitizen"].values
gen_te = (df.loc[X_test.index, "gender"].values == "Male").astype(int)


def fairness_bootstrap(y_true_s, y_pred_arr, grp_bin, n_boot=1000, seed=42):
    """Compute subgroup Pred/TPR/FPR rates and 95% bootstrap CIs on gaps (g1 - g0)."""
    rng = np.random.default_rng(seed)
    yt, yp, gr = np.asarray(y_true_s), np.asarray(y_pred_arr), np.asarray(grp_bin)

    def _rates(a, b, g):
        out = {}
        for v in (0, 1):
            m = g == v
            tn, fp, fn, tp = confusion_matrix(a[m], b[m], labels=[0, 1]).ravel()
            out[v] = (
                float(b[m].mean()),
                float(tp / max(tp + fn, 1)),
                float(fp / max(fp + tn, 1)),
            )
        return (
            out[1][0] - out[0][0],
            out[1][1] - out[0][1],
            out[1][2] - out[0][2],
            out,
        )

    dp, dt, dfp, pt = _rates(yt, yp, gr)
    i0, i1 = np.where(gr == 0)[0], np.where(gr == 1)[0]
    boots = []
    for _ in range(n_boot):
        s = np.concatenate(
            [rng.choice(i0, len(i0), replace=True), rng.choice(i1, len(i1), replace=True)]
        )
        boots.append(_rates(yt[s], yp[s], gr[s])[:3])
    b_arr = np.array(boots)
    return {
        "pt": pt,
        "dp": (dp, np.percentile(b_arr[:, 0], [2.5, 97.5])),
        "tpr": (dt, np.percentile(b_arr[:, 1], [2.5, 97.5])),
        "fpr": (dfp, np.percentile(b_arr[:, 2], [2.5, 97.5])),
    }


def calibrate_senior_threshold(oof_probs, y_tr, sen_flags, t_base):
    """Find OOF senior threshold matching Non-Senior FPR (Equalized-FPR mitigation)."""
    m0, m1 = sen_flags == 0, sen_flags == 1
    tn0, fp0, _, _ = confusion_matrix(
        y_tr[m0], (oof_probs[m0] >= t_base).astype(int), labels=[0, 1]
    ).ravel()
    target_fpr = fp0 / max(fp0 + tn0, 1)
    best_ts, best_err = t_base, 1e9
    for ts in np.linspace(t_base, 0.90, 141):
        tn1, fp1, _, _ = confusion_matrix(
            y_tr[m1], (oof_probs[m1] >= ts).astype(int), labels=[0, 1]
        ).ravel()
        err = abs((fp1 / max(fp1 + tn1, 1)) - target_fpr)
        if err < best_err:
            best_err, best_ts = err, float(ts)
    return best_ts


# Evaluate recommended Tuned LR @ t*=0.25 (Before, Ablated, After Mitigation)
t_lr_opt = oof_best_t["LR_Tuned"]
ts_lr = calibrate_senior_threshold(oof_probs_cache["LR_Tuned"], y_train, sen_tr, t_lr_opt)
p_lr_te = trained_models["LR_Tuned"][2]
yp_lr_bef = (p_lr_te >= t_lr_opt).astype(int)
yp_lr_aft = np.where(sen_te == 1, p_lr_te >= ts_lr, p_lr_te >= t_lr_opt).astype(int)

# Protected-attribute ablation (dropping SeniorCitizen and gender_Male)
drop_cols = ["SeniorCitizen", "gender_Male"]
lr_abl = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=grid_lr.best_params_["clf__C"],
                solver=grid_lr.best_params_["clf__solver"],
                class_weight=grid_lr.best_params_["clf__class_weight"],
                random_state=42,
                max_iter=1000,
            ),
        ),
    ]
).fit(X_train.drop(columns=drop_cols), y_train)
p_lr_abl = lr_abl.predict_proba(X_test.drop(columns=drop_cols))[:, 1]
yp_lr_abl = (p_lr_abl >= t_lr_opt).astype(int)

# Evaluate Tuned RF @ 0.50 (Before, Ablated, After Mitigation)
ts_rf = calibrate_senior_threshold(oof_probs_cache["RF_Tuned"], y_train, sen_tr, 0.50)
p_rf_te = trained_models["RF_Tuned"][2]
yp_rf_bef = (p_rf_te >= 0.50).astype(int)
yp_rf_aft = np.where(sen_te == 1, p_rf_te >= ts_rf, p_rf_te >= 0.50).astype(int)

rf_abl = RandomForestClassifier(**grid_rf.best_params_, random_state=42).fit(
    X_train.drop(columns=drop_cols), y_train
)
yp_rf_abl = rf_abl.predict(X_test.drop(columns=drop_cols))

fairness_summary = []
for desc, yp_arr in [
    (f"Tuned LR @ t*={t_lr_opt:.2f} (Before)", yp_lr_bef),
    (f"Tuned LR @ t*={t_lr_opt:.2f} (Ablated)", yp_lr_abl),
    (f"Tuned LR (Mitigated, t_sen={ts_lr:.2f})", yp_lr_aft),
    ("Tuned RF @ 0.50 (Before)", yp_rf_bef),
    ("Tuned RF @ 0.50 (Ablated)", yp_rf_abl),
    (f"Tuned RF (Mitigated, t_sen={ts_rf:.2f})", yp_rf_aft),
]:
    fb = fairness_bootstrap(y_test, yp_arr, sen_te)
    c_val, _ = compute_cost(y_test, yp_arr)
    f1_val = f1_score(y_test, yp_arr)
    fairness_summary.append(
        {
            "Configuration": desc,
            "F1": f1_val,
            "Cost_USD": c_val,
            "Pred_Gap_pp": fb["dp"][0] * 100.0,
            "TPR_Gap_pp": fb["tpr"][0] * 100.0,
            "FPR_Gap_pp": fb["fpr"][0] * 100.0,
            "FPR_CI_Low": fb["fpr"][1][0] * 100.0,
            "FPR_CI_High": fb["fpr"][1][1] * 100.0,
        }
    )

fair_df = pd.DataFrame(fairness_summary)
fair_df.to_csv("fairness_mitigation_results.csv", index=False)
print("\n[FAIRNESS AUDIT & MITIGATION SUMMARY (SENIOR vs. NON-SENIOR)]")
print(fair_df.to_string(index=False))

fb_lr_gen = fairness_bootstrap(y_test, yp_lr_bef, gen_te)
print(
    f"\n[GENDER — Tuned LR @ {t_lr_opt:.2f}] Pred={fb_lr_gen['dp'][0]*100:+.2f}pp "
    f"| TPRGap={fb_lr_gen['tpr'][0]*100:+.2f}pp | FPRGap={fb_lr_gen['fpr'][0]*100:+.2f}pp"
)

# Figure 9: Senior Fairness Before vs. After Equal-FPR Mitigation (LR & RF)
fb_lr_b = fairness_bootstrap(y_test, yp_lr_bef, sen_te)
fb_lr_a = fairness_bootstrap(y_test, yp_lr_aft, sen_te)
fb_rf_b = fairness_bootstrap(y_test, yp_rf_bef, sen_te)
fb_rf_a = fairness_bootstrap(y_test, yp_rf_aft, sen_te)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
metrics_lbl = ["Pred Churn Gap", "TPR (Recall) Gap", "FPR Gap"]
x_idx = np.arange(len(metrics_lbl))
w = 0.34

for ax, fb_b, fb_a, title in [
    (
        axes[0],
        fb_lr_b,
        fb_lr_a,
        f"Recommended Tuned LR (t*={t_lr_opt:.2f} -> Mitigated t_sen={ts_lr:.2f})",
    ),
    (
        axes[1],
        fb_rf_b,
        fb_rf_a,
        f"F1-Optimal Tuned RF (t=0.50 -> Mitigated t_sen={ts_rf:.2f})",
    ),
]:
    vals_b = [fb_b["dp"][0] * 100, fb_b["tpr"][0] * 100, fb_b["fpr"][0] * 100]
    err_b = [
        [vals_b[i] - fb_b[k][1][0] * 100 for i, k in enumerate(["dp", "tpr", "fpr"])],
        [fb_b[k][1][1] * 100 - vals_b[i] for i, k in enumerate(["dp", "tpr", "fpr"])],
    ]
    vals_a = [fb_a["dp"][0] * 100, fb_a["tpr"][0] * 100, fb_a["fpr"][0] * 100]
    err_a = [
        [vals_a[i] - fb_a[k][1][0] * 100 for i, k in enumerate(["dp", "tpr", "fpr"])],
        [fb_a[k][1][1] * 100 - vals_a[i] for i, k in enumerate(["dp", "tpr", "fpr"])],
    ]
    ax.bar(
        x_idx - w / 2,
        vals_b,
        w,
        yerr=err_b,
        capsize=4,
        color="#C44E52",
        alpha=0.88,
        label="Before Mitigation",
    )
    ax.bar(
        x_idx + w / 2,
        vals_a,
        w,
        yerr=err_a,
        capsize=4,
        color="#4C72B0",
        alpha=0.88,
        label="After Equal-FPR Per-Group Thresholding",
    )
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylabel("Senior - Non-Senior Disparity (pp, 95% CI)")
    ax.set_ylim(-25, 44)
    ax.set_title(title, fontsize=11, weight="bold")
    ax.legend(loc="upper right", fontsize=9)
    for xi, (vb, va) in enumerate(zip(vals_b, vals_a)):
        ax.text(
            xi - w / 2,
            vb + (err_b[1][xi] + 1.2 if vb >= 0 else -err_b[0][xi] - 3.0),
            f"{vb:+.1f}",
            ha="center",
            fontsize=8.5,
            weight="bold",
            color="#8B1E22",
        )
        ax.text(
            xi + w / 2,
            va + (err_a[1][xi] + 1.2 if va >= 0 else -err_a[0][xi] - 3.0),
            f"{va:+.1f}",
            ha="center",
            fontsize=8.5,
            weight="bold",
            color="#1E3A5F",
        )

plt.suptitle(
    "Figure 9: Senior Fairness Before vs. After Equal-FPR Mitigation (95% CI)",
    fontsize=13,
    weight="bold",
)
plt.savefig("figures/fig9_ethics_fairness_mitigation.png", dpi=300)
plt.close()

print("\n" + "=" * 80)
print("PIPELINE COMPLETED SUCCESSFULLY! ALL 9 FIGURES & CSVS EXPORTED.")
print("=" * 80)
