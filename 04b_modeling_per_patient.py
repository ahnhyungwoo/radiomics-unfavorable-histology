"""
Per-Patient Analysis: 5-Model Comprehensive Comparison (Index + All lesions)
============================================================================
Models:
1. PIRADS
2. PIRADS+Clinical (PIRADS + Age, PSA, prostate_volume)
3. Index_Radiomics / Maskall_Radiomics
4. Index_Radiomics+Clinical / Maskall_Radiomics+Clinical (Radiomics + Age, PSA, prostate_volume, NO PIRADS)
5. Index_Combined / Maskall_Combined (PIRADS + Clinical + Radiomics)

Includes:
1. All classifiers (LR, RF, XGBoost)
2. DeLong test p-values for all comparisons (Python - for reference)
3. Calibration plots
4. ROC curves
5. Predictions export for R pROC analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

RANDOM_STATE = 42

# Paths
PER_PATIENT_DATA = "./data"
TRAIN_PATIENTS_FILE = "./data"
TEST_PATIENTS_FILE = "./data"
SELECTED_FEATURES_M1 = "./data"
SELECTED_FEATURES_M2 = "./data"
OUTPUT_DIR = "./data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*80)
print("PER-PATIENT: 5-MODEL COMPREHENSIVE COMPARISON (Index + All lesions)")
print("="*80)

# ============================================================================
# LOAD DATA
# ============================================================================

print("\n[1/5] Loading data...")

df_patient = pd.read_csv(PER_PATIENT_DATA, encoding='utf-8-sig')
train_patients_df = pd.read_csv(TRAIN_PATIENTS_FILE)
test_patients_df = pd.read_csv(TEST_PATIENTS_FILE)
selected_m1_df = pd.read_csv(SELECTED_FEATURES_M1)
selected_m2_df = pd.read_csv(SELECTED_FEATURES_M2)

train_patient_ids = train_patients_df['patient_id'].tolist()
test_patient_ids = test_patients_df['patient_id'].tolist() + ['FAVORABLE_124', 'FAVORABLE_42']

base_features_m1 = selected_m1_df['feature'].tolist()
base_features_m2 = selected_m2_df['feature'].tolist()

masks = {'Index': 'index_', 'Maskall': 'maskall_'}
features_by_mask_m1 = {m: [p + f for f in base_features_m1] for m, p in masks.items()}
features_by_mask_m2 = {m: [p + f for f in base_features_m2] for m, p in masks.items()}

df_patient['cohort_lower'] = df_patient['cohort'].str.lower()
df_patient['cancer'] = (df_patient['cohort_lower'].isin(['favorable', 'unfavorable'])).astype(int)
df_patient['unfavorable'] = (df_patient['cohort_lower'] == 'unfavorable').astype(int)
df_patient['PSAD'] = df_patient['PSA'] / df_patient['prostate_volume']

pirads_col = [c for c in df_patient.columns if c.startswith('PIRADS') and df_patient[c].notna().sum() > 0][0]
print(f"  Using PIRADS: {pirads_col}")

train_df = df_patient[df_patient['patient_id'].isin(train_patient_ids)].copy()
test_df = df_patient[df_patient['patient_id'].isin(test_patient_ids)].copy()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    rng = np.random.RandomState(RANDOM_STATE)
    aucs = []
    for _ in range(n_bootstraps):
        indices = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[indices], y_pred[indices]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def delong_test(y_true, y_pred1, y_pred2):
    """
    DeLong test for comparing two ROC curves
    Corrected implementation with proper variance calculation
    """
    y_true = np.array(y_true)
    y_pred1 = np.array(y_pred1)
    y_pred2 = np.array(y_pred2)

    n = len(y_true)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan

    # Get indices of positive and negative samples
    pos_indices = np.where(y_true == 1)[0]
    neg_indices = np.where(y_true == 0)[0]

    # Compute V10 for each positive sample (placement values)
    V10_1 = np.zeros(n_pos)
    V10_2 = np.zeros(n_pos)

    for i, pos_idx in enumerate(pos_indices):
        V10_1[i] = np.sum(y_pred1[neg_indices] < y_pred1[pos_idx]) / n_neg
        V10_2[i] = np.sum(y_pred2[neg_indices] < y_pred2[pos_idx]) / n_neg

    # Compute V01 for each negative sample (placement values)
    V01_1 = np.zeros(n_neg)
    V01_2 = np.zeros(n_neg)

    for j, neg_idx in enumerate(neg_indices):
        V01_1[j] = np.sum(y_pred1[pos_indices] > y_pred1[neg_idx]) / n_pos
        V01_2[j] = np.sum(y_pred2[pos_indices] > y_pred2[neg_idx]) / n_pos

    # Compute AUCs (should match roc_auc_score)
    auc1 = np.mean(V10_1)
    auc2 = np.mean(V10_2)

    # Compute variances using correct DeLong formula
    # Variance of V10 values around AUC
    S2_10_1 = np.sum((V10_1 - auc1)**2) / (n_pos - 1) if n_pos > 1 else 0
    S2_01_1 = np.sum((V01_1 - auc1)**2) / (n_neg - 1) if n_neg > 1 else 0
    var1 = S2_10_1 / n_pos + S2_01_1 / n_neg

    S2_10_2 = np.sum((V10_2 - auc2)**2) / (n_pos - 1) if n_pos > 1 else 0
    S2_01_2 = np.sum((V01_2 - auc2)**2) / (n_neg - 1) if n_neg > 1 else 0
    var2 = S2_10_2 / n_pos + S2_01_2 / n_neg

    # Compute covariance using correct DeLong formula (centered at AUCs)
    if n_pos > 1 and n_neg > 1:
        cov_10 = np.sum((V10_1 - auc1) * (V10_2 - auc2)) / (n_pos - 1) / n_pos
        cov_01 = np.sum((V01_1 - auc1) * (V01_2 - auc2)) / (n_neg - 1) / n_neg
        cov_total = cov_10 + cov_01
    else:
        return auc1 - auc2, np.nan

    # Compute standard error of the difference
    se = np.sqrt(var1 + var2 - 2 * cov_total)

    if se == 0 or np.isnan(se):
        return auc1 - auc2, np.nan

    # Compute z-score and two-tailed p-value
    z = (auc1 - auc2) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))

    return auc1 - auc2, p_value

def train_all_classifiers(X_train, y_train, X_test, y_test):
    results = {}

    for clf_name, clf in [
        ('LR', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ('RF', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)),
        ('XGBoost', XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                  random_state=RANDOM_STATE, eval_metric='logloss'))
    ]:
        clf.fit(X_train, y_train)
        y_pred = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred)
        ci = bootstrap_ci(y_test, y_pred)
        brier = brier_score_loss(y_test, y_pred)

        results[clf_name] = {
            'model': clf,
            'y_pred': y_pred,
            'auc': auc,
            'ci': ci,
            'brier': brier
        }

    return results

# ============================================================================
# MODEL 1: CANCER DETECTION
# ============================================================================

print("\n" + "="*80)
print("[2/5] MODEL 1: CANCER DETECTION")
print("="*80)

y_train_m1 = train_df['cancer']
y_test_m1 = test_df['cancer']

results_m1 = {}
clinical_vars = ['Age', 'PSA', 'prostate_volume', pirads_col]
clinical_vars_no_pirads = ['Age', 'PSA', 'prostate_volume']

# PIRADS only
X_train_pirads = train_df[[pirads_col]].fillna(train_df[[pirads_col]].median())
X_test_pirads = test_df[[pirads_col]].fillna(train_df[[pirads_col]].median())
scaler_pirads = StandardScaler()
X_train_pirads_scaled = scaler_pirads.fit_transform(X_train_pirads)
X_test_pirads_scaled = scaler_pirads.transform(X_test_pirads)
results_m1['PIRADS'] = train_all_classifiers(X_train_pirads_scaled, y_train_m1, X_test_pirads_scaled, y_test_m1)
print(f"PIRADS: LR={results_m1['PIRADS']['LR']['auc']:.3f}, RF={results_m1['PIRADS']['RF']['auc']:.3f}, XGB={results_m1['PIRADS']['XGBoost']['auc']:.3f}")

# PIRADS+Clinical
X_train_clin = train_df[clinical_vars].fillna(train_df[clinical_vars].median())
X_test_clin = test_df[clinical_vars].fillna(train_df[clinical_vars].median())
scaler_clin = StandardScaler()
X_train_clin_scaled = scaler_clin.fit_transform(X_train_clin)
X_test_clin_scaled = scaler_clin.transform(X_test_clin)
results_m1['PIRADS+Clinical'] = train_all_classifiers(X_train_clin_scaled, y_train_m1, X_test_clin_scaled, y_test_m1)
print(f"PIRADS+Clinical: LR={results_m1['PIRADS+Clinical']['LR']['auc']:.3f}, RF={results_m1['PIRADS+Clinical']['RF']['auc']:.3f}, XGB={results_m1['PIRADS+Clinical']['XGBoost']['auc']:.3f}")

# Clinical without PIRADS (for new model)
X_train_clin_nopirads = train_df[clinical_vars_no_pirads].fillna(train_df[clinical_vars_no_pirads].median())
X_test_clin_nopirads = test_df[clinical_vars_no_pirads].fillna(train_df[clinical_vars_no_pirads].median())
scaler_clin_nopirads = StandardScaler()
X_train_clin_nopirads_scaled = scaler_clin_nopirads.fit_transform(X_train_clin_nopirads)
X_test_clin_nopirads_scaled = scaler_clin_nopirads.transform(X_test_clin_nopirads)

# For each mask
for mask_name in ['Index', 'Maskall']:
    features = [f for f in features_by_mask_m1[mask_name] if f in train_df.columns]

    X_train_rad = train_df[features].fillna(train_df[features].median())
    X_test_rad = test_df[features].fillna(test_df[features].median())
    scaler_rad = StandardScaler()
    X_train_rad_scaled = scaler_rad.fit_transform(X_train_rad)
    X_test_rad_scaled = scaler_rad.transform(X_test_rad)

    # Radiomics only
    results_m1[f'{mask_name}_Radiomics'] = train_all_classifiers(
        X_train_rad_scaled, y_train_m1, X_test_rad_scaled, y_test_m1
    )

    # Radiomics+Clinical (Radiomics + Age, PSA, prostate_volume, NO PIRADS)
    X_train_radclin = np.hstack([X_train_rad_scaled, X_train_clin_nopirads_scaled])
    X_test_radclin = np.hstack([X_test_rad_scaled, X_test_clin_nopirads_scaled])
    results_m1[f'{mask_name}_Radiomics+Clinical'] = train_all_classifiers(
        X_train_radclin, y_train_m1, X_test_radclin, y_test_m1
    )

    # Combined (PIRADS + Clinical + Radiomics)
    X_train_comb = np.hstack([X_train_clin_scaled, X_train_rad_scaled])
    X_test_comb = np.hstack([X_test_clin_scaled, X_test_rad_scaled])
    results_m1[f'{mask_name}_Combined'] = train_all_classifiers(
        X_train_comb, y_train_m1, X_test_comb, y_test_m1
    )

    best_rad = max(results_m1[f'{mask_name}_Radiomics'].items(), key=lambda x: x[1]['auc'])
    best_radclin = max(results_m1[f'{mask_name}_Radiomics+Clinical'].items(), key=lambda x: x[1]['auc'])
    best_comb = max(results_m1[f'{mask_name}_Combined'].items(), key=lambda x: x[1]['auc'])
    print(f"{mask_name}: Rad={best_rad[0]}({best_rad[1]['auc']:.3f}), Rad+Clin={best_radclin[0]}({best_radclin[1]['auc']:.3f}), Comb={best_comb[0]}({best_comb[1]['auc']:.3f})")

# ============================================================================
# MODEL 2: RISK STRATIFICATION
# ============================================================================

print("\n" + "="*80)
print("[3/5] MODEL 2: RISK STRATIFICATION")
print("="*80)

train_m2 = train_df[train_df['cancer'] == 1].copy()
test_m2 = test_df[test_df['cancer'] == 1].copy()
y_train_m2 = train_m2['unfavorable']
y_test_m2 = test_m2['unfavorable']

results_m2 = {}

# PIRADS only
X_train_pirads_m2 = train_m2[[pirads_col]].fillna(train_m2[[pirads_col]].median())
X_test_pirads_m2 = test_m2[[pirads_col]].fillna(train_m2[[pirads_col]].median())
scaler_pirads_m2 = StandardScaler()
X_train_pirads_m2_scaled = scaler_pirads_m2.fit_transform(X_train_pirads_m2)
X_test_pirads_m2_scaled = scaler_pirads_m2.transform(X_test_pirads_m2)
results_m2['PIRADS'] = train_all_classifiers(X_train_pirads_m2_scaled, y_train_m2, X_test_pirads_m2_scaled, y_test_m2)
print(f"PIRADS: LR={results_m2['PIRADS']['LR']['auc']:.3f}, RF={results_m2['PIRADS']['RF']['auc']:.3f}, XGB={results_m2['PIRADS']['XGBoost']['auc']:.3f}")

# PIRADS+Clinical
X_train_clin_m2 = train_m2[clinical_vars].fillna(train_m2[clinical_vars].median())
X_test_clin_m2 = test_m2[clinical_vars].fillna(train_m2[clinical_vars].median())
scaler_clin_m2 = StandardScaler()
X_train_clin_m2_scaled = scaler_clin_m2.fit_transform(X_train_clin_m2)
X_test_clin_m2_scaled = scaler_clin_m2.transform(X_test_clin_m2)
results_m2['PIRADS+Clinical'] = train_all_classifiers(X_train_clin_m2_scaled, y_train_m2, X_test_clin_m2_scaled, y_test_m2)
print(f"PIRADS+Clinical: LR={results_m2['PIRADS+Clinical']['LR']['auc']:.3f}, RF={results_m2['PIRADS+Clinical']['RF']['auc']:.3f}, XGB={results_m2['PIRADS+Clinical']['XGBoost']['auc']:.3f}")

# Clinical without PIRADS (for new model)
X_train_clin_nopirads_m2 = train_m2[clinical_vars_no_pirads].fillna(train_m2[clinical_vars_no_pirads].median())
X_test_clin_nopirads_m2 = test_m2[clinical_vars_no_pirads].fillna(train_m2[clinical_vars_no_pirads].median())
scaler_clin_nopirads_m2 = StandardScaler()
X_train_clin_nopirads_m2_scaled = scaler_clin_nopirads_m2.fit_transform(X_train_clin_nopirads_m2)
X_test_clin_nopirads_m2_scaled = scaler_clin_nopirads_m2.transform(X_test_clin_nopirads_m2)

# For each mask
for mask_name in ['Index', 'Maskall']:
    features = [f for f in features_by_mask_m2[mask_name] if f in train_df.columns]

    X_train_rad_m2 = train_m2[features].fillna(train_m2[features].median())
    X_test_rad_m2 = test_m2[features].fillna(train_m2[features].median())
    scaler_rad_m2 = StandardScaler()
    X_train_rad_m2_scaled = scaler_rad_m2.fit_transform(X_train_rad_m2)
    X_test_rad_m2_scaled = scaler_rad_m2.transform(X_test_rad_m2)

    # Radiomics only
    results_m2[f'{mask_name}_Radiomics'] = train_all_classifiers(
        X_train_rad_m2_scaled, y_train_m2, X_test_rad_m2_scaled, y_test_m2
    )

    # Radiomics+Clinical
    X_train_radclin_m2 = np.hstack([X_train_rad_m2_scaled, X_train_clin_nopirads_m2_scaled])
    X_test_radclin_m2 = np.hstack([X_test_rad_m2_scaled, X_test_clin_nopirads_m2_scaled])
    results_m2[f'{mask_name}_Radiomics+Clinical'] = train_all_classifiers(
        X_train_radclin_m2, y_train_m2, X_test_radclin_m2, y_test_m2
    )

    # Combined (PIRADS + Clinical + Radiomics)
    X_train_comb_m2 = np.hstack([X_train_clin_m2_scaled, X_train_rad_m2_scaled])
    X_test_comb_m2 = np.hstack([X_test_clin_m2_scaled, X_test_rad_m2_scaled])
    results_m2[f'{mask_name}_Combined'] = train_all_classifiers(
        X_train_comb_m2, y_train_m2, X_test_comb_m2, y_test_m2
    )

    best_rad = max(results_m2[f'{mask_name}_Radiomics'].items(), key=lambda x: x[1]['auc'])
    best_radclin = max(results_m2[f'{mask_name}_Radiomics+Clinical'].items(), key=lambda x: x[1]['auc'])
    best_comb = max(results_m2[f'{mask_name}_Combined'].items(), key=lambda x: x[1]['auc'])
    print(f"{mask_name}: Rad={best_rad[0]}({best_rad[1]['auc']:.3f}), Rad+Clin={best_radclin[0]}({best_radclin[1]['auc']:.3f}), Comb={best_comb[0]}({best_comb[1]['auc']:.3f})")

# ============================================================================
# EXPORT PREDICTIONS FOR R pROC ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("[4/5] EXPORTING PREDICTIONS FOR R pROC ANALYSIS")
print("="*80)

# Model 1 predictions
pred_data_m1 = pd.DataFrame({
    'y_true': y_test_m1.values,
    'PIRADS_LR': results_m1['PIRADS']['LR']['y_pred'],
    'PIRADS_RF': results_m1['PIRADS']['RF']['y_pred'],
    'PIRADS_XGB': results_m1['PIRADS']['XGBoost']['y_pred'],
    'PIRADS_Clinical_LR': results_m1['PIRADS+Clinical']['LR']['y_pred'],
    'PIRADS_Clinical_RF': results_m1['PIRADS+Clinical']['RF']['y_pred'],
    'PIRADS_Clinical_XGB': results_m1['PIRADS+Clinical']['XGBoost']['y_pred'],
    'Index_Radiomics_LR': results_m1['Index_Radiomics']['LR']['y_pred'],
    'Index_Radiomics_RF': results_m1['Index_Radiomics']['RF']['y_pred'],
    'Index_Radiomics_XGB': results_m1['Index_Radiomics']['XGBoost']['y_pred'],
    'Index_Radiomics_Clinical_LR': results_m1['Index_Radiomics+Clinical']['LR']['y_pred'],
    'Index_Radiomics_Clinical_RF': results_m1['Index_Radiomics+Clinical']['RF']['y_pred'],
    'Index_Radiomics_Clinical_XGB': results_m1['Index_Radiomics+Clinical']['XGBoost']['y_pred'],
    'Index_Combined_LR': results_m1['Index_Combined']['LR']['y_pred'],
    'Index_Combined_RF': results_m1['Index_Combined']['RF']['y_pred'],
    'Index_Combined_XGB': results_m1['Index_Combined']['XGBoost']['y_pred'],
    'Maskall_Radiomics_LR': results_m1['Maskall_Radiomics']['LR']['y_pred'],
    'Maskall_Radiomics_RF': results_m1['Maskall_Radiomics']['RF']['y_pred'],
    'Maskall_Radiomics_XGB': results_m1['Maskall_Radiomics']['XGBoost']['y_pred'],
    'Maskall_Radiomics_Clinical_LR': results_m1['Maskall_Radiomics+Clinical']['LR']['y_pred'],
    'Maskall_Radiomics_Clinical_RF': results_m1['Maskall_Radiomics+Clinical']['RF']['y_pred'],
    'Maskall_Radiomics_Clinical_XGB': results_m1['Maskall_Radiomics+Clinical']['XGBoost']['y_pred'],
    'Maskall_Combined_LR': results_m1['Maskall_Combined']['LR']['y_pred'],
    'Maskall_Combined_RF': results_m1['Maskall_Combined']['RF']['y_pred'],
    'Maskall_Combined_XGB': results_m1['Maskall_Combined']['XGBoost']['y_pred']
})
pred_data_m1.to_csv(os.path.join(OUTPUT_DIR, 'per_patient_m1_predictions.csv'), index=False)
print(f"  Saved: per_patient_m1_predictions.csv ({len(pred_data_m1)} patients)")

# Model 2 predictions
pred_data_m2 = pd.DataFrame({
    'y_true': y_test_m2.values,
    'PIRADS_LR': results_m2['PIRADS']['LR']['y_pred'],
    'PIRADS_RF': results_m2['PIRADS']['RF']['y_pred'],
    'PIRADS_XGB': results_m2['PIRADS']['XGBoost']['y_pred'],
    'PIRADS_Clinical_LR': results_m2['PIRADS+Clinical']['LR']['y_pred'],
    'PIRADS_Clinical_RF': results_m2['PIRADS+Clinical']['RF']['y_pred'],
    'PIRADS_Clinical_XGB': results_m2['PIRADS+Clinical']['XGBoost']['y_pred'],
    'Index_Radiomics_LR': results_m2['Index_Radiomics']['LR']['y_pred'],
    'Index_Radiomics_RF': results_m2['Index_Radiomics']['RF']['y_pred'],
    'Index_Radiomics_XGB': results_m2['Index_Radiomics']['XGBoost']['y_pred'],
    'Index_Radiomics_Clinical_LR': results_m2['Index_Radiomics+Clinical']['LR']['y_pred'],
    'Index_Radiomics_Clinical_RF': results_m2['Index_Radiomics+Clinical']['RF']['y_pred'],
    'Index_Radiomics_Clinical_XGB': results_m2['Index_Radiomics+Clinical']['XGBoost']['y_pred'],
    'Index_Combined_LR': results_m2['Index_Combined']['LR']['y_pred'],
    'Index_Combined_RF': results_m2['Index_Combined']['RF']['y_pred'],
    'Index_Combined_XGB': results_m2['Index_Combined']['XGBoost']['y_pred'],
    'Maskall_Radiomics_LR': results_m2['Maskall_Radiomics']['LR']['y_pred'],
    'Maskall_Radiomics_RF': results_m2['Maskall_Radiomics']['RF']['y_pred'],
    'Maskall_Radiomics_XGB': results_m2['Maskall_Radiomics']['XGBoost']['y_pred'],
    'Maskall_Radiomics_Clinical_LR': results_m2['Maskall_Radiomics+Clinical']['LR']['y_pred'],
    'Maskall_Radiomics_Clinical_RF': results_m2['Maskall_Radiomics+Clinical']['RF']['y_pred'],
    'Maskall_Radiomics_Clinical_XGB': results_m2['Maskall_Radiomics+Clinical']['XGBoost']['y_pred'],
    'Maskall_Combined_LR': results_m2['Maskall_Combined']['LR']['y_pred'],
    'Maskall_Combined_RF': results_m2['Maskall_Combined']['RF']['y_pred'],
    'Maskall_Combined_XGB': results_m2['Maskall_Combined']['XGBoost']['y_pred']
})
pred_data_m2.to_csv(os.path.join(OUTPUT_DIR, 'per_patient_m2_predictions.csv'), index=False)
print(f"  Saved: per_patient_m2_predictions.csv ({len(pred_data_m2)} patients)")

# ============================================================================
# DELONG TEST COMPARISONS (Python - for reference)
# ============================================================================

print("\n" + "="*80)
print("[5/5] DELONG TEST P-VALUES (Python - for reference)")
print("="*80)

delong_results = []

# Get best performers for each
best_m1 = {model: max(clfs.items(), key=lambda x: x[1]['auc']) for model, clfs in results_m1.items()}
best_m2 = {model: max(clfs.items(), key=lambda x: x[1]['auc']) for model, clfs in results_m2.items()}

# Model 1 comparisons
print("\nModel 1: Cancer Detection")
comparisons_m1 = [
    ('PIRADS+Clinical', 'PIRADS'),
    ('Index_Radiomics', 'PIRADS'),
    ('Index_Radiomics+Clinical', 'PIRADS'),
    ('Index_Combined', 'PIRADS'),
    ('Maskall_Radiomics', 'PIRADS'),
    ('Maskall_Radiomics+Clinical', 'PIRADS'),
    ('Maskall_Combined', 'PIRADS'),
    ('Index_Radiomics', 'PIRADS+Clinical'),
    ('Index_Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Index_Combined', 'PIRADS+Clinical'),
    ('Maskall_Radiomics', 'PIRADS+Clinical'),
    ('Maskall_Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Maskall_Combined', 'PIRADS+Clinical'),
    ('Maskall_Radiomics', 'Index_Radiomics'),
    ('Maskall_Radiomics+Clinical', 'Index_Radiomics+Clinical'),
    ('Maskall_Combined', 'Index_Combined'),
    ('Index_Radiomics+Clinical', 'Index_Radiomics'),
    ('Index_Combined', 'Index_Radiomics'),
    ('Maskall_Radiomics+Clinical', 'Maskall_Radiomics'),
    ('Maskall_Combined', 'Maskall_Radiomics'),
]

for model1, model2 in comparisons_m1:
    if model1 in best_m1 and model2 in best_m1:
        diff, p = delong_test(y_test_m1, best_m1[model1][1]['y_pred'], best_m1[model2][1]['y_pred'])
        print(f"  {model1:35s} vs {model2:35s}: Δ={diff:+.3f}, p={p:.4f}")
        delong_results.append({
            'Task': 'Cancer Detection',
            'Model_1': model1,
            'Model_2': model2,
            'AUC_Diff': diff,
            'P_value': p
        })

# Model 2 comparisons
print("\nModel 2: Risk Stratification")
comparisons_m2 = [
    ('PIRADS+Clinical', 'PIRADS'),
    ('Index_Radiomics', 'PIRADS'),
    ('Index_Radiomics+Clinical', 'PIRADS'),
    ('Index_Combined', 'PIRADS'),
    ('Maskall_Radiomics', 'PIRADS'),
    ('Maskall_Radiomics+Clinical', 'PIRADS'),
    ('Maskall_Combined', 'PIRADS'),
    ('Index_Radiomics', 'PIRADS+Clinical'),
    ('Index_Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Index_Combined', 'PIRADS+Clinical'),
    ('Maskall_Radiomics', 'PIRADS+Clinical'),
    ('Maskall_Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Maskall_Combined', 'PIRADS+Clinical'),
    ('Maskall_Radiomics', 'Index_Radiomics'),
    ('Maskall_Radiomics+Clinical', 'Index_Radiomics+Clinical'),
    ('Maskall_Combined', 'Index_Combined'),
]

for model1, model2 in comparisons_m2:
    if model1 in best_m2 and model2 in best_m2:
        diff, p = delong_test(y_test_m2, best_m2[model1][1]['y_pred'], best_m2[model2][1]['y_pred'])
        print(f"  {model1:35s} vs {model2:35s}: Δ={diff:+.3f}, p={p:.4f}")
        delong_results.append({
            'Task': 'Risk Stratification',
            'Model_1': model1,
            'Model_2': model2,
            'AUC_Diff': diff,
            'P_value': p
        })

df_delong = pd.DataFrame(delong_results)
df_delong.to_csv(os.path.join(OUTPUT_DIR, 'per_patient_delong_python.csv'), index=False)
print(f"\nSaved Python DeLong test results (use R pROC for final analysis)")

# ============================================================================
# VISUALIZATION: ROC + CALIBRATION
# ============================================================================

print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# Helper function to plot model type
def plot_model_type_roc(ax, model_type, results_dict, y_test, title):
    """Plot ROC for a model type with all classifiers"""
    classifiers = results_dict[model_type]
    best_clf_name = max(classifiers.items(), key=lambda x: x[1]['auc'])[0]

    for clf_name, clf_results in classifiers.items():
        fpr, tpr, _ = roc_curve(y_test, clf_results['y_pred'])
        linestyle = '-' if clf_name == best_clf_name else '--'
        linewidth = 2.5 if clf_name == best_clf_name else 1.5
        ax.plot(fpr, tpr, label=f"{clf_name} ({clf_results['auc']:.3f})",
                linewidth=linewidth, linestyle=linestyle)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
    ax.set_xlabel('1 - Specificity', fontsize=9)
    ax.set_ylabel('Sensitivity', fontsize=9)
    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.legend(loc='lower right', fontsize=7)
    ax.grid(True, alpha=0.3)

def plot_model_type_calibration(ax, model_type, results_dict, y_test, title):
    """Plot calibration for a model type with all classifiers"""
    classifiers = results_dict[model_type]
    best_clf_name = max(classifiers.items(), key=lambda x: x[1]['auc'])[0]

    for clf_name, clf_results in classifiers.items():
        frac_pos, mean_pred = calibration_curve(y_test, clf_results['y_pred'],
                                                 n_bins=5, strategy='quantile')
        linestyle = '-' if clf_name == best_clf_name else '--'
        linewidth = 2.5 if clf_name == best_clf_name else 1.5
        ax.plot(mean_pred, frac_pos, 'o-', label=f"{clf_name}",
                markersize=5, linewidth=linewidth, linestyle=linestyle)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Perfect')
    ax.set_xlabel('Predicted Probability', fontsize=9)
    ax.set_ylabel('Observed Probability', fontsize=9)
    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.legend(loc='upper left', fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

# Define model order and display names for combined figure
MODEL_ORDER = ['PIRADS', 'PIRADS+Clinical',
               'Index_Radiomics', 'Index_Radiomics+Clinical', 'Index_Combined',
               'Maskall_Radiomics', 'Maskall_Radiomics+Clinical', 'Maskall_Combined']

DISPLAY_NAMES = {
    'PIRADS': 'PIRADS',
    'PIRADS+Clinical': 'PIRADS\n+Clinical',
    'Index_Radiomics': 'Index\nRadiomics',
    'Index_Radiomics+Clinical': 'Index\nRad+Clin',
    'Index_Combined': 'Index\nCombined',
    'Maskall_Radiomics': 'All\nRadiomics',
    'Maskall_Radiomics+Clinical': 'All\nRad+Clin',
    'Maskall_Combined': 'All\nCombined'
}

# ============================================================================
# SINGLE FIGURE: 4×8 GRID
# ============================================================================

fig = plt.figure(figsize=(32, 16))
gs = fig.add_gridspec(4, 8, hspace=0.40, wspace=0.30)

# Row 0: M1 ROC
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[0, i])
    plot_model_type_roc(ax, model_type, results_m1, y_test_m1,
                        f'M1: {DISPLAY_NAMES[model_type]} - ROC')

# Row 1: M1 Calibration
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[1, i])
    plot_model_type_calibration(ax, model_type, results_m1, y_test_m1,
                                 f'M1: {DISPLAY_NAMES[model_type]} - Calibration')

# Row 2: M2 ROC
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[2, i])
    plot_model_type_roc(ax, model_type, results_m2, y_test_m2,
                        f'M2: {DISPLAY_NAMES[model_type]} - ROC')

# Row 3: M2 Calibration
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[3, i])
    plot_model_type_calibration(ax, model_type, results_m2, y_test_m2,
                                 f'M2: {DISPLAY_NAMES[model_type]} - Calibration')

plt.suptitle('Per-Patient: 5-Model ROC and Calibration (Best Classifier in Solid Line)',
             fontsize=18, fontweight='bold', y=0.995)
plt.savefig(os.path.join(OUTPUT_DIR, 'per_patient_roc_calibration.png'), dpi=300, bbox_inches='tight')
print(f"  Saved: per_patient_roc_calibration.png (4×8 grid)")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nResults saved to: {OUTPUT_DIR}")
print("\nKey files:")
print("  - per_patient_m1_predictions.csv: M1 predictions for R pROC analysis")
print("  - per_patient_m2_predictions.csv: M2 predictions for R pROC analysis")
print("  - per_patient_delong_python.csv: Python DeLong p-values (reference only)")
print("  - per_patient_roc_calibration.png: Combined ROC + Calibration (4×8 grid)")
print("\nNOTE: Use R pROC package for final DeLong test analysis")
print("\nModel definitions:")
print("  1. PIRADS: PIRADS only")
print("  2. PIRADS+Clinical: PIRADS + Age + PSA + prostate_volume")
print("  3. Radiomics: Radiomics features only (Index or Maskall)")
print("  4. Radiomics+Clinical: Radiomics + Age + PSA + prostate_volume (NO PIRADS)")
print("  5. Combined: All features (PIRADS + Clinical + Radiomics)")
