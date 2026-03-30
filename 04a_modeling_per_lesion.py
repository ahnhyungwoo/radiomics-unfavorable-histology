"""
Final Analysis: 5-Model Comparison - COMPREHENSIVE
===================================================
Models:
1. PIRADS
2. PIRADS+Clinical (PIRADS + Age, PSA, prostate_volume)
3. Radiomics
4. Radiomics+Clinical (Radiomics + Age, PSA, prostate_volume)
5. Combined (PIRADS + Clinical + Radiomics)

Includes:
- All classifiers (LR, RF, XGBoost)
- Comprehensive DeLong tests with p-values
- Calibration plots for all best performers
- Complete statistical comparison
- Predictions export for R pROC analysis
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
MODEL_ORDER = ['PIRADS', 'PIRADS+Clinical', 'Radiomics', 'Radiomics+Clinical', 'Combined']

# Paths
DATA_FILE = "./data"
TRAIN_PATIENTS_FILE = "./data"
TEST_PATIENTS_FILE = "./data"
SELECTED_FEATURES_M1 = "./data"
SELECTED_FEATURES_M2 = "./data"
OUTPUT_DIR = "./data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*80)
print("PER-LESION: 5-MODEL COMPREHENSIVE COMPARISON")
print("="*80)

# ============================================================================
# LOAD DATA
# ============================================================================

print("\n[1/6] Loading data...")
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
train_patients_df = pd.read_csv(TRAIN_PATIENTS_FILE)
test_patients_df = pd.read_csv(TEST_PATIENTS_FILE)
selected_features_m1_df = pd.read_csv(SELECTED_FEATURES_M1)
selected_features_m2_df = pd.read_csv(SELECTED_FEATURES_M2)

selected_features_m1 = selected_features_m1_df['feature'].tolist()
selected_features_m2 = selected_features_m2_df['feature'].tolist()

# Match PI-RADS to lesions
def match_pirads_to_lesion(row):
    """Match each lesion to its corresponding PI-RADS score"""
    lesion_id = str(row.get('lesion_id', '')).strip()
    if 'L1' in lesion_id or lesion_id == '1':
        return row.get('PIRADS_L1', np.nan)
    elif 'L2' in lesion_id or lesion_id == '2':
        return row.get('PIRADS_L2', np.nan)
    elif 'L3' in lesion_id or lesion_id == '3':
        return row.get('PIRADS_L3', np.nan)
    elif 'L4' in lesion_id or lesion_id == '4':
        return row.get('PIRADS_L4', np.nan)
    else:
        return np.nan

df['PIRADS'] = df.apply(match_pirads_to_lesion, axis=1)

# Train/test split
train_patients = train_patients_df['patient_id'].values
test_patients = test_patients_df['patient_id'].values
train_df = df[df['patient_id'].isin(train_patients)].copy()
test_df = df[df['patient_id'].isin(test_patients)].copy()

print(f"  Train: {len(train_patients)} patients, {len(train_df)} lesions")
print(f"  Test: {len(test_patients)} patients, {len(test_df)} lesions")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000):
    """Calculate bootstrap confidence interval for AUC"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    rng = np.random.RandomState(RANDOM_STATE)
    aucs = []
    for _ in range(n_bootstraps):
        indices = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[indices], y_pred[indices]))
    ci_lower = np.percentile(aucs, 2.5)
    ci_upper = np.percentile(aucs, 97.5)
    return ci_lower, ci_upper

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

def train_multiple_classifiers(X_train, y_train, X_test, y_test):
    """Train LR, RF, and XGBoost, return predictions and metrics"""
    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, y_pred_lr)
    ci_lr = bootstrap_ci(y_test, y_pred_lr)
    brier_lr = brier_score_loss(y_test, y_pred_lr)
    results['LR'] = {
        'model': lr,
        'y_pred': y_pred_lr,
        'auc': auc_lr,
        'ci': ci_lr,
        'brier': brier_lr
    }

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict_proba(X_test)[:, 1]
    auc_rf = roc_auc_score(y_test, y_pred_rf)
    ci_rf = bootstrap_ci(y_test, y_pred_rf)
    brier_rf = brier_score_loss(y_test, y_pred_rf)
    results['RF'] = {
        'model': rf,
        'y_pred': y_pred_rf,
        'auc': auc_rf,
        'ci': ci_rf,
        'brier': brier_rf
    }

    # XGBoost
    xgb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                        random_state=RANDOM_STATE, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict_proba(X_test)[:, 1]
    auc_xgb = roc_auc_score(y_test, y_pred_xgb)
    ci_xgb = bootstrap_ci(y_test, y_pred_xgb)
    brier_xgb = brier_score_loss(y_test, y_pred_xgb)
    results['XGBoost'] = {
        'model': xgb,
        'y_pred': y_pred_xgb,
        'auc': auc_xgb,
        'ci': ci_xgb,
        'brier': brier_xgb
    }

    return results

# ============================================================================
# MODEL 1: CANCER DETECTION
# ============================================================================

print("\n" + "="*80)
print("[2/6] MODEL 1: CANCER DETECTION")
print("="*80)

train_m1 = train_df.copy()
test_m1 = test_df.copy()

train_m1['cancer'] = (train_m1['final_label'] >= 1).astype(int)
test_m1['cancer'] = (test_m1['final_label'] >= 1).astype(int)

y_train_m1 = train_m1['cancer']
y_test_m1 = test_m1['cancer']

print(f"Train: Benign={sum(y_train_m1==0)}, Cancer={sum(y_train_m1==1)}")
print(f"Test: Benign={sum(y_test_m1==0)}, Cancer={sum(y_test_m1==1)}")

all_results_m1 = {}
clinical_vars = ['Age', 'PSA', 'prostate_volume', 'PIRADS']
clinical_vars_no_pirads = ['Age', 'PSA', 'prostate_volume']

# 1. PIRADS only
X_train_pirads = train_m1[['PIRADS']].fillna(train_m1[['PIRADS']].median())
X_test_pirads = test_m1[['PIRADS']].fillna(train_m1[['PIRADS']].median())
scaler_pirads = StandardScaler()
X_train_pirads_scaled = scaler_pirads.fit_transform(X_train_pirads)
X_test_pirads_scaled = scaler_pirads.transform(X_test_pirads)
all_results_m1['PIRADS'] = train_multiple_classifiers(
    X_train_pirads_scaled, y_train_m1, X_test_pirads_scaled, y_test_m1
)

# 2. PIRADS+Clinical (PIRADS + Age, PSA, prostate_volume)
X_train_clin = train_m1[clinical_vars].fillna(train_m1[clinical_vars].median())
X_test_clin = test_m1[clinical_vars].fillna(train_m1[clinical_vars].median())
scaler_clin = StandardScaler()
X_train_clin_scaled = scaler_clin.fit_transform(X_train_clin)
X_test_clin_scaled = scaler_clin.transform(X_test_clin)
all_results_m1['PIRADS+Clinical'] = train_multiple_classifiers(
    X_train_clin_scaled, y_train_m1, X_test_clin_scaled, y_test_m1
)

# 3. Radiomics only
X_train_rad = train_m1[selected_features_m1].fillna(train_m1[selected_features_m1].median())
X_test_rad = test_m1[selected_features_m1].fillna(train_m1[selected_features_m1].median())
scaler_rad = StandardScaler()
X_train_rad_scaled = scaler_rad.fit_transform(X_train_rad)
X_test_rad_scaled = scaler_rad.transform(X_test_rad)
all_results_m1['Radiomics'] = train_multiple_classifiers(
    X_train_rad_scaled, y_train_m1, X_test_rad_scaled, y_test_m1
)

# 4. Radiomics+Clinical (Radiomics + Age, PSA, prostate_volume, NO PIRADS)
X_train_clin_nopirads = train_m1[clinical_vars_no_pirads].fillna(train_m1[clinical_vars_no_pirads].median())
X_test_clin_nopirads = test_m1[clinical_vars_no_pirads].fillna(train_m1[clinical_vars_no_pirads].median())
scaler_clin_nopirads = StandardScaler()
X_train_clin_nopirads_scaled = scaler_clin_nopirads.fit_transform(X_train_clin_nopirads)
X_test_clin_nopirads_scaled = scaler_clin_nopirads.transform(X_test_clin_nopirads)
X_train_radclin = np.hstack([X_train_rad_scaled, X_train_clin_nopirads_scaled])
X_test_radclin = np.hstack([X_test_rad_scaled, X_test_clin_nopirads_scaled])
all_results_m1['Radiomics+Clinical'] = train_multiple_classifiers(
    X_train_radclin, y_train_m1, X_test_radclin, y_test_m1
)

# 5. Combined (PIRADS + Clinical + Radiomics)
X_train_comb = np.hstack([X_train_clin_scaled, X_train_rad_scaled])
X_test_comb = np.hstack([X_test_clin_scaled, X_test_rad_scaled])
all_results_m1['Combined'] = train_multiple_classifiers(
    X_train_comb, y_train_m1, X_test_comb, y_test_m1
)

# Select best classifier for each model type
best_m1 = {}
for model_type, classifiers in all_results_m1.items():
    best_clf = max(classifiers.items(), key=lambda x: x[1]['auc'])
    best_m1[model_type] = {'clf_name': best_clf[0], **best_clf[1]}
    print(f"{model_type:25s}: Best={best_clf[0]}({best_clf[1]['auc']:.3f})")

# ============================================================================
# MODEL 2: RISK STRATIFICATION
# ============================================================================

print("\n" + "="*80)
print("[3/6] MODEL 2: RISK STRATIFICATION")
print("="*80)

train_m2 = train_df[train_df['final_label'] >= 1].copy()
test_m2 = test_df[test_df['final_label'] >= 1].copy()

train_m2['unfavorable'] = (train_m2['final_label'] == 2).astype(int)
test_m2['unfavorable'] = (test_m2['final_label'] == 2).astype(int)

y_train_m2 = train_m2['unfavorable']
y_test_m2 = test_m2['unfavorable']

print(f"Train: Favorable={sum(y_train_m2==0)}, Unfavorable={sum(y_train_m2==1)}")
print(f"Test: Favorable={sum(y_test_m2==0)}, Unfavorable={sum(y_test_m2==1)}")

all_results_m2 = {}

# 1. PIRADS only
X_train_pirads_m2 = train_m2[['PIRADS']].fillna(train_m2[['PIRADS']].median())
X_test_pirads_m2 = test_m2[['PIRADS']].fillna(train_m2[['PIRADS']].median())
scaler_pirads_m2 = StandardScaler()
X_train_pirads_m2_scaled = scaler_pirads_m2.fit_transform(X_train_pirads_m2)
X_test_pirads_m2_scaled = scaler_pirads_m2.transform(X_test_pirads_m2)
all_results_m2['PIRADS'] = train_multiple_classifiers(
    X_train_pirads_m2_scaled, y_train_m2, X_test_pirads_m2_scaled, y_test_m2
)

# 2. PIRADS+Clinical
X_train_clin_m2 = train_m2[clinical_vars].fillna(train_m2[clinical_vars].median())
X_test_clin_m2 = test_m2[clinical_vars].fillna(train_m2[clinical_vars].median())
scaler_clin_m2 = StandardScaler()
X_train_clin_m2_scaled = scaler_clin_m2.fit_transform(X_train_clin_m2)
X_test_clin_m2_scaled = scaler_clin_m2.transform(X_test_clin_m2)
all_results_m2['PIRADS+Clinical'] = train_multiple_classifiers(
    X_train_clin_m2_scaled, y_train_m2, X_test_clin_m2_scaled, y_test_m2
)

# 3. Radiomics only
X_train_rad_m2 = train_m2[selected_features_m2].fillna(train_m2[selected_features_m2].median())
X_test_rad_m2 = test_m2[selected_features_m2].fillna(train_m2[selected_features_m2].median())
scaler_rad_m2 = StandardScaler()
X_train_rad_m2_scaled = scaler_rad_m2.fit_transform(X_train_rad_m2)
X_test_rad_m2_scaled = scaler_rad_m2.transform(X_test_rad_m2)
all_results_m2['Radiomics'] = train_multiple_classifiers(
    X_train_rad_m2_scaled, y_train_m2, X_test_rad_m2_scaled, y_test_m2
)

# 4. Radiomics+Clinical
X_train_clin_nopirads_m2 = train_m2[clinical_vars_no_pirads].fillna(train_m2[clinical_vars_no_pirads].median())
X_test_clin_nopirads_m2 = test_m2[clinical_vars_no_pirads].fillna(train_m2[clinical_vars_no_pirads].median())
scaler_clin_nopirads_m2 = StandardScaler()
X_train_clin_nopirads_m2_scaled = scaler_clin_nopirads_m2.fit_transform(X_train_clin_nopirads_m2)
X_test_clin_nopirads_m2_scaled = scaler_clin_nopirads_m2.transform(X_test_clin_nopirads_m2)
X_train_radclin_m2 = np.hstack([X_train_rad_m2_scaled, X_train_clin_nopirads_m2_scaled])
X_test_radclin_m2 = np.hstack([X_test_rad_m2_scaled, X_test_clin_nopirads_m2_scaled])
all_results_m2['Radiomics+Clinical'] = train_multiple_classifiers(
    X_train_radclin_m2, y_train_m2, X_test_radclin_m2, y_test_m2
)

# 5. Combined
X_train_comb_m2 = np.hstack([X_train_clin_m2_scaled, X_train_rad_m2_scaled])
X_test_comb_m2 = np.hstack([X_test_clin_m2_scaled, X_test_rad_m2_scaled])
all_results_m2['Combined'] = train_multiple_classifiers(
    X_train_comb_m2, y_train_m2, X_test_comb_m2, y_test_m2
)

# Select best classifier for each model type
best_m2 = {}
for model_type, classifiers in all_results_m2.items():
    best_clf = max(classifiers.items(), key=lambda x: x[1]['auc'])
    best_m2[model_type] = {'clf_name': best_clf[0], **best_clf[1]}
    print(f"{model_type:25s}: Best={best_clf[0]}({best_clf[1]['auc']:.3f})")

# ============================================================================
# EXPORT PREDICTIONS FOR R ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("[4/6] EXPORTING PREDICTIONS FOR R pROC ANALYSIS")
print("="*80)

# Model 1 predictions
pred_data_m1 = pd.DataFrame({
    'patient_id': test_m1['patient_id'].values,
    'y_true': y_test_m1.values,
    'PIRADS_LR': all_results_m1['PIRADS']['LR']['y_pred'],
    'PIRADS_RF': all_results_m1['PIRADS']['RF']['y_pred'],
    'PIRADS_XGB': all_results_m1['PIRADS']['XGBoost']['y_pred'],
    'PIRADS_Clinical_LR': all_results_m1['PIRADS+Clinical']['LR']['y_pred'],
    'PIRADS_Clinical_RF': all_results_m1['PIRADS+Clinical']['RF']['y_pred'],
    'PIRADS_Clinical_XGB': all_results_m1['PIRADS+Clinical']['XGBoost']['y_pred'],
    'Radiomics_LR': all_results_m1['Radiomics']['LR']['y_pred'],
    'Radiomics_RF': all_results_m1['Radiomics']['RF']['y_pred'],
    'Radiomics_XGB': all_results_m1['Radiomics']['XGBoost']['y_pred'],
    'Radiomics_Clinical_LR': all_results_m1['Radiomics+Clinical']['LR']['y_pred'],
    'Radiomics_Clinical_RF': all_results_m1['Radiomics+Clinical']['RF']['y_pred'],
    'Radiomics_Clinical_XGB': all_results_m1['Radiomics+Clinical']['XGBoost']['y_pred'],
    'Combined_LR': all_results_m1['Combined']['LR']['y_pred'],
    'Combined_RF': all_results_m1['Combined']['RF']['y_pred'],
    'Combined_XGB': all_results_m1['Combined']['XGBoost']['y_pred']
})
pred_data_m1.to_csv(os.path.join(OUTPUT_DIR, 'per_lesion_m1_predictions.csv'), index=False)
print(f"  Saved: per_lesion_m1_predictions.csv ({len(pred_data_m1)} lesions)")

# Model 2 predictions
pred_data_m2 = pd.DataFrame({
    'patient_id': test_m2['patient_id'].values,
    'y_true': y_test_m2.values,
    'PIRADS_LR': all_results_m2['PIRADS']['LR']['y_pred'],
    'PIRADS_RF': all_results_m2['PIRADS']['RF']['y_pred'],
    'PIRADS_XGB': all_results_m2['PIRADS']['XGBoost']['y_pred'],
    'PIRADS_Clinical_LR': all_results_m2['PIRADS+Clinical']['LR']['y_pred'],
    'PIRADS_Clinical_RF': all_results_m2['PIRADS+Clinical']['RF']['y_pred'],
    'PIRADS_Clinical_XGB': all_results_m2['PIRADS+Clinical']['XGBoost']['y_pred'],
    'Radiomics_LR': all_results_m2['Radiomics']['LR']['y_pred'],
    'Radiomics_RF': all_results_m2['Radiomics']['RF']['y_pred'],
    'Radiomics_XGB': all_results_m2['Radiomics']['XGBoost']['y_pred'],
    'Radiomics_Clinical_LR': all_results_m2['Radiomics+Clinical']['LR']['y_pred'],
    'Radiomics_Clinical_RF': all_results_m2['Radiomics+Clinical']['RF']['y_pred'],
    'Radiomics_Clinical_XGB': all_results_m2['Radiomics+Clinical']['XGBoost']['y_pred'],
    'Combined_LR': all_results_m2['Combined']['LR']['y_pred'],
    'Combined_RF': all_results_m2['Combined']['RF']['y_pred'],
    'Combined_XGB': all_results_m2['Combined']['XGBoost']['y_pred']
})
pred_data_m2.to_csv(os.path.join(OUTPUT_DIR, 'per_lesion_m2_predictions.csv'), index=False)
print(f"  Saved: per_lesion_m2_predictions.csv ({len(pred_data_m2)} lesions)")

# ============================================================================
# COMPREHENSIVE DELONG TESTS (For reference - use R pROC for final analysis)
# ============================================================================

print("\n" + "="*80)
print("[5/6] COMPREHENSIVE DELONG TESTS (Python - for reference)")
print("="*80)

delong_results = []

# Model 1 comparisons
print("\nModel 1: Cancer Detection")
comparisons_m1 = [
    ('PIRADS+Clinical', 'PIRADS'),
    ('Radiomics', 'PIRADS'),
    ('Radiomics+Clinical', 'PIRADS'),
    ('Combined', 'PIRADS'),
    ('Radiomics', 'PIRADS+Clinical'),
    ('Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Combined', 'PIRADS+Clinical'),
    ('Radiomics+Clinical', 'Radiomics'),
    ('Combined', 'Radiomics'),
    ('Combined', 'Radiomics+Clinical'),
]

for model1, model2 in comparisons_m1:
    delta, p = delong_test(y_test_m1.values, best_m1[model1]['y_pred'], best_m1[model2]['y_pred'])
    print(f"  {model1:25s} vs {model2:25s}: Δ={delta:+.3f}, p={p:.4f}")
    delong_results.append({
        'Model': 'Cancer Detection',
        'Comparison': f"{model1} vs {model2}",
        'AUC_diff': delta,
        'p_value': p
    })

# Model 2 comparisons
print("\nModel 2: Risk Stratification")
comparisons_m2 = [
    ('PIRADS+Clinical', 'PIRADS'),
    ('Radiomics', 'PIRADS'),
    ('Radiomics+Clinical', 'PIRADS'),
    ('Combined', 'PIRADS'),
    ('Radiomics', 'PIRADS+Clinical'),
    ('Radiomics+Clinical', 'PIRADS+Clinical'),
    ('Combined', 'PIRADS+Clinical'),
    ('Radiomics+Clinical', 'Radiomics'),
    ('Combined', 'Radiomics'),
    ('Combined', 'Radiomics+Clinical'),
]

for model1, model2 in comparisons_m2:
    delta, p = delong_test(y_test_m2.values, best_m2[model1]['y_pred'], best_m2[model2]['y_pred'])
    print(f"  {model1:25s} vs {model2:25s}: Δ={delta:+.3f}, p={p:.4f}")
    delong_results.append({
        'Model': 'Risk Stratification',
        'Comparison': f"{model1} vs {model2}",
        'AUC_diff': delta,
        'p_value': p
    })

# Save DeLong test results
df_delong = pd.DataFrame(delong_results)
df_delong.to_csv(os.path.join(OUTPUT_DIR, 'delong_test_results_python.csv'), index=False)
print(f"\nSaved Python DeLong test results (use R pROC for final analysis)")

# ============================================================================
# SAVE DETAILED RESULTS
# ============================================================================

print("\n" + "="*80)
print("[6/6] SAVING DETAILED RESULTS AND VISUALIZATIONS")
print("="*80)

# Create comprehensive results table
rows = []
for task, results, y_test in [
    ('Cancer Detection', all_results_m1, y_test_m1),
    ('Risk Stratification', all_results_m2, y_test_m2)
]:
    for model_type, classifiers in results.items():
        for clf_name, clf_results in classifiers.items():
            rows.append({
                'Task': task,
                'Model_Type': model_type,
                'Classifier': clf_name,
                'AUC': clf_results['auc'],
                'CI_lower': clf_results['ci'][0],
                'CI_upper': clf_results['ci'][1],
                'Brier_Score': clf_results['brier']
            })

df_results = pd.DataFrame(rows)
df_results.to_csv(os.path.join(OUTPUT_DIR, 'all_results_detailed.csv'), index=False)
print(f"  Saved: all_results_detailed.csv")

# Save best performers
best_rows = []
for task, best_dict in [('Cancer Detection', best_m1), ('Risk Stratification', best_m2)]:
    for model_type, result in best_dict.items():
        best_rows.append({
            'Task': task,
            'Model_Type': model_type,
            'Best_Classifier': result['clf_name'],
            'AUC': result['auc'],
            'CI_lower': result['ci'][0],
            'CI_upper': result['ci'][1],
            'Brier_Score': result['brier']
        })

df_best = pd.DataFrame(best_rows)
df_best.to_csv(os.path.join(OUTPUT_DIR, 'best_performers.csv'), index=False)
print(f"  Saved: best_performers.csv")

# ============================================================================
# COMPREHENSIVE VISUALIZATION: ROC + CALIBRATION
# ============================================================================

fig = plt.figure(figsize=(25, 16))
gs = fig.add_gridspec(4, 5, hspace=0.35, wspace=0.35)

# ROW 0: Model 1 ROC curves
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[0, i])
    classifiers = all_results_m1[model_type]
    for clf_name, clf_results in classifiers.items():
        fpr, tpr, _ = roc_curve(y_test_m1, clf_results['y_pred'])
        linestyle = '-' if clf_name == best_m1[model_type]['clf_name'] else '--'
        linewidth = 2.5 if clf_name == best_m1[model_type]['clf_name'] else 1.5
        ax.plot(fpr, tpr, label=f"{clf_name} ({clf_results['auc']:.3f})",
                linewidth=linewidth, linestyle=linestyle)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
    ax.set_xlabel('1 - Specificity', fontsize=10)
    ax.set_ylabel('Sensitivity', fontsize=10)
    title = model_type.replace('+', '\n+') if '+' in model_type else model_type
    ax.set_title(f'M1: {title} - ROC', fontweight='bold', fontsize=11)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

# ROW 1: Model 1 Calibration curves
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[1, i])
    classifiers = all_results_m1[model_type]
    for clf_name, clf_results in classifiers.items():
        frac_pos, mean_pred = calibration_curve(y_test_m1, clf_results['y_pred'],
                                                 n_bins=5, strategy='quantile')
        linestyle = '-' if clf_name == best_m1[model_type]['clf_name'] else '--'
        linewidth = 2.5 if clf_name == best_m1[model_type]['clf_name'] else 1.5
        ax.plot(mean_pred, frac_pos, 'o-', label=f"{clf_name}",
                markersize=6, linewidth=linewidth, linestyle=linestyle)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Perfect')
    ax.set_xlabel('Predicted Probability', fontsize=10)
    ax.set_ylabel('Observed Probability', fontsize=10)
    title = model_type.replace('+', '\n+') if '+' in model_type else model_type
    ax.set_title(f'M1: {title} - Calibration', fontweight='bold', fontsize=11)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

# ROW 2: Model 2 ROC curves
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[2, i])
    classifiers = all_results_m2[model_type]
    for clf_name, clf_results in classifiers.items():
        fpr, tpr, _ = roc_curve(y_test_m2, clf_results['y_pred'])
        linestyle = '-' if clf_name == best_m2[model_type]['clf_name'] else '--'
        linewidth = 2.5 if clf_name == best_m2[model_type]['clf_name'] else 1.5
        ax.plot(fpr, tpr, label=f"{clf_name} ({clf_results['auc']:.3f})",
                linewidth=linewidth, linestyle=linestyle)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3)
    ax.set_xlabel('1 - Specificity', fontsize=10)
    ax.set_ylabel('Sensitivity', fontsize=10)
    title = model_type.replace('+', '\n+') if '+' in model_type else model_type
    ax.set_title(f'M2: {title} - ROC', fontweight='bold', fontsize=11)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

# ROW 3: Model 2 Calibration curves
for i, model_type in enumerate(MODEL_ORDER):
    ax = fig.add_subplot(gs[3, i])
    classifiers = all_results_m2[model_type]
    for clf_name, clf_results in classifiers.items():
        frac_pos, mean_pred = calibration_curve(y_test_m2, clf_results['y_pred'],
                                                 n_bins=5, strategy='quantile')
        linestyle = '-' if clf_name == best_m2[model_type]['clf_name'] else '--'
        linewidth = 2.5 if clf_name == best_m2[model_type]['clf_name'] else 1.5
        ax.plot(mean_pred, frac_pos, 'o-', label=f"{clf_name}",
                markersize=6, linewidth=linewidth, linestyle=linestyle)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.3, label='Perfect')
    ax.set_xlabel('Predicted Probability', fontsize=10)
    ax.set_ylabel('Observed Probability', fontsize=10)
    title = model_type.replace('+', '\n+') if '+' in model_type else model_type
    ax.set_title(f'M2: {title} - Calibration', fontweight='bold', fontsize=11)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

plt.suptitle('Per-Lesion: 5-Model ROC and Calibration Curves (Best Classifier in Solid Line)',
             fontsize=16, fontweight='bold', y=0.995)
plt.savefig(os.path.join(OUTPUT_DIR, 'roc_calibration_comprehensive.png'), dpi=300, bbox_inches='tight')
print(f"  Saved: roc_calibration_comprehensive.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nResults saved to: {OUTPUT_DIR}")
print(f"\nKey files:")
print(f"  - per_lesion_m1_predictions.csv: M1 predictions for R pROC analysis")
print(f"  - per_lesion_m2_predictions.csv: M2 predictions for R pROC analysis")
print(f"  - delong_test_results_python.csv: Python DeLong p-values (reference only)")
print(f"  - roc_calibration_comprehensive.png: ROC + Calibration plots")
print(f"  - all_results_detailed.csv: All classifier results")
print(f"  - best_performers.csv: Best classifier for each model type")
print(f"\nNOTE: Use R pROC package for final DeLong test analysis")
print(f"\nModel definitions:")
print(f"  1. PIRADS: PIRADS only")
print(f"  2. PIRADS+Clinical: PIRADS + Age + PSA + prostate_volume")
print(f"  3. Radiomics: Radiomics features only")
print(f"  4. Radiomics+Clinical: Radiomics + Age + PSA + prostate_volume (NO PIRADS)")
print(f"  5. Combined: All features (PIRADS + Clinical + Radiomics)")
