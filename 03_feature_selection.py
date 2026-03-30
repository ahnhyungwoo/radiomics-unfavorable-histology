"""
Feature Selection - EXCLUDING diagnostics_Image features
=========================================================
Same as final_4methods_feature_selection.py but excluding:
- T2_diagnostics_Image-Mean
- T2_diagnostics_Image-Minimum
- T2_diagnostics_Image-Maximum
- ADC_diagnostics_Image-Mean
- ADC_diagnostics_Image-Minimum
- ADC_diagnostics_Image-Maximum

These are whole-image statistics, NOT lesion-specific features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.inspection import permutation_importance
import os
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_FILE = "./data"
TRAIN_PATIENTS_FILE = "./data"
OUTPUT_DIR = "./data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_FEATURES = 10

print("="*80)
print("FEATURE SELECTION - EXCLUDING diagnostics_Image FEATURES")
print("="*80)

# Load data
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
df_train_patients = pd.read_csv(TRAIN_PATIENTS_FILE)

train_patient_ids = set(df_train_patients['patient_id'].astype(str))
df['patient_id_str'] = df['patient_id'].astype(str)
df_train = df[df['patient_id_str'].isin(train_patient_ids)].copy()

print(f"\nTraining set: {len(df_train)} lesions")

# Get radiomics features - EXCLUDING diagnostics_Image
radiomics_cols = [c for c in df.columns
                  if (c.startswith('T2_') or c.startswith('ADC_') or
                      c.startswith('original_') or c.startswith('diagnostics_'))
                  and 'diagnostics_Image' not in c]  # <-- KEY CHANGE

# Verify exclusion
excluded = [c for c in df.columns if 'diagnostics_Image' in c]
print(f"\n*** EXCLUDED features ({len(excluded)}): ***")
for c in excluded:
    print(f"  - {c}")

print(f"\nTotal radiomics features (after exclusion): {len(radiomics_cols)}")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def permutation_importance_selection(X, y, n_features=10, n_repeats=30):
    """Permutation Importance - measures actual predictive power"""
    model = LogisticRegression(penalty='l2', C=1.0, max_iter=2000,
                               random_state=RANDOM_STATE)
    model.fit(X, y)

    perm_importance = permutation_importance(
        model, X, y, n_repeats=n_repeats,
        random_state=RANDOM_STATE, n_jobs=-1
    )

    importance_scores = perm_importance.importances_mean
    top_idx = np.argsort(importance_scores)[-n_features:]

    return top_idx, importance_scores

# ============================================================================
# MODEL 1: CANCER DETECTION
# ============================================================================

print("\n" + "="*80)
print("MODEL 1: CANCER DETECTION (Cancer vs Benign)")
print("="*80)

df_train['cancer'] = (df_train['final_label'] >= 1).astype(int)
X_train_m1 = df_train[radiomics_cols].fillna(df_train[radiomics_cols].median())
y_train_m1 = df_train['cancer']

X_train_m1 = np.nan_to_num(X_train_m1, nan=0.0, posinf=0.0, neginf=0.0)

# Standardize
scaler_m1 = StandardScaler()
X_train_scaled_m1 = scaler_m1.fit_transform(X_train_m1)

# Non-negative for chi2
X_train_nonneg_m1 = X_train_scaled_m1 - X_train_scaled_m1.min() + 1e-10

feature_names_m1 = [str(c) for c in radiomics_cols]

selection_results_m1 = {}

# Method 1: LASSO
print("\n[1/4] LASSO (L1 regularization)...")
lasso = LogisticRegression(penalty='l1', solver='saga', max_iter=2000,
                           random_state=RANDOM_STATE)
lasso.fit(X_train_scaled_m1, y_train_m1)
lasso_importance = np.abs(lasso.coef_[0])
lasso_top_idx = np.argsort(lasso_importance)[-N_FEATURES:]
lasso_features = [feature_names_m1[i] for i in lasso_top_idx]
lasso_scores = [lasso_importance[i] for i in lasso_top_idx]
selection_results_m1['LASSO'] = list(zip(lasso_features, lasso_scores))
print(f"  Selected {len(lasso_features)} features")

# Method 2: RFE (Recursive Feature Elimination)
print("\n[2/4] RFE (backward elimination)...")
base_estimator = LogisticRegression(penalty='l2', max_iter=2000, random_state=RANDOM_STATE)
rfe = RFE(estimator=base_estimator, n_features_to_select=N_FEATURES, step=1)
rfe.fit(X_train_scaled_m1, y_train_m1)
rfe_selected = rfe.support_
rfe_ranking = rfe.ranking_
rfe_top_idx = np.where(rfe_selected)[0]
rfe_features = [feature_names_m1[i] for i in rfe_top_idx]
rfe_scores = [1.0 / rfe_ranking[i] for i in rfe_top_idx]
selection_results_m1['RFE'] = list(zip(rfe_features, rfe_scores))
print(f"  Selected {len(rfe_features)} features")

# Method 3: Chi-square
print("\n[3/4] Chi-square (statistical test)...")
chi2_selector = SelectKBest(chi2, k=N_FEATURES)
chi2_selector.fit(X_train_nonneg_m1, y_train_m1)
chi2_scores = chi2_selector.scores_
chi2_top_idx = np.argsort(chi2_scores)[-N_FEATURES:]
chi2_features = [feature_names_m1[i] for i in chi2_top_idx]
chi2_scores_top = [chi2_scores[i] for i in chi2_top_idx]
selection_results_m1['Chi-square'] = list(zip(chi2_features, chi2_scores_top))
print(f"  Selected {len(chi2_features)} features")

# Method 4: Permutation Importance
print("\n[4/4] Permutation Importance (predictive power)...")
perm_idx_m1, perm_scores_m1 = permutation_importance_selection(X_train_scaled_m1, y_train_m1,
                                                                N_FEATURES, n_repeats=30)
perm_features_m1 = [feature_names_m1[i] for i in perm_idx_m1]
perm_scores_top_m1 = [perm_scores_m1[i] for i in perm_idx_m1]
selection_results_m1['Permutation Importance'] = list(zip(perm_features_m1, perm_scores_top_m1))
print(f"  Selected {len(perm_features_m1)} features")

# Create consensus
all_features_m1 = []
for method, features in selection_results_m1.items():
    all_features_m1.extend([f[0] for f in features])

feature_counts_m1 = Counter(all_features_m1)
consensus_m1 = sorted(feature_counts_m1.items(), key=lambda x: x[1], reverse=True)

print("\n[Consensus] Features selected by multiple methods:")
print(f"  Total unique features: {len(consensus_m1)}")
print(f"  Features selected by 4/4 methods: {sum(1 for _, c in consensus_m1 if c == 4)}")
print(f"  Features selected by 3/4 methods: {sum(1 for _, c in consensus_m1 if c == 3)}")
print(f"  Features selected by 2/4 methods: {sum(1 for _, c in consensus_m1 if c == 2)}")
print(f"\n  Top 10 consensus features:")
for i, (feat, count) in enumerate(consensus_m1[:10], 1):
    print(f"    {i}. {feat} ({count}/4 methods)")

# Final selection: features with ≥2 methods (≥50% agreement)
final_features_m1 = [f for f, c in consensus_m1 if c >= 2][:N_FEATURES]
print(f"\n  Final selection (2/4 consensus): {len(final_features_m1)} features")

# ============================================================================
# MODEL 2: RISK STRATIFICATION
# ============================================================================

print("\n" + "="*80)
print("MODEL 2: RISK STRATIFICATION (Unfavorable vs Favorable)")
print("="*80)

df_train_cancer = df_train[df_train['cancer'] == 1].copy()
df_train_cancer['unfavorable'] = (df_train_cancer['final_label'] == 2).astype(int)

X_train_m2 = df_train_cancer[radiomics_cols].fillna(df_train_cancer[radiomics_cols].median())
y_train_m2 = df_train_cancer['unfavorable']

X_train_m2 = np.nan_to_num(X_train_m2, nan=0.0, posinf=0.0, neginf=0.0)

scaler_m2 = StandardScaler()
X_train_scaled_m2 = scaler_m2.fit_transform(X_train_m2)

X_train_nonneg_m2 = X_train_scaled_m2 - X_train_scaled_m2.min() + 1e-10

feature_names_m2 = [str(c) for c in radiomics_cols]

selection_results_m2 = {}

# Method 1: LASSO
print("\n[1/4] LASSO (L1 regularization)...")
lasso = LogisticRegression(penalty='l1', solver='saga', max_iter=2000,
                           random_state=RANDOM_STATE)
lasso.fit(X_train_scaled_m2, y_train_m2)
lasso_importance = np.abs(lasso.coef_[0])
lasso_top_idx = np.argsort(lasso_importance)[-N_FEATURES:]
lasso_features = [feature_names_m2[i] for i in lasso_top_idx]
lasso_scores = [lasso_importance[i] for i in lasso_top_idx]
selection_results_m2['LASSO'] = list(zip(lasso_features, lasso_scores))
print(f"  Selected {len(lasso_features)} features")

# Method 2: RFE
print("\n[2/4] RFE (backward elimination)...")
base_estimator = LogisticRegression(penalty='l2', max_iter=2000, random_state=RANDOM_STATE)
rfe = RFE(estimator=base_estimator, n_features_to_select=N_FEATURES, step=1)
rfe.fit(X_train_scaled_m2, y_train_m2)
rfe_selected = rfe.support_
rfe_ranking = rfe.ranking_
rfe_top_idx = np.where(rfe_selected)[0]
rfe_features = [feature_names_m2[i] for i in rfe_top_idx]
rfe_scores = [1.0 / rfe_ranking[i] for i in rfe_top_idx]
selection_results_m2['RFE'] = list(zip(rfe_features, rfe_scores))
print(f"  Selected {len(rfe_features)} features")

# Method 3: Chi-square
print("\n[3/4] Chi-square (statistical test)...")
chi2_selector = SelectKBest(chi2, k=N_FEATURES)
chi2_selector.fit(X_train_nonneg_m2, y_train_m2)
chi2_scores = chi2_selector.scores_
chi2_top_idx = np.argsort(chi2_scores)[-N_FEATURES:]
chi2_features = [feature_names_m2[i] for i in chi2_top_idx]
chi2_scores_top = [chi2_scores[i] for i in chi2_top_idx]
selection_results_m2['Chi-square'] = list(zip(chi2_features, chi2_scores_top))
print(f"  Selected {len(chi2_features)} features")

# Method 4: Permutation Importance
print("\n[4/4] Permutation Importance (predictive power)...")
perm_idx_m2, perm_scores_m2 = permutation_importance_selection(X_train_scaled_m2, y_train_m2,
                                                                N_FEATURES, n_repeats=30)
perm_features_m2 = [feature_names_m2[i] for i in perm_idx_m2]
perm_scores_top_m2 = [perm_scores_m2[i] for i in perm_idx_m2]
selection_results_m2['Permutation Importance'] = list(zip(perm_features_m2, perm_scores_top_m2))
print(f"  Selected {len(perm_features_m2)} features")

# Create consensus
all_features_m2 = []
for method, features in selection_results_m2.items():
    all_features_m2.extend([f[0] for f in features])

feature_counts_m2 = Counter(all_features_m2)
consensus_m2 = sorted(feature_counts_m2.items(), key=lambda x: x[1], reverse=True)

print("\n[Consensus] Features selected by multiple methods:")
print(f"  Total unique features: {len(consensus_m2)}")
print(f"  Features selected by 4/4 methods: {sum(1 for _, c in consensus_m2 if c == 4)}")
print(f"  Features selected by 3/4 methods: {sum(1 for _, c in consensus_m2 if c == 3)}")
print(f"  Features selected by 2/4 methods: {sum(1 for _, c in consensus_m2 if c == 2)}")
print(f"\n  Top 10 consensus features:")
for i, (feat, count) in enumerate(consensus_m2[:10], 1):
    print(f"    {i}. {feat} ({count}/4 methods)")

# Final selection
final_features_m2 = [f for f, c in consensus_m2 if c >= 2][:N_FEATURES]
print(f"\n  Final selection (2/4 consensus): {len(final_features_m2)} features")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save detailed selection results
for model_name, selection_results, consensus in [
    ('model1', selection_results_m1, consensus_m1),
    ('model2', selection_results_m2, consensus_m2)
]:
    # Detailed by method
    rows = []
    for method, features in selection_results.items():
        for rank, (feature, score) in enumerate(features, 1):
            rows.append({
                'Method': method,
                'Rank': rank,
                'Feature': feature,
                'Score': score,
                'Consensus_Count': dict(consensus).get(feature, 0)
            })

    df_details = pd.DataFrame(rows)
    df_details = df_details.sort_values(['Consensus_Count', 'Method', 'Rank'],
                                       ascending=[False, True, True])
    df_details.to_csv(os.path.join(OUTPUT_DIR, f'{model_name}_selection_details.csv'), index=False)

    # Consensus ranking
    df_consensus = pd.DataFrame(consensus, columns=['Feature', 'Selected_by_n_methods'])
    df_consensus.to_csv(os.path.join(OUTPUT_DIR, f'{model_name}_consensus_ranking.csv'), index=False)

    print(f"  Saved {model_name} results")

# Save final selected features
pd.DataFrame({'feature': final_features_m1, 'rank': range(1, len(final_features_m1)+1)}).to_csv(
    os.path.join(OUTPUT_DIR, 'model1_selected_features.csv'), index=False)

pd.DataFrame({'feature': final_features_m2, 'rank': range(1, len(final_features_m2)+1)}).to_csv(
    os.path.join(OUTPUT_DIR, 'model2_selected_features.csv'), index=False)

# Verify no diagnostics_Image in selected features
print("\n" + "="*80)
print("VERIFICATION: No diagnostics_Image features in selection")
print("="*80)
print("\nModel 1 selected features:")
for i, f in enumerate(final_features_m1, 1):
    diag = ' *** ERROR: DIAGNOSTICS_IMAGE! ***' if 'diagnostics_Image' in f else ' [OK]'
    print(f"  {i}. {f}{diag}")

print("\nModel 2 selected features:")
for i, f in enumerate(final_features_m2, 1):
    diag = ' *** ERROR: DIAGNOSTICS_IMAGE! ***' if 'diagnostics_Image' in f else ' [OK]'
    print(f"  {i}. {f}{diag}")

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nOutput: {OUTPUT_DIR}")
