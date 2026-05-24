import os
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, brier_score_loss


from descriptors import classical
from descriptors import quantum_inspired


XGB_PARAMS = {
    'n_estimators': 400,
    'max_depth': 5,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'objective': 'binary:logistic',
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist'
}

def load_and_engineer_features():
    """Loads split data frames and builds the comprehensive matrices."""
    print("Engineering features for Train and Validation sets... (This may take a moment)")
    train_df = pd.read_csv("outputs/train.csv")
    val_df = pd.read_csv("outputs/val.csv")
    
    
    X_train_class = classical.compute_batch(train_df['mol'].tolist())
    X_val_class = classical.compute_batch(val_df['mol'].tolist())
    
    
    X_train_qi = quantum_inspired.compute_batch(train_df['mol'].tolist())
    X_val_qi = quantum_inspired.compute_batch(val_df['mol'].tolist())
    
    
    X_train_augmented = pd.concat([X_train_class, X_train_qi], axis=1)
    X_val_augmented = pd.concat([X_val_class, X_val_qi], axis=1)
    
    return X_train_augmented, train_df['Class'].values, X_val_augmented, val_df['Class'].values

def evaluate_fold(X_tr, y_tr, X_va, y_va):
    """Handles leakage-free scaling and returns performance metrics."""
    
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    
    X_tr_proc = scaler.fit_transform(imputer.fit_transform(X_tr))
    X_va_proc = scaler.transform(imputer.transform(X_va))
    
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr_proc, y_tr)
    
    preds_proba = model.predict_proba(X_va_proc)[:, 1]
    preds_label = model.predict(X_va_proc)
    
    return {
        'auc': roc_auc_score(y_va, preds_proba),
        'pr_auc': average_precision_score(y_va, preds_proba),
        'f1': f1_score(y_va, preds_label),
        'mcc': matthews_corrcoef(y_va, preds_label),
        'brier': brier_score_loss(y_va, preds_proba)
    }

def run_cross_validation(X, y, feature_cols, model_name="Baseline"):
    """Runs a strict 5-fold Stratified CV loop."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    X_sub = X[feature_cols].values
    
    for train_idx, val_idx in skf.split(X_sub, y):
        metrics = evaluate_fold(X_sub[train_idx], y[train_idx], X_sub[val_idx], y[val_idx])
        fold_metrics.append(metrics)
        
    df_m = pd.DataFrame(fold_metrics)
    print(f"\n=== {model_name} 5-Fold CV Results ===")
    for col in df_m.columns:
        print(f"{col.upper()}: {df_m[col].mean():.4f} +/- {df_m[col].std():.4f}")
    return df_m['auc'].mean()

def run_ablation_study(X, y, classical_cols):
    """Evaluates features cumulatively to test programmatic value."""
    print("\nStarting Cumulative Ablation Study...")
    results = []
    
    
    current_features = list(classical_cols)
    auc = run_cross_validation(X, y, current_features, "Baseline Only")
    results.append({'Group': 'Baseline', 'CV_ROC_AUC': auc})
    
    
    groups = {
        ' + Group A (Charges)': 'QI_Charge_',
        ' + Group B (Polarizability)': 'QI_Polar_',
        ' + Group C (HOMO-LUMO)': 'QI_HOMO_',
        ' + Group D (Electronic Env)': 'QI_Elec_',
        ' + Group E (Electronegativity)': 'QI_EN_'
    }
    
    for label, prefix in groups.items():
        matched_cols = [c for c in X.columns if c.startswith(prefix)]
        current_features.extend(matched_cols)
        auc = run_cross_validation(X, y, current_features, label)
        results.append({'Group': label, 'CV_ROC_AUC': auc})
        
    df_ablation = pd.DataFrame(results)
    df_ablation.to_csv("outputs/ablation_results.csv", index=False)
    print("\nSaved cumulative ablation profiles to outputs/ablation_results.csv")

def save_final_production_model(X_train, y_train, X_val, y_val, feature_cols, prefix_name):
    """Combines train and validation data for structural final fits."""
    print(f"Training and saving final production system: {prefix_name}...")
    X_comb = pd.concat([X_train[feature_cols], X_val[feature_cols]], axis=0).values
    y_comb = np.concatenate([y_train, y_val])
    
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    X_comb_proc = scaler.fit_transform(imputer.fit_transform(X_comb))
    
    
    preprocessor = {'imputer': imputer, 'scaler': scaler}
    with open(f"outputs/{prefix_name}_preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
        
    
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_comb_proc, y_comb)
    with open(f"outputs/{prefix_name}_model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    
    with open(f"outputs/{prefix_name}_features.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

if __name__ == "__main__":
    
    os.makedirs("outputs", exist_ok=True)
    
    
    X_tr_aug, y_tr, X_va_aug, y_va = load_and_engineer_features()
    
    classical_cols = [c for c in X_tr_aug.columns if not c.startswith("QI_")]
    augmented_cols = list(X_tr_aug.columns)
    
    
    run_cross_validation(X_tr_aug, y_tr, classical_cols, "Baseline Model")
    
    
    run_cross_validation(X_tr_aug, y_tr, augmented_cols, "Augmented Model")
    
    
    run_ablation_study(X_tr_aug, y_tr, classical_cols)
    
    
    save_final_production_model(X_tr_aug, y_tr, X_va_aug, y_va, classical_cols, "baseline")
    save_final_production_model(X_tr_aug, y_tr, X_va_aug, y_va, augmented_cols, "augmented")
    print("\nTask 4 Dual-Model Pipeline executed completely!")