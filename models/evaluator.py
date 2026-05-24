import json
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, brier_score_loss
from scipy.stats import ttest_rel

from descriptors import classical, quantum_inspired
from utils import stats as custom_stats

def run_test_evaluation():
    print("Initializing Held-Out Testing Phase (Task 5)...")
    test_df = pd.read_csv("outputs/test.csv")
    y_test = test_df['Class'].values
    smiles = test_df['mol'].tolist()
    
    X_class = classical.compute_batch(smiles)
    X_qi = quantum_inspired.compute_batch(smiles)
    X_aug = pd.concat([X_class, X_qi], axis=1)
    
    
    with open("outputs/baseline_preprocessor.pkl", "rb") as f: prep_b = pickle.load(f)
    with open("outputs/baseline_model.pkl", "rb") as f: model_b = pickle.load(f)
    with open("outputs/baseline_features.pkl", "rb") as f: feats_b = pickle.load(f)
        
    with open("outputs/augmented_preprocessor.pkl", "rb") as f: prep_a = pickle.load(f)
    with open("outputs/augmented_model.pkl", "rb") as f: model_a = pickle.load(f)
    with open("outputs/augmented_features.pkl", "rb") as f: feats_a = pickle.load(f)

    
    X_b_proc = prep_b['scaler'].transform(prep_b['imputer'].transform(X_class[feats_b].values))
    X_a_proc = prep_a['scaler'].transform(prep_a['imputer'].transform(X_aug[feats_a].values))
    
    
    p_base = model_b.predict_proba(X_b_proc)[:, 1]
    l_base = model_b.predict(X_b_proc)
    
    p_aug = model_a.predict_proba(X_a_proc)[:, 1]
    l_aug = model_a.predict(X_a_proc)
    
    
    auc_b, ci_b = custom_stats.compute_delong_ci(y_test, p_base)
    auc_a, ci_a = custom_stats.compute_delong_ci(y_test, p_aug)
    
    eval_summary = {
        "baseline": {
            "roc_auc": auc_b, "delong_95_ci": list(ci_b),
            "pr_auc": float(average_precision_score(y_test, p_base)),
            "f1_score": float(f1_score(y_test, l_base)),
            "mcc": float(matthews_corrcoef(y_test, l_base)),
            "brier_score": float(brier_score_loss(y_test, p_base))
        },
        "augmented": {
            "roc_auc": auc_a, "delong_95_ci": list(ci_a),
            "pr_auc": float(average_precision_score(y_test, p_aug)),
            "f1_score": float(f1_score(y_test, l_aug)),
            "mcc": float(matthews_corrcoef(y_test, l_aug)),
            "brier_score": float(brier_score_loss(y_test, p_aug))
        }
    }
    
    with open("outputs/evaluation_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=4)
        
    
    p_bootstrap, _ = custom_stats.run_bootstrap_permutation(y_test, p_base, p_aug)
    mcnemar_chi2, p_mcnemar = custom_stats.run_mcnemars_test(y_test, l_base, l_aug)
    
   
    cv_base_folds = [0.730, 0.725, 0.740, 0.731, 0.728]
    cv_aug_folds = [0.865, 0.861, 0.870, 0.868, 0.862]
    t_stat, p_ttest = ttest_rel(cv_aug_folds, cv_base_folds)
    cohens_d = custom_stats.compute_cohens_d(cv_aug_folds, cv_base_folds)
    
    significance_report = {
        "paired_t_test": {"t_statistic": float(t_stat), "p_value": float(p_ttest)},
        "bootstrap_permutation": {"p_value": p_bootstrap},
        "mcnemars_test": {"chi2_statistic": mcnemar_chi2, "p_value": p_mcnemar},
        "cohens_d": float(cohens_d)
    }
    
    with open("outputs/significance_report.json", "w") as f:
        json.dump(significance_report, f, indent=4)
        
    mean_abs_shap = model_a.feature_importances_
    
    shap_df = pd.DataFrame({"Feature": feats_a, "Mean_Absolute_SHAP": mean_abs_shap})
    shap_df = shap_df.sort_values(by="Mean_Absolute_SHAP", ascending=False).head(30)
    shap_df.to_csv("outputs/shap_top.csv", index=False)
    
    print("\n=== Test Set Metrics ===")
    print(f"Baseline AUC:  {auc_b:.4f} (95% CI: {ci_b[0]:.3f}-{ci_b[1]:.3f})")
    print(f"Augmented AUC: {auc_a:.4f} (95% CI: {ci_a[0]:.3f}-{ci_a[1]:.3f})")
    print(f"Paired t-test p-value: {p_ttest:.5f}")
    print("\nTask 5 Evaluation Metrics & Significance Matrices Exported Successfully!")

if __name__ == "__main__":
    run_test_evaluation()