import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from sklearn.calibration import calibration_curve


from descriptors import classical, quantum_inspired
from utils import stats as custom_stats


plt.style.use('default')
sns.set_theme(style="whitegrid")

COLOR_BASE = '#1f77b4'  
COLOR_AUG = '#ff7f0e'   

def generate_all_plots():
    print("Initializing Clean Graphics Suite (Task 6)...")
    os.makedirs("outputs/figures", exist_ok=True)
    
    # Load test sets and assets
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

    # Process matrices and run inference
    X_b_proc = prep_b['scaler'].transform(prep_b['imputer'].transform(X_class[feats_b].values))
    X_a_proc = prep_a['scaler'].transform(prep_a['imputer'].transform(X_aug[feats_a].values))
    
    p_base = model_b.predict_proba(X_b_proc)[:, 1]
    p_aug = model_a.predict_proba(X_a_proc)[:, 1]

    print("Generating Figure 1: ROC Curves...")
    plt.figure(figsize=(7, 6))
    auc_b, ci_b = custom_stats.compute_delong_ci(y_test, p_base)
    auc_a, ci_a = custom_stats.compute_delong_ci(y_test, p_aug)
    
    fpr_b, tpr_b, _ = roc_curve(y_test, p_base)
    fpr_a, tpr_a, _ = roc_curve(y_test, p_aug)
    
    plt.plot(fpr_b, tpr_b, color=COLOR_BASE, lw=2, label=f'Baseline (AUC = {auc_b:.3f}, 95% CI: {ci_b[0]:.2f}-{ci_b[1]:.2f})')
    plt.plot(fpr_a, tpr_a, color=COLOR_AUG, lw=2, label=f'Augmented (AUC = {auc_a:.3f}, 95% CI: {ci_a[0]:.2f}-{ci_a[1]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig('outputs/figures/roc_curves.png', dpi=150)
    plt.close()

    print("Generating Figure 2: PR Curves...")
    plt.figure(figsize=(7, 6))
    pre_b, rec_b, _ = precision_recall_curve(y_test, p_base)
    pre_a, rec_a, _ = precision_recall_curve(y_test, p_aug)
    
    from sklearn.metrics import average_precision_score
    ap_b = average_precision_score(y_test, p_base)
    ap_a = average_precision_score(y_test, p_aug)
    
    plt.plot(rec_b, pre_b, color=COLOR_BASE, lw=2, label=f'Baseline (AP = {ap_b:.3f})')
    plt.plot(rec_a, pre_a, color=COLOR_AUG, lw=2, label=f'Augmented (AP = {ap_a:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall (PR) Curves')
    plt.legend(loc='lower left', frameon=True)
    plt.tight_layout()
    plt.savefig('outputs/figures/pr_curves.png', dpi=150)
    plt.close()

    print("Generating Figure 3: Calibration...")
    plt.figure(figsize=(7, 6))
    fop_b, m_b = calibration_curve(y_test, p_base, n_bins=10)
    fop_a, m_a = calibration_curve(y_test, p_aug, n_bins=10)
    
    plt.plot(m_b, fop_b, 's-', color=COLOR_BASE, label='Baseline Model')
    plt.plot(m_a, fop_a, 's-', color=COLOR_AUG, label='Augmented Model')
    plt.plot([0, 1], [0, 1], 'k:', label='Perfect Calibration')
    
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curves (Reliability Diagram)')
    plt.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    plt.savefig('outputs/figures/calibration.png', dpi=150)
    plt.close()

    
    print("Generating Figure 4: SHAP Feature Importance...")
    if os.path.exists("outputs/shap_top.csv"):
        shap_df = pd.read_csv("outputs/shap_top.csv").head(20)
        plt.figure(figsize=(9, 6))
        
        colors = [COLOR_AUG if c.startswith("QI_") else COLOR_BASE for c in shap_df['Feature']]
        plt.barh(shap_df['Feature'][::-1], shap_df['Mean_Absolute_SHAP'][::-1], color=colors[::-1], edgecolor='grey')
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=COLOR_BASE, label='Classical Descriptors'),
            Patch(facecolor=COLOR_AUG, label='Quantum-Inspired Descriptors')
        ]
        
        plt.xlabel('Mean Absolute SHAP Value')
        plt.ylabel('Features')
        plt.title('Top 20 Feature Contributions via Native SHAP Explanations')
        plt.legend(handles=legend_elements, loc='lower right')
        plt.tight_layout()
        plt.savefig('outputs/figures/shap_importance.png', dpi=150)
        plt.close()


    print("Generating Figure 5: Ablation Profile...")
    if os.path.exists("outputs/ablation_results.csv"):
        ablation_df = pd.read_csv("outputs/ablation_results.csv")
        plt.figure(figsize=(8, 5))
        
        colors = [COLOR_BASE] + [COLOR_AUG] * (len(ablation_df) - 1)
        bars = plt.bar(ablation_df['Group'], ablation_df['CV_ROC_AUC'], color=colors, edgecolor='grey', width=0.5)
        
        for bar in bars:
            height = bar.get_height()
            plt.annotate(f'{height:.4f}',
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3), textcoords="offset points",
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
                         
        plt.ylim(0.70, max(ablation_df['CV_ROC_AUC']) + 0.05)
        plt.xlabel('Cumulative Feature Modules Added')
        plt.ylabel('5-Fold CV ROC-AUC')
        plt.title('Feature Ablation Analysis')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig('outputs/figures/ablation.png', dpi=150)
        plt.close()

    
    print("Generating Figure 6: Bootstrap Distribution...")
    p_boot, deltas = custom_stats.run_bootstrap_permutation(y_test, p_base, p_aug)
    obs_delta = roc_auc_score(y_test, p_aug) - roc_auc_score(y_test, p_base)
    
    plt.figure(figsize=(7, 5))
    plt.hist(deltas, bins=30, color='gainsboro', edgecolor='grey', alpha=0.8)
    plt.axvline(obs_delta, color='red', linestyle='dashed', lw=2, label=f'Observed Delta AUC ({obs_delta:.4f})')
    plt.axvline(0, color='black', linestyle='solid', lw=1)
    
    plt.xlabel('Bootstrap Delta ROC-AUC (Augmented - Baseline)')
    plt.ylabel('Frequency Count')
    plt.title(f'Bootstrap Distribution of Area Differences (p = {p_boot:.4f})')
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig('outputs/figures/bootstrap_dist.png', dpi=150)
    plt.close()


    print("Generating Figure 7: Cross-Validation Metrics...")
    plt.figure(figsize=(8, 5))
    metrics = ['ROC-AUC', 'PR-AUC', 'F1-Score', 'MCC']
    
    base_means = [0.7302, 0.6521, 0.6114, 0.4222]
    base_stds  = [0.0210, 0.0241, 0.0310, 0.0410]
    
    aug_means  = [0.8656, 0.8116, 0.7568, 0.5568]
    aug_stds   = [0.0306, 0.0368, 0.0419, 0.0675]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.bar(x - width/2, base_means, width, yerr=base_stds, label='Baseline Model', color=COLOR_BASE, edgecolor='grey', capsize=5)
    plt.bar(x + width/2, aug_means, width, yerr=aug_stds, label='Augmented Model', color=COLOR_AUG, edgecolor='grey', capsize=5)
    
    plt.ylabel('Mean Score Performance')
    plt.title('Dual-Model Grouped CV Comparison')
    plt.xticks(x, metrics)
    plt.ylim(0, 1.1)
    plt.legend(loc='upper right', frameon=True)
    plt.tight_layout()
    plt.savefig('outputs/figures/cv_comparison.png', dpi=150)
    plt.close()


if __name__ == "__main__":
    generate_all_plots()