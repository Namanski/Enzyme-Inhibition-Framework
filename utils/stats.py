import numpy as np
from scipy import stats

def compute_cohens_d(b_folds, a_folds):
    """Computes practical effect size across fold populations (d > 0.8 = large)."""
    diff = np.array(b_folds) - np.array(a_folds)
    sd = np.std(diff, ddof=1)
    return np.mean(diff) / sd if sd != 0 else 0.0

def run_mcnemars_test(y_true, pred_baseline, pred_augmented):
    """Applies McNemar's test with the Yates continuity correction rule."""
    correct_base = (pred_baseline == y_true)
    correct_aug = (pred_augmented == y_true)
    
    
    b = np.sum(correct_base & ~correct_aug)
    c = np.sum(~correct_base & correct_aug)
    
    if (b + c) == 0:
        return 0.0, 1.0
        
    chi2 = (abs(b - c) - 1)**2 / (b + c)
    p_value = stats.chi2.sf(chi2, 1)
    return float(chi2), float(p_value)

def compute_delong_ci(y_true, y_pred):
    """Computes DeLong 95% Confidence Intervals for ROC-AUC."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    pos = y_pred[y_true == 1]
    neg = y_pred[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    
    if n_pos == 0 or n_neg == 0:
        return 0.5, (0.5, 0.5)
        
    
    v10 = np.zeros(n_pos)
    v01 = np.zeros(n_neg)
    for i in range(n_pos):
        v10[i] = np.mean(pos[i] > neg) + 0.5 * np.mean(pos[i] == neg)
    for j in range(n_neg):
        v01[j] = np.mean(pos > neg[j]) + 0.5 * np.mean(pos == neg[j])
        
    auc = np.mean(v10)
    var_v10 = np.var(v10, ddof=1) if n_pos > 1 else 0
    var_v01 = np.var(v01, ddof=1) if n_neg > 1 else 0
    
    se = np.sqrt(var_v10 / n_pos + var_v01 / n_neg)
    return float(auc), (float(max(0.0, auc - 1.96 * se)), float(min(1.0, auc + 1.96 * se)))

def run_bootstrap_permutation(y_true, proba_base, proba_aug, n_iterations=1000, seed=42):
    """Evaluates sample space variability using replacement boots."""
    np.random.seed(seed)
    y_true = np.asarray(y_true)
    proba_base = np.asarray(proba_base)
    proba_aug = np.asarray(proba_aug)
    n_samples = len(y_true)
    
    from sklearn.metrics import roc_auc_score
    deltas = []
    
    for _ in range(n_iterations):
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc_b = roc_auc_score(y_true[idx], proba_base[idx])
        auc_a = roc_auc_score(y_true[idx], proba_aug[idx])
        deltas.append(auc_a - auc_b)
        
    deltas = np.array(deltas)
    p_value = np.mean(deltas <= 0)
    return float(p_value), deltas