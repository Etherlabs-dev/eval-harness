"""
IOS Risk — Evaluation Harness
Core metrics module. Every model trained for IOS Risk is evaluated through these functions.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def compute_core_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    threshold: float = 0.5
) -> Dict[str, float]:
    if len(y_true) == 0:
        raise ValueError('y_true cannot be empty')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc_auc = roc_auc_score(y_true, y_prob) if y_prob is not None else None
    avg_precision = average_precision_score(y_true, y_prob) if y_prob is not None else None
    return {
        'precision':      float(precision),
        'recall':         float(recall),
        'f1':             float(f1),
        'fpr':            float(fpr),
        'tn':             int(tn),
        'fp':             int(fp),
        'fn':             int(fn),
        'tp':             int(tp),
        'roc_auc':        float(roc_auc) if roc_auc is not None else None,
        'avg_precision':  float(avg_precision) if avg_precision is not None else None,
    }

def evaluate_threshold_range(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> pd.DataFrame:

    if thresholds is None:
        thresholds = np.arange(0.0, 1.01, 0.05)

    rows = []
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        metrics = compute_core_metrics(y_true, y_pred, y_prob)
        metrics['threshold'] = round(float(thresh), 2)
        rows.append(metrics)

    return pd.DataFrame(rows).set_index('threshold')



def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, Dict[str, float]]:

    df = evaluate_threshold_range(y_true, y_prob)

    best_threshold = float(df[metric].idxmax())
    best_metrics   = df.loc[best_threshold].to_dict()
    best_metrics['threshold'] = best_threshold

    return best_threshold, best_metrics
