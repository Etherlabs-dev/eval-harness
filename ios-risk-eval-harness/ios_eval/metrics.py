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

