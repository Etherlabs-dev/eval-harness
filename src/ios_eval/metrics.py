"""Model-agnostic binary classification metrics and threshold selection."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeAlias

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

MetricValue: TypeAlias = float | int | None
MetricResult: TypeAlias = dict[str, MetricValue]


def _one_dimensional(name: str, values: Iterable[float]) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty")
    return array


def _binary_labels(name: str, values: Iterable[int]) -> np.ndarray:
    array = _one_dimensional(name, values)
    if not set(np.unique(array).tolist()).issubset({0, 1}):
        raise ValueError(f"{name} must contain only binary labels 0 and 1")
    return array.astype(int)


def _probabilities(values: Iterable[float]) -> np.ndarray:
    array = _one_dimensional("y_prob", values).astype(float)
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError("y_prob must contain finite probabilities between 0 and 1")
    return array


def compute_core_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_prob: Iterable[float] | None = None,
) -> MetricResult:
    """Compute operational and ranking metrics with explicit edge-case behavior."""

    true = _binary_labels("y_true", y_true)
    predicted = _binary_labels("y_pred", y_pred)
    if true.size != predicted.size:
        raise ValueError("y_true and y_pred must have the same length")

    probabilities = None if y_prob is None else _probabilities(y_prob)
    if probabilities is not None and true.size != probabilities.size:
        raise ValueError("y_true and y_prob must have the same length")

    tn, fp, fn, tp = confusion_matrix(true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    has_both_classes = np.unique(true).size == 2
    roc_auc = roc_auc_score(true, probabilities) if probabilities is not None and has_both_classes else None
    average_precision = (
        average_precision_score(true, probabilities)
        if probabilities is not None and has_both_classes
        else None
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "average_precision": float(average_precision) if average_precision is not None else None,
    }


def evaluate_threshold_range(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Evaluate candidate operating thresholds against one labeled split."""

    true = _binary_labels("y_true", y_true)
    probabilities = _probabilities(y_prob)
    if true.size != probabilities.size:
        raise ValueError("y_true and y_prob must have the same length")
    if thresholds is None:
        threshold_values = np.linspace(0.0, 1.0, 101)
    else:
        threshold_values = _one_dimensional("thresholds", thresholds).astype(float)
    if not np.isfinite(threshold_values).all() or np.any((threshold_values < 0) | (threshold_values > 1)):
        raise ValueError("thresholds must be finite values between 0 and 1")
    if np.unique(threshold_values).size != threshold_values.size:
        raise ValueError("thresholds must not contain duplicates")

    rows = []
    for threshold in threshold_values:
        predicted = (probabilities >= threshold).astype(int)
        metrics = compute_core_metrics(true, predicted, probabilities)
        metrics["threshold"] = float(threshold)
        rows.append(metrics)

    return pd.DataFrame(rows).set_index("threshold").sort_index()


def find_optimal_threshold(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    metric: str = "f1",
    thresholds: Iterable[float] | None = None,
) -> tuple[float, MetricResult]:
    """Select a threshold deterministically; ties prefer the higher threshold."""

    if metric not in {"f1", "precision", "recall"}:
        raise ValueError("metric must be one of: f1, precision, recall")

    frame = evaluate_threshold_range(y_true, y_prob, thresholds)
    best_score = frame[metric].max()
    best_threshold = float(frame.index[frame[metric] == best_score].max())
    best_metrics: MetricResult = frame.loc[best_threshold].to_dict()
    best_metrics["threshold"] = best_threshold

    return best_threshold, best_metrics
