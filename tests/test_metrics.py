from __future__ import annotations

import numpy as np
import pytest

from ios_eval.metrics import compute_core_metrics, evaluate_threshold_range, find_optimal_threshold


def test_compute_core_metrics_matches_known_confusion_matrix() -> None:
    metrics = compute_core_metrics(
        y_true=[0, 0, 0, 1, 1, 1],
        y_pred=[0, 1, 0, 1, 0, 1],
        y_prob=[0.1, 0.7, 0.2, 0.8, 0.4, 0.9],
    )

    assert metrics["tn"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 2
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["fpr"] == pytest.approx(1 / 3)
    assert metrics["roc_auc"] == pytest.approx(8 / 9)
    assert metrics["average_precision"] == pytest.approx(0.9166666667)


def test_threshold_sweep_returns_requested_candidates() -> None:
    frame = evaluate_threshold_range(
        [0, 1, 0, 1],
        [0.1, 0.8, 0.4, 0.6],
        thresholds=[0.25, 0.5, 0.75],
    )

    assert frame.index.tolist() == [0.25, 0.5, 0.75]
    assert frame.loc[0.5, "f1"] == pytest.approx(1.0)
    assert frame.loc[0.75, "recall"] == pytest.approx(0.5)


def test_threshold_selection_prefers_higher_threshold_on_tie() -> None:
    threshold, metrics = find_optimal_threshold(
        [0, 1],
        [0.1, 0.9],
        thresholds=[0.2, 0.5, 0.8],
    )

    assert threshold == 0.8
    assert metrics["f1"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("y_true", "y_pred", "y_prob", "message"),
    [
        ([], [], None, "y_true cannot be empty"),
        ([0, 2], [0, 1], None, "binary labels"),
        ([0, 1], [0], None, "same length"),
        ([0, 1], [0, 1], [0.2], "same length"),
        ([0, 1], [0, 1], [0.2, np.nan], "finite probabilities"),
        ([0, 1], [0, 1], [0.2, 1.1], "between 0 and 1"),
    ],
)
def test_compute_core_metrics_rejects_malformed_inputs(y_true, y_pred, y_prob, message) -> None:
    with pytest.raises(ValueError, match=message):
        compute_core_metrics(y_true, y_pred, y_prob)


def test_single_class_metrics_are_explicitly_undefined_for_ranking() -> None:
    metrics = compute_core_metrics([0, 0], [0, 0], [0.1, 0.2])

    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["fpr"] == 0.0


def test_threshold_helpers_reject_invalid_candidates_and_metric() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        evaluate_threshold_range([0, 1], [0.1, 0.9], thresholds=[0.5, 0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_threshold_range([0, 1], [0.1, 0.9], thresholds=[-0.1])
    with pytest.raises(ValueError, match="metric must be"):
        find_optimal_threshold([0, 1], [0.1, 0.9], metric="accuracy")
