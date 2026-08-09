from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ios_eval.data_loader import prepare_data
from ios_eval.evaluation import evaluate_model, load_config, run_benchmark


def test_load_config_rejects_missing_malformed_and_empty_configs(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Configuration not found"):
        load_config(tmp_path / "missing.json")

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_config(malformed)

    empty = tmp_path / "empty.json"
    empty.write_text('{"models": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="at least one model"):
        load_config(empty)


def test_threshold_is_selected_on_validation_and_test_is_reported_separately(fraud_frame) -> None:
    splits = prepare_data(fraud_frame, random_state=42)
    result = evaluate_model(
        "Logistic Regression",
        {
            "type": "logistic_regression",
            "estimator": {"class_weight": "balanced", "max_iter": 300, "random_state": 42},
        },
        splits,
        threshold_metric="f1",
        thresholds=[0.25, 0.5, 0.75],
    )

    assert result["threshold_selection"]["split"] == "validation"
    assert result["threshold_selection"]["selected_threshold"] in {0.25, 0.5, 0.75}
    assert result["threshold_selection"]["validation_metrics"]
    assert result["test_metrics_at_selected_threshold"]["tn"] + result["test_metrics_at_selected_threshold"][
        "fp"
    ] == int((splits.y_test == 0).sum())


def test_final_test_labels_cannot_influence_selected_threshold(fraud_frame) -> None:
    splits = prepare_data(fraud_frame, random_state=42)
    model_config = {
        "type": "logistic_regression",
        "estimator": {"class_weight": "balanced", "max_iter": 300, "random_state": 42},
    }
    original = evaluate_model(
        "Logistic Regression",
        model_config,
        splits,
        threshold_metric="f1",
        thresholds=[0.25, 0.5, 0.75],
    )
    altered = evaluate_model(
        "Logistic Regression",
        model_config,
        replace(splits, y_test=1 - splits.y_test),
        threshold_metric="f1",
        thresholds=[0.25, 0.5, 0.75],
    )

    assert original["threshold_selection"] == altered["threshold_selection"]
    assert original["test_metrics_at_selected_threshold"] != altered["test_metrics_at_selected_threshold"]


def test_smote_resamples_only_the_training_partition(fraud_frame) -> None:
    splits = prepare_data(fraud_frame, random_state=42)
    result = evaluate_model(
        "SMOTE + Random Forest",
        {
            "type": "smote_random_forest",
            "smote": {"random_state": 42, "k_neighbors": 2},
            "estimator": {"n_estimators": 5, "max_depth": 3, "random_state": 42, "n_jobs": 1},
        },
        splits,
        threshold_metric="f1",
        thresholds=[0.25, 0.5, 0.75],
    )
    handling = result["imbalance_handling"]

    assert handling["smote_fit_scope"] == "train_only"
    assert handling["training_rows_before"] == len(splits.X_train)
    assert handling["training_rows_after"] > handling["training_rows_before"]
    assert handling["training_class_counts_after"]["0"] == handling["training_class_counts_after"]["1"]
    assert len(splits.X_validation) == splits.metadata["split"]["rows"]["validation"]
    assert len(splits.X_test) == splits.metadata["split"]["rows"]["test"]


def test_run_benchmark_records_dataset_environment_config_and_claim_boundary(tmp_path, fraud_frame) -> None:
    data_path = tmp_path / "creditcard.csv"
    fraud_frame.to_csv(data_path, index=False)
    config = {
        "random_state": 42,
        "validation_size": 0.2,
        "test_size": 0.2,
        "threshold_metric": "f1",
        "threshold_step": 0.5,
        "models": {
            "Logistic Regression": {
                "type": "logistic_regression",
                "estimator": {"class_weight": "balanced", "max_iter": 300, "random_state": 42},
            }
        },
    }

    report = run_benchmark(data_path=data_path, config=config)

    assert report["schema_version"] == 1
    assert report["evidence_label"] == "public_dataset_benchmark"
    assert report["claim_boundary"] == "Not a production or client outcome."
    assert len(report["dataset"]["dataset"]["sha256"]) == 64
    assert report["dataset"]["preprocessing"]["scaler"]["fit_scope"] == "train_only"
    assert report["models"][0]["threshold_selection"]["split"] == "validation"
    assert report["environment"]["python"].startswith("3.11")
    json.dumps(report)


def test_run_benchmark_rejects_threshold_step_that_cannot_cover_range(tmp_path, fraud_frame) -> None:
    data_path = tmp_path / "creditcard.csv"
    fraud_frame.to_csv(data_path, index=False)
    config = {
        "threshold_step": 0.3,
        "models": {
            "Logistic Regression": {
                "type": "logistic_regression",
                "estimator": {"max_iter": 100, "random_state": 42},
            }
        },
    }

    with pytest.raises(ValueError, match="divide the 0-to-1 range evenly"):
        run_benchmark(data_path=data_path, config=config)


def test_unsupported_model_type_fails_clearly(fraud_frame) -> None:
    splits = prepare_data(fraud_frame)
    with pytest.raises(ValueError, match="unsupported model type"):
        evaluate_model(
            "Unknown",
            {"type": "mystery", "estimator": {}},
            splits,
            threshold_metric="f1",
            thresholds=[0.5],
        )
