"""Leakage-safe orchestration for the three-model public benchmark."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ios_eval.data_loader import DatasetSplits, load_and_prepare_data
from ios_eval.metrics import compute_core_metrics, find_optimal_threshold


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON benchmark configuration with basic structural validation."""

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuration is not valid JSON: {config_path}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ValueError("Configuration must contain a models object")
    if not config["models"]:
        raise ValueError("Configuration must enable at least one model")
    return config


def _resolved_model(
    name: str,
    model_config: Mapping[str, Any],
    y_train: Sequence[int],
) -> tuple[ClassifierMixin, dict[str, Any] | None, dict[str, Any]]:
    estimator_config = dict(model_config.get("estimator", {}))
    model_type = model_config.get("type")
    smote_config: dict[str, Any] | None = None

    if model_type == "logistic_regression":
        estimator: ClassifierMixin = LogisticRegression(**estimator_config)
    elif model_type == "smote_random_forest":
        smote_config = dict(model_config.get("smote", {}))
        estimator = RandomForestClassifier(**estimator_config)
    elif model_type == "xgboost":
        from xgboost import XGBClassifier

        if estimator_config.pop("scale_pos_weight", None) != "train_class_ratio":
            raise ValueError(f"{name}: xgboost scale_pos_weight must be train_class_ratio")
        labels = np.asarray(y_train)
        positives = int(np.sum(labels == 1))
        if positives == 0:
            raise ValueError(f"{name}: training data has no positive examples")
        estimator_config["scale_pos_weight"] = float(np.sum(labels == 0) / positives)
        estimator = XGBClassifier(**estimator_config)
    else:
        raise ValueError(f"{name}: unsupported model type {model_type!r}")

    return estimator, smote_config, estimator_config


def evaluate_model(
    name: str,
    model_config: Mapping[str, Any],
    splits: DatasetSplits,
    *,
    threshold_metric: str,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    """Fit one model on train, select threshold on validation, report test once."""

    estimator, smote_config, resolved_parameters = _resolved_model(name, model_config, splits.y_train)
    train_X = splits.X_train
    train_y = splits.y_train
    training_rows_before = len(train_X)
    training_counts_before = splits.metadata["split"]["class_counts"]["train"]

    if smote_config is not None:
        sampler = SMOTE(**smote_config)
        train_X, train_y = sampler.fit_resample(train_X, train_y)

    estimator.fit(train_X, train_y)
    validation_probabilities = estimator.predict_proba(splits.X_validation)[:, 1]
    selected_threshold, validation_metrics = find_optimal_threshold(
        splits.y_validation,
        validation_probabilities,
        metric=threshold_metric,
        thresholds=thresholds,
    )

    test_probabilities = estimator.predict_proba(splits.X_test)[:, 1]
    selected_predictions = (test_probabilities >= selected_threshold).astype(int)
    default_predictions = (test_probabilities >= 0.5).astype(int)

    training_counts_after = {
        "0": int(np.sum(np.asarray(train_y) == 0)),
        "1": int(np.sum(np.asarray(train_y) == 1)),
    }
    return {
        "name": name,
        "type": model_config["type"],
        "parameters": resolved_parameters,
        "imbalance_handling": {
            "smote": smote_config,
            "smote_fit_scope": "train_only" if smote_config is not None else None,
            "training_rows_before": training_rows_before,
            "training_rows_after": len(train_X),
            "training_class_counts_before": training_counts_before,
            "training_class_counts_after": training_counts_after,
        },
        "threshold_selection": {
            "split": "validation",
            "metric": threshold_metric,
            "candidate_count": len(thresholds),
            "selected_threshold": selected_threshold,
            "validation_metrics": validation_metrics,
        },
        "test_metrics_at_selected_threshold": compute_core_metrics(
            splits.y_test,
            selected_predictions,
            test_probabilities,
        ),
        "test_metrics_at_default_threshold": compute_core_metrics(
            splits.y_test,
            default_predictions,
            test_probabilities,
        ),
    }


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _environment() -> dict[str, Any]:
    dependencies = {}
    for distribution in ("numpy", "pandas", "scikit-learn", "imbalanced-learn"):
        dependencies[distribution] = importlib.metadata.version(distribution)
    dependencies["xgboost"] = importlib.metadata.version("xgboost")
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "dependencies": dependencies,
    }


def run_benchmark(
    *,
    data_path: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Run configured models and return a machine-readable evidence artifact."""

    random_state = int(config.get("random_state", 42))
    validation_size = float(config.get("validation_size", 0.2))
    test_size = float(config.get("test_size", 0.2))
    threshold_metric = str(config.get("threshold_metric", "f1"))
    threshold_step = float(config.get("threshold_step", 0.01))
    if threshold_step <= 0 or threshold_step > 1:
        raise ValueError("threshold_step must be greater than 0 and no greater than 1")
    threshold_intervals = round(1.0 / threshold_step)
    if not np.isclose(threshold_intervals * threshold_step, 1.0):
        raise ValueError("threshold_step must divide the 0-to-1 range evenly")
    thresholds = np.linspace(0.0, 1.0, threshold_intervals + 1).tolist()

    splits = load_and_prepare_data(
        data_path,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
    )
    results = [
        evaluate_model(
            name,
            model_config,
            splits,
            threshold_metric=threshold_metric,
            thresholds=thresholds,
        )
        for name, model_config in config["models"].items()
    ]
    canonical_config = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": 1,
        "evidence_label": "public_dataset_benchmark",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "config_sha256": sha256(canonical_config).hexdigest(),
        "config": dict(config),
        "dataset": splits.metadata,
        "environment": _environment(),
        "models": results,
        "claim_boundary": "Not a production or client outcome.",
    }
