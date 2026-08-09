"""Validated, leakage-safe loading and splitting for the ULB fraud dataset."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PCA_COLUMNS = tuple(f"V{number}" for number in range(1, 29))
REQUIRED_COLUMNS = ("Time", *PCA_COLUMNS, "Amount", "Class")


@dataclass(slots=True)
class DatasetSplits:
    """Train, validation, and final-test partitions plus preparation provenance."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    metadata: dict[str, Any]


def file_sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 fingerprint for a dataset file."""

    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load and validate the expected public credit-card fraud schema."""

    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset is empty: {path}") from exc

    return _validate_frame(frame)


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a frame from either CSV or an in-memory caller."""

    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    unexpected = sorted(set(frame.columns) - set(REQUIRED_COLUMNS))
    if unexpected:
        raise ValueError(f"Dataset contains unexpected columns: {', '.join(unexpected)}")

    non_numeric = [column for column in REQUIRED_COLUMNS if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise ValueError(f"Dataset columns must be numeric: {', '.join(non_numeric)}")

    values = frame.loc[:, REQUIRED_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains missing or non-finite values")

    labels = set(frame["Class"].unique().tolist())
    if not labels.issubset({0, 1}) or labels != {0, 1}:
        raise ValueError("Class must contain both binary labels 0 and 1")

    return frame.loc[:, REQUIRED_COLUMNS].copy()


def _class_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts().reindex([0, 1], fill_value=0)
    return {"0": int(counts.loc[0]), "1": int(counts.loc[1])}


def prepare_data(
    frame: pd.DataFrame,
    *,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_amount: bool = True,
) -> DatasetSplits:
    """Create deterministic 60/20/20-style splits without preprocessing leakage."""

    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must be positive and sum to less than 1")

    frame = _validate_frame(frame)
    labels = frame["Class"]
    if int(labels.value_counts().min()) < 3:
        raise ValueError("Each class needs at least three rows for stratified train/validation/test splits")

    features = frame.drop(columns=["Class", "Time"]).copy()
    train_validation_X, test_X, train_validation_y, test_y = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    relative_validation_size = validation_size / (1.0 - test_size)
    train_X, validation_X, train_y, validation_y = train_test_split(
        train_validation_X,
        train_validation_y,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=train_validation_y,
    )

    scaler_metadata: dict[str, Any] | None = None
    if scale_amount:
        scaler = StandardScaler()
        train_X.loc[:, "Amount"] = scaler.fit_transform(train_X[["Amount"]]).ravel()
        validation_X.loc[:, "Amount"] = scaler.transform(validation_X[["Amount"]]).ravel()
        test_X.loc[:, "Amount"] = scaler.transform(test_X[["Amount"]]).ravel()
        scaler_metadata = {
            "columns": ["Amount"],
            "fit_scope": "train_only",
            "mean": [float(value) for value in scaler.mean_],
            "scale": [float(value) for value in scaler.scale_],
        }

    metadata = {
        "rows": len(frame),
        "columns": list(frame.columns),
        "features": list(features.columns),
        "class_counts": _class_counts(labels),
        "split": {
            "strategy": "stratified_train_validation_test",
            "random_state": random_state,
            "validation_size": validation_size,
            "test_size": test_size,
            "rows": {
                "train": len(train_X),
                "validation": len(validation_X),
                "test": len(test_X),
            },
            "class_counts": {
                "train": _class_counts(train_y),
                "validation": _class_counts(validation_y),
                "test": _class_counts(test_y),
            },
        },
        "preprocessing": {"dropped_columns": ["Time"], "scaler": scaler_metadata},
    }
    return DatasetSplits(
        X_train=train_X,
        X_validation=validation_X,
        X_test=test_X,
        y_train=train_y,
        y_validation=validation_y,
        y_test=test_y,
        metadata=metadata,
    )


def load_and_prepare_data(
    data_path: str | Path = "data/raw/creditcard.csv",
    *,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_amount: bool = True,
) -> DatasetSplits:
    """Load the dataset, split first, then fit preprocessing on training data only."""

    path = Path(data_path)
    frame = load_dataset(path)
    splits = prepare_data(
        frame,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
        scale_amount=scale_amount,
    )
    splits.metadata["dataset"] = {
        "filename": path.name,
        "sha256": file_sha256(path),
        "source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    }
    return splits
