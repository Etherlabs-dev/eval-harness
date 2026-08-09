from __future__ import annotations

import pytest

from ios_eval.data_loader import load_dataset, prepare_data


def test_missing_dataset_has_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.csv")


def test_empty_dataset_has_clear_error(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_dataset(path)


def test_missing_required_column_is_rejected(tmp_path, fraud_frame) -> None:
    path = tmp_path / "missing.csv"
    fraud_frame.drop(columns=["Amount"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Amount"):
        load_dataset(path)


def test_unexpected_column_is_rejected(tmp_path, fraud_frame) -> None:
    path = tmp_path / "unexpected.csv"
    fraud_frame.assign(CustomerId=1).to_csv(path, index=False)

    with pytest.raises(ValueError, match="unexpected columns: CustomerId"):
        load_dataset(path)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_non_finite_values_are_rejected(tmp_path, fraud_frame, bad_value) -> None:
    path = tmp_path / "invalid.csv"
    frame = fraud_frame.copy()
    frame.loc[0, "Amount"] = bad_value
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing or non-finite"):
        load_dataset(path)


def test_non_numeric_feature_is_rejected(tmp_path, fraud_frame) -> None:
    path = tmp_path / "non_numeric.csv"
    frame = fraud_frame.copy()
    frame["V1"] = frame["V1"].astype(object)
    frame.loc[0, "V1"] = "not-a-number"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="must be numeric: V1"):
        load_dataset(path)


def test_non_binary_or_single_class_labels_are_rejected(fraud_frame) -> None:
    invalid = fraud_frame.copy()
    invalid.loc[invalid.index[0], "Class"] = 2
    with pytest.raises(ValueError, match="both binary labels"):
        prepare_data(invalid)

    one_class = fraud_frame.assign(Class=0)
    with pytest.raises(ValueError, match="both binary labels"):
        prepare_data(one_class)


def test_split_sizes_must_be_defensible(fraud_frame) -> None:
    with pytest.raises(ValueError, match="sum to less than 1"):
        prepare_data(fraud_frame, validation_size=0.5, test_size=0.5)
    with pytest.raises(ValueError, match="positive"):
        prepare_data(fraud_frame, validation_size=0.0, test_size=0.2)


def test_minority_class_must_support_three_stratified_splits(fraud_frame) -> None:
    frame = fraud_frame.copy()
    frame["Class"] = 0
    frame.loc[frame.index[:2], "Class"] = 1

    with pytest.raises(ValueError, match="at least three rows"):
        prepare_data(frame)


def test_prepare_data_is_deterministic_and_partitions_do_not_overlap(fraud_frame) -> None:
    first = prepare_data(fraud_frame, random_state=7)
    second = prepare_data(fraud_frame, random_state=7)

    assert first.X_train.index.tolist() == second.X_train.index.tolist()
    assert first.X_validation.index.tolist() == second.X_validation.index.tolist()
    assert first.X_test.index.tolist() == second.X_test.index.tolist()
    assert set(first.X_train.index).isdisjoint(first.X_validation.index)
    assert set(first.X_train.index).isdisjoint(first.X_test.index)
    assert set(first.X_validation.index).isdisjoint(first.X_test.index)
    assert len(first.X_train) + len(first.X_validation) + len(first.X_test) == len(fraud_frame)


def test_scaler_is_fitted_on_training_rows_only(fraud_frame) -> None:
    splits = prepare_data(fraud_frame, random_state=13)
    train_amounts = fraud_frame.loc[splits.X_train.index, "Amount"]
    all_amounts = fraud_frame["Amount"]
    scaler = splits.metadata["preprocessing"]["scaler"]

    assert scaler["fit_scope"] == "train_only"
    assert scaler["mean"][0] == pytest.approx(train_amounts.mean())
    assert scaler["mean"][0] != pytest.approx(all_amounts.mean())
    assert splits.X_train["Amount"].mean() == pytest.approx(0.0, abs=1e-12)
