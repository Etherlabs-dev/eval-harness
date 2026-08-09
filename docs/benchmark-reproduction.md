# Benchmark Reproduction

## Dataset

- Source: Kaggle `mlg-ulb/creditcardfraud`
- File: `creditcard.csv`
- Rows/columns: 284,807 / 31
- Class counts: 284,315 legitimate / 492 fraud
- SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

The dataset is public but is not committed. Download it directly from Kaggle and verify the hash before comparing
results.

## Environment and commands

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install ".[dev]"
python -m pip check
pytest -q
ruff check .
ruff format --check .
ios-eval --data data/raw/creditcard.csv --config configs/benchmark.json --output results/benchmark.json
```

Verified environment: CPython 3.11.15, NumPy 2.4.3, pandas 3.0.1, scikit-learn 1.8.0,
imbalanced-learn 0.14.1, and XGBoost 3.2.0.

## Method

1. Validate exact columns, numeric/finite values, and both classes.
2. Stratify into train 60%, validation 20%, and final test 20% with seed 42.
3. Fit the `Amount` scaler on train and transform validation/test.
4. Fit each model on train; SMOTE applies only to Random Forest training data.
5. Select F1 threshold from candidates 0.00 through 1.00 on validation.
6. Evaluate that selected threshold once on final test.
7. Serialize full provenance and metrics to `results/benchmark.json`.

## Interpretation

The artifact is evidence for this public dataset and procedure only. It is not evidence of production readiness,
fraud-loss prevention, client impact, or generalization to another transaction distribution.
