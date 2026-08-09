# Architecture

## Purpose

The evaluation harness exists to answer one question consistently:

> Given the same held-out data, how do different financial-risk models compare under severe class imbalance?

The architecture separates **data preparation**, **model training**, and **evaluation** so future model families can be compared without rewriting the measurement layer.

## Current data flow

```text
creditcard.csv
    ↓
load_and_prepare_data
    ├── drop Time
    ├── scale Amount
    └── stratified train/test split
    ↓
model training scripts
    ├── Logistic Regression
    ├── SMOTE + Random Forest
    └── XGBoost
    ↓
predicted probabilities
    ↓
threshold evaluation
    ↓
core metrics
    ↓
comparison report
```

## Current repository shape

The implementation is currently nested one level below the repository root:

```text
eval-harness/
├── README.md
├── LICENSE
└── ios-risk-eval-harness/
    ├── ios_eval/
    ├── scripts/
    ├── tests/
    ├── results/
    ├── configs/
    ├── notebooks/
    ├── content/
    └── requirements.txt
```

This nesting is unnecessary for a single-project repository and creates friction for cloning, packaging, CI, imports, and reviewer navigation.

## Target structure

The next engineering pass should flatten the implementation while preserving history through Git moves where practical:

```text
eval-harness/
├── src/
│   └── ios_eval/
│       ├── __init__.py
│       ├── data_loader.py
│       └── metrics.py
├── scripts/
│   ├── run_eval.py
│   ├── train_smote_rf.py
│   ├── train_xgboost.py
│   └── generate_report.py
├── tests/
├── results/
├── configs/
├── notebooks/
├── docs/
├── .github/
│   └── workflows/
├── pyproject.toml
├── Dockerfile
├── README.md
└── LICENSE
```

## Design boundaries

### Data preparation

`data_loader.py` should own deterministic loading, validation, preprocessing, and splitting. It should fail clearly when required columns or the dataset are missing.

### Model training

Training scripts should own model-specific configuration. Shared evaluation logic should not be duplicated across scripts.

### Evaluation

`metrics.py` should remain model-agnostic. It should accept arrays/probabilities and return metrics without knowing which estimator produced them.

### Reporting

The comparison report should serialize results into a machine-readable artifact in addition to printing a table. This lets CI or later IntelligenceOS projects compare against a known benchmark without scraping console text.

## Reproducibility requirements

A portfolio-grade benchmark should make the following explicit:

- Python version;
- dependency versions;
- dataset identity/source;
- random seeds;
- split strategy;
- preprocessing steps;
- model hyperparameters;
- threshold-selection rule;
- metric definitions;
- generated result artifact.

## What should not be added casually

This repository does not need a production API, authentication layer, queue, or distributed runtime merely to look more sophisticated. Its job is evaluation. Production deployment concerns belong in a deployment-oriented IntelligenceOS project.

The strongest version of this repository is a **small, clean, reproducible benchmark package with excellent tests and evidence discipline**.