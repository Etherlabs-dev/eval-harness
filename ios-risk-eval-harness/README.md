# IOS Risk — Evaluation Harness

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Project](https://img.shields.io/badge/IntelligenceOS-Project%2001-green)](https://github.com/Etherlabs-dev/eval-harness)

### Project 01 of IntelligenceOS · Phase 1 · Evaluation Layer

> "You cannot improve what you cannot measure. Every AI lab builds this first internally."

A production-ready ML evaluation harness for credit card fraud detection. Trains and benchmarks three model architectures against a real-world imbalanced dataset, with reusable evaluation infrastructure designed to score every future model in the IntelligenceOS platform.

---

## Results

```
=================================================================
IOS RISK EVAL HARNESS — FINAL MODEL COMPARISON REPORT
=================================================================
                       avg_precision  precision  recall      f1  fp  fn  best_threshold
model
Logistic Regression           0.7156     0.8070  0.4694  0.5935  11  52            1.00
SMOTE + Random Forest         0.8293     0.8041  0.7959  0.8000  19  20            0.85
XGBoost                       0.8693     0.8842  0.8571  0.8705  11  14            0.35
=================================================================

Best model by avg_precision: XGBoost
Best model by f1:            XGBoost
Fewest missed fraud (fn):    XGBoost
```

**XGBoost catches 84 of 98 fraud cases in the test set with only 11 false alarms across 56,962 transactions — a 21% improvement in average precision over the baseline.**

---

## Project Structure

```
ios-risk-eval-harness/
│
├── ios_eval/                   # Core evaluation library
│   ├── __init__.py
│   ├── metrics.py              # Evaluation functions (compute, sweep, optimise)
│   └── data_loader.py          # Data pipeline (load, scale, split)
│
├── scripts/                    # Training and reporting scripts
│   ├── run_eval.py             # Baseline: Logistic Regression
│   ├── train_smote_rf.py       # SMOTE + Random Forest
│   ├── train_xgboost.py        # XGBoost
│   └── generate_report.py      # Full model comparison report
│
├── data/
│   └── raw/                    # creditcard.csv (not committed — see setup)
│
├── results/                    # JSON outputs from evaluation runs
├── content/                    # Case study, Substack posts, video script
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/Etherlabs-dev/eval-harness.git
cd eval-harness/ios-risk-eval-harness
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the dataset

You need a Kaggle account and API token.

```bash
# Install Kaggle CLI and set your token
pip install kaggle
export KAGGLE_API_TOKEN=your_token_here

# Download and extract
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/
rm creditcardfraud.zip
```

Verify the data:
```bash
python3 -c "
import pandas as pd
df = pd.read_csv('data/raw/creditcard.csv')
print(df.shape)           # (284807, 31)
print(df.Class.value_counts())  # 0: 284315, 1: 492
"
```

### 3. Run the full report

```bash
PYTHONPATH=. python3 scripts/generate_report.py
```

This trains all three models and prints the comparison table. Takes approximately 3-4 minutes.

---

## Core Library

### `ios_eval/metrics.py`

Three reusable functions that every model is evaluated through.

**`compute_core_metrics(y_true, y_pred, y_prob=None, threshold=0.5)`**

Calculates all key metrics from the confusion matrix up.

```python
from ios_eval.metrics import compute_core_metrics
import numpy as np

metrics = compute_core_metrics(
    y_true=np.array([0, 1, 0, 1, 0]),
    y_pred=np.array([0, 1, 0, 0, 0]),
    y_prob=np.array([0.1, 0.9, 0.2, 0.4, 0.05])
)
# Returns: precision, recall, f1, fpr, tn, fp, fn, tp, roc_auc, avg_precision
```

**`evaluate_threshold_range(y_true, y_prob, thresholds=None)`**

Sweeps thresholds from 0.0 to 1.0 and returns a DataFrame showing metrics at each point. Used to understand the precision/recall tradeoff before committing to a threshold.

```python
from ios_eval.metrics import evaluate_threshold_range

df = evaluate_threshold_range(y_true, y_prob)
print(df[['precision', 'recall', 'f1', 'fpr']].to_string())
```

**`find_optimal_threshold(y_true, y_prob, metric='f1')`**

Automatically selects the threshold that maximises a given metric. Parameterise with `metric='recall'` to optimise for fraud capture, or `metric='f1'` for balance.

```python
from ios_eval.metrics import find_optimal_threshold

best_threshold, best_metrics = find_optimal_threshold(y_true, y_prob)
```

---

### `ios_eval/data_loader.py`

**`load_and_prepare_data(data_path, test_size=0.2, random_state=42, scale_amount=True)`**

Handles the full data pipeline:
- Drops `Time` column (recording artifact, not a transaction property)
- Applies `StandardScaler` to `Amount` to match the scale of PCA features V1–V28
- Stratified train/test split — preserves the 0.17% fraud ratio in both sets
- Returns `X_train, X_test, y_train, y_test` as numpy arrays

```python
from ios_eval.data_loader import load_and_prepare_data

X_train, X_test, y_train, y_test = load_and_prepare_data()
# X_train: (227845, 29)  X_test: (56962, 29)
# Train fraud %: 0.173   Test fraud %: 0.172
```

---

## Run Individual Models

```bash
# Baseline — Logistic Regression
PYTHONPATH=. python3 scripts/run_eval.py

# SMOTE + Random Forest
PYTHONPATH=. python3 scripts/train_smote_rf.py

# XGBoost
PYTHONPATH=. python3 scripts/train_xgboost.py

# Full comparison report
PYTHONPATH=. python3 scripts/generate_report.py
```

---

## Dataset

**Credit Card Fraud Detection** — ULB Machine Learning Group
- Source: [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions over two days in September 2013
- 492 fraud cases (0.17%)
- Features: `Time`, `V1`–`V28` (PCA-transformed), `Amount`, `Class`
- `data/raw/` is excluded from version control — download instructions above

---

## The Core Problem

On a 0.17% fraud rate, a model that predicts "not fraud" on every transaction achieves 99.83% accuracy. This is why accuracy is the wrong metric for imbalanced classification.

The metrics that matter here:

| Metric | What it answers |
|--------|----------------|
| **Precision** | Of all fraud flags raised, how many were real fraud? |
| **Recall** | Of all real fraud, how much did we catch? |
| **F1** | Balanced score across both |
| **Avg Precision** | Overall quality on imbalanced data — more honest than ROC AUC |
| **FPR** | How often do we wrongly flag innocent customers? |

Each model in this project attacks the imbalance problem differently:
- **Logistic Regression** — `class_weight='balanced'` as a simple weight adjustment
- **Random Forest** — SMOTE generates synthetic fraud examples to balance training data
- **XGBoost** — `scale_pos_weight=577` handles imbalance natively without synthetic data

---

## Stack

| Library | Use |
|---------|-----|
| `scikit-learn` | Logistic Regression, Random Forest, preprocessing, metrics |
| `xgboost` | XGBoost classifier |
| `imbalanced-learn` | SMOTE oversampling |
| `pandas` | Data manipulation, results tables |
| `numpy` | Array operations |

---

## Context

This is **Project 01** of IntelligenceOS — a 12-project build toward a domain-specific AI platform for finance and risk.

The evaluation harness built here is the measurement infrastructure that every future model, agent, and system in IntelligenceOS gets scored against. It was built first because consistent measurement is the precondition for consistent improvement.

**Roadmap:**
| Project | Layer | Status |
|---------|-------|--------|
| 01 — IOS Risk Eval Harness | Evaluation Layer | ✅ Complete |
| 02 — Domain Data Foundry | Data Layer | 🔜 Next |
| 03 — Domain Intelligence Core | Model Families | Upcoming |
| 04 — Verification System | Governance Layer | Upcoming |
| 05 — Agent Runtime v1 | Orchestration | 🚀 First Deploy |

---

---

## License

Copyright 2026 Ugo Chukwu / Etherlabs

Licensed under the **Apache License, Version 2.0** — you may use, modify, and distribute this code freely, including for commercial purposes, provided attribution is maintained and the license notice is included.

See the [LICENSE](../LICENSE) file for full terms, or visit [apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0).

---

*Built by [Ugo Chukwu](https://github.com/Etherlabs-dev) · IntelligenceOS v0.1*
