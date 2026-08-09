# IntelligenceOS — Risk Evaluation Harness

> Reproducible model evaluation infrastructure for imbalanced financial-risk classification.

**Status:** Validated Benchmark / Research Prototype  
**Domain:** Financial Risk · Fraud Detection · Model Evaluation  
**Project:** IntelligenceOS — Evaluation Layer

This repository contains the evaluation layer used to compare model families for financial-risk classification under severe class imbalance. It focuses on **measurement discipline**: consistent data preparation, threshold selection, precision/recall trade-offs, and comparable model reporting.

It is a public benchmark and engineering artifact. It is **not presented as a production fraud system or a client deployment**.

---

## What this project demonstrates

- Reusable evaluation utilities for binary classification
- Stratified train/test handling for highly imbalanced data
- Threshold sweeps rather than relying on a default `0.5`
- Comparison of three model strategies:
  - Logistic Regression with class weighting
  - SMOTE + Random Forest
  - XGBoost with imbalance weighting
- Precision, recall, F1, false-positive rate, average precision and confusion-matrix counts
- A repeatable benchmark that later IntelligenceOS models can be measured against

The current implementation lives under [`ios-risk-eval-harness/`](./ios-risk-eval-harness). The repository is being upgraded so the implementation can live cleanly at the repository root without the extra nesting layer.

---

## Benchmark snapshot

The existing project report records the following comparison on the public ULB/Kaggle credit-card fraud dataset:

| Model | Avg. Precision | Precision | Recall | F1 | False Positives | False Negatives | Selected Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7156 | 0.8070 | 0.4694 | 0.5935 | 11 | 52 | 1.00 |
| SMOTE + Random Forest | 0.8293 | 0.8041 | 0.7959 | 0.8000 | 19 | 20 | 0.85 |
| XGBoost | **0.8693** | **0.8842** | **0.8571** | **0.8705** | **11** | **14** | 0.35 |

**Evidence label:** public-dataset benchmark. These numbers are not client outcomes and are not claims about production fraud performance.

The benchmark should be reproduced before changing these values. The current full-report entry point is:

```bash
cd ios-risk-eval-harness
PYTHONPATH=. python3 scripts/generate_report.py
```

See [`docs/evidence.md`](./docs/evidence.md) for the claim/evidence policy.

---

## Why average precision matters here

The dataset is extremely imbalanced: fraud represents roughly **0.17%** of transactions. A naive classifier can achieve very high accuracy by predicting the majority class almost everywhere.

For that reason, this project treats accuracy as a poor primary metric and focuses instead on:

- **Precision** — how many raised fraud flags are actually fraud
- **Recall** — how much real fraud is captured
- **F1** — balance between precision and recall
- **Average Precision** — ranking quality across the precision/recall curve
- **False-positive rate** — operational burden placed on legitimate users or reviewers
- **False negatives** — missed fraud events

The selected operating threshold is therefore part of the evaluation, not an afterthought.

---

## Current architecture

```text
Public fraud dataset
        ↓
Data preparation
(stratified split + scaling)
        ↓
┌─────────────────────────────┐
│ Model families              │
│ • Logistic Regression       │
│ • SMOTE + Random Forest     │
│ • XGBoost                   │
└─────────────────────────────┘
        ↓
Probability outputs
        ↓
Threshold sweep
        ↓
Core metrics
        ↓
Comparable evaluation report
```

The reusable library currently contains:

```text
ios_eval/
├── data_loader.py    # deterministic data preparation
└── metrics.py        # metrics, threshold sweeps, threshold selection
```

Training/reporting entry points live under `scripts/`.

See [`docs/architecture.md`](./docs/architecture.md) for the current and target repository structure.

---

## Repository structure today

```text
eval-harness/
├── README.md
├── LICENSE
└── ios-risk-eval-harness/
    ├── ios_eval/
    │   ├── data_loader.py
    │   └── metrics.py
    ├── scripts/
    ├── results/
    ├── tests/              # currently needs substantive coverage
    ├── configs/
    ├── notebooks/
    ├── content/
    └── requirements.txt
```

The extra nested project directory is historical rather than architectural. A portfolio-grade cleanup should flatten the implementation to the repository root and remove empty placeholder modules/files where they do not serve a real purpose.

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/Etherlabs-dev/eval-harness.git
cd eval-harness/ios-risk-eval-harness
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add the public dataset

Download the **Credit Card Fraud Detection** dataset from Kaggle (`mlg-ulb/creditcardfraud`) and place:

```text
data/raw/creditcard.csv
```

The dataset is intentionally not committed to Git.

### 4. Run the comparison

```bash
PYTHONPATH=. python3 scripts/generate_report.py
```

---

## Engineering principles

### 1. Thresholds are explicit

A classifier score is not a business decision. Thresholds are swept and evaluated against the metric being optimized instead of silently accepting `0.5`.

### 2. Imbalance is treated as a first-class constraint

Each model family addresses imbalance differently so the comparison is about modeling strategy rather than raw accuracy.

### 3. Evaluation stays separate from training

Reusable metric and threshold logic lives in `ios_eval`, while scripts own individual training runs. The target cleanup should preserve this separation while making the package easier to install and test.

### 4. Evidence is labeled

Benchmark results, synthetic experiments, production outcomes and client results are different evidence classes. This repository currently claims only the public benchmark it can reproduce.

---

## Reliability and limitations

This is evaluation infrastructure, not a deployed fraud decision service.

Important limitations include:

- the benchmark uses one public historical dataset;
- the data distribution is not representative of every geography, processor or fraud regime;
- model calibration and threshold choice can change operational outcomes materially;
- no live drift monitoring is implemented here;
- no production latency/SLA claim is made;
- current test files are placeholders and require substantive implementation;
- the current dependency file is an oversized environment snapshot rather than a minimal application dependency set.

See [`docs/failure-modes.md`](./docs/failure-modes.md) for the engineering review checklist.

---

## Relationship to IntelligenceOS

This repository is the measurement layer for a broader domain-AI build in Finance Ops & Risk.

The core principle is:

**Build the measurement system before claiming improvement.**

Related public work includes the IntelligenceOS Risk Data Foundry, which prepares and validates domain data against this evaluation baseline.

---

## Evidence standard

Claims in this repository should be labeled as one of:

- **Implemented** — present in the codebase
- **Tested** — covered by automated tests
- **Benchmarked** — reproduced against a named dataset and procedure
- **Synthetic** — generated or simulated evidence
- **Production** — verified live-system evidence
- **Client outcome** — attributable real-world result with permission/evidence

At present, this repository is positioned as a **validated public benchmark / research prototype**, not production software.

---

## License

Copyright 2026 Ugo Chukwu / Etherlabs.

Licensed under the Apache License, Version 2.0. See [`LICENSE`](./LICENSE).

---

Built by **Ugo Chukwu / Etherlabs** as part of IntelligenceOS.