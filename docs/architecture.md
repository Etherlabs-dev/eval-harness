# Architecture

## Purpose

The package compares imbalanced binary classifiers while keeping training, operating-point selection, and
final evaluation in distinct data boundaries.

## Runtime flow

```text
CLI + benchmark JSON config
          ↓
schema and value validation
          ↓
deterministic stratified split
          ├── train (60%)
          │     ├── fit Amount scaler
          │     ├── optional SMOTE for Random Forest
          │     └── fit estimator
          ├── validation (20%)
          │     └── select F1 threshold
          └── test (20%)
                └── report selected threshold once
          ↓
atomic JSON evidence artifact + console table
```

`Time` is dropped because it is an elapsed sequence field rather than an anchored event timestamp. `Amount`
is scaled using training statistics only. V1-V28 are already PCA-transformed source features.

## Module boundaries

| Module | Responsibility |
|---|---|
| `data_loader.py` | File fingerprinting, schema/value validation, deterministic splitting, train-fitted scaling |
| `metrics.py` | Model-agnostic confusion/ranking metrics, threshold sweep and deterministic tie-breaking |
| `evaluation.py` | Estimator construction, train-only SMOTE, validation threshold selection, provenance assembly |
| `report.py` | Atomic JSON serialization and dependency-light text rendering |
| `cli.py` | Configurable executable entry point |

The deterministic logic lives in Python rather than notebooks or orchestration tools. No n8n workflow exists in
this repository; adding one would not improve this local benchmark. A future integration may call `ios-eval` from
n8n for schedules or notifications without moving metric or leakage controls into nodes.

## Reproducibility contract

The JSON artifact records:

- evidence label and claim boundary;
- dataset filename, source, row/column/class counts, and SHA-256;
- random seed and exact train/validation/test composition;
- preprocessing scope and fitted scaler statistics;
- model types, resolved parameters, imbalance handling, and SMOTE scope;
- threshold candidate count, selection split/metric, and validation metrics;
- default and selected-threshold held-out test metrics;
- Python, platform, and dependency versions;
- configuration fingerprint and source Git revision.

## Scope boundary

The repository intentionally has no web API, database, queue, authentication layer, live network dependency,
model registry, or production service. Those would add speculative surface without improving benchmark validity.
