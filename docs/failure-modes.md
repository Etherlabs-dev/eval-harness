# Failure Modes and Reliability Review

Evaluation code can produce convincing-looking numbers while still being wrong. This document lists the failure modes that matter most for this repository and the controls the next engineering pass should verify.

## 1. Data leakage

### Risk
Information from the held-out test set can accidentally influence preprocessing, oversampling, threshold selection, or model training.

### Controls
- Fit preprocessing only on training data where applicable.
- Apply SMOTE only to the training split.
- Keep the final test set isolated from model fitting.
- Document whether threshold selection uses the test set; if so, introduce a validation split or cross-validation so the reported test metric remains genuinely held out.

**Important:** threshold optimization directly on the final test labels can overstate generalization. This should be reviewed explicitly.

## 2. Threshold overfitting

### Risk
Sweeping thresholds on the same test set used for final reporting chooses an operating point that is partially fitted to the evaluation set.

### Recommended control
Use train / validation / test separation:

```text
train → fit model
validation → select operating threshold
test → report final metrics once
```

or use cross-validated threshold selection where appropriate.

## 3. Imbalance handling before split

### Risk
Oversampling before train/test separation can leak synthetic neighbors into evaluation.

### Control
Split first. Apply SMOTE to training data only.

## 4. Preprocessing leakage

### Risk
Scaling a feature using statistics calculated across the whole dataset leaks test-distribution information into training.

### Control
Fit scalers on the training split and transform validation/test with the fitted scaler.

## 5. Non-deterministic benchmark drift

### Risk
A benchmark changes across runs because random seeds, dependency versions, thread behavior, or data order are not controlled.

### Controls
- Set explicit random seeds.
- Pin a minimal supported dependency set.
- Record Python version.
- Serialize benchmark metadata with each result.
- Treat materially different reproduced metrics as a signal to investigate, not to silently update the README.

## 6. Dataset identity drift

### Risk
A user downloads a different file/version while the README still presents the old benchmark as reproducible.

### Controls
- Record expected row/column counts.
- Add required-column validation.
- Consider documenting a file checksum when licensing/distribution constraints permit.
- Fail with a clear message on incompatible input.

## 7. Metric misuse

### Risk
High accuracy or ROC-AUC can obscure poor minority-class performance.

### Controls
Always report at least:
- average precision;
- precision;
- recall;
- F1;
- FP;
- FN;
- selected threshold.

For production decisions, add business-cost analysis rather than treating a single metric as sufficient.

## 8. Empty or misleading tests

### Current issue
The repository contains `tests/test_metrics.py` and `tests/test_edge_cases.py`, but both are currently empty placeholder files.

### Control
The next engineering pass should add substantive tests for:
- core metric calculations against known arrays;
- threshold sweeps;
- threshold-selection behavior;
- missing/invalid data columns;
- deterministic splits;
- no-positive/no-negative edge cases;
- behavior when probabilities are absent or malformed.

A CI badge should not be added until the test suite has meaningful assertions.

## 9. Oversized dependency snapshot

### Current issue
`requirements.txt` currently contains a full local/Jupyter environment rather than the minimal dependencies needed to run the benchmark.

### Risk
- slower installations;
- avoidable supply-chain surface;
- version conflicts;
- harder reproduction;
- misleading picture of what the software actually needs.

### Control
Replace it with a minimal package/development dependency definition, ideally through `pyproject.toml`, and separate optional notebook/development tooling.

## 10. Empty placeholder modules

### Current issue
`report.py`, `visualize.py`, and `wandb_logger.py` are empty.

### Risk
They imply capabilities that do not exist.

### Control
Delete empty placeholders unless the upgrade actually implements and tests them. A smaller truthful package is stronger portfolio evidence than a larger speculative file tree.

## 11. Result provenance

### Current issue
The repository stores one baseline JSON result while the README contains a full three-model comparison table.

### Control
The full report should write a structured result artifact containing:
- run timestamp;
- dataset metadata;
- environment metadata;
- model parameters;
- threshold-selection procedure;
- all reported metrics.

## 12. Production-claim inflation

### Risk
A benchmark repo can be mistaken for a deployed fraud engine.

### Control
Keep the status explicit: **Validated Benchmark / Research Prototype**. Do not label the project production-ready without production deployment, monitoring, operational controls, and live evidence.

## Recommended acceptance criteria for the upgrade

Before this repository is treated as a flagship portfolio artifact:

- substantive automated tests pass;
- CI passes on Python 3.11;
- Docker or another reproducible run path works;
- implementation is flattened to the repository root;
- minimal dependencies are documented;
- threshold-selection leakage is corrected or explicitly justified;
- full benchmark is independently reproduced;
- results are serialized with provenance;
- empty placeholder modules are removed or implemented;
- README metrics match reproduced output.