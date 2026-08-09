# Evidence and Claim Policy

## Evidence classes

| Label | Meaning | Required proof |
|---|---|---|
| Implemented | Capability exists | Reachable source path |
| Tested | Deterministic behavior is asserted | Passing automated test and CI |
| Benchmarked | Metrics were reproduced | Named dataset, config, environment, method, and result artifact |
| Synthetic | Inputs or outcomes are simulated | Generator, seed, and assumptions |
| Production | Observed in a deployed system | Deployment and runtime evidence |
| Client outcome | Real engagement result | Permission and attributable/anonymized evidence |

## Current evidence

**Benchmarked Research Prototype**

- Implemented: reusable data, metrics, evaluation, reporting, and CLI package.
- Tested: 32 deterministic tests cover metrics, threshold sweeps, malformed data/config, deterministic splits,
  train-only preprocessing/SMOTE, test-label isolation, and report serialization.
- Benchmarked: all three models reran on the named public dataset; results are in
  `results/benchmark.json`.
- Docker/CI: test execution is configured and must be reported from actual GitHub Actions runs.
- Production/client: no evidence and no claim.

## Corrected evidence

The earlier three-model table selected thresholds using the same final test labels it reported. This execution
pass replaced that method with train/validation/test separation. The old threshold-dependent operating metrics
and related marketing drafts are superseded rather than presented as comparable production improvements.

The reproduced XGBoost average precision is **0.8756**. Average precision is threshold-independent; precision,
recall, F1, FP, and FN in the current report use a threshold selected on validation data only.

## Prohibited claims

Do not infer fraud dollars prevented, generalization to client traffic, production readiness, SLA performance,
or business KPI impact from this benchmark. Any later website or case study should link to the JSON artifact and
retain the label **public-dataset benchmark**.
