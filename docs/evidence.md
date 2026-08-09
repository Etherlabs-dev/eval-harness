# Evidence and Claim Policy

This repository is part of a public engineering portfolio. Claims should be easy for a reviewer to trace back to code, tests, datasets, or reproducible runs.

## Evidence classes

| Label | Meaning | Acceptable proof |
|---|---|---|
| **Implemented** | Capability exists in code | Source file / executable path |
| **Tested** | Behavior is covered by automated tests | Passing test suite / CI |
| **Benchmarked** | Metric was reproduced using a named procedure | Dataset + code + config + result artifact |
| **Synthetic** | Result comes from generated/simulated data | Generator + seed + assumptions |
| **Production** | Capability/result was observed in a live deployed system | Logs, monitoring, deployment evidence |
| **Client outcome** | Result comes from a real client engagement | Permission + attributable or properly anonymized evidence |

## Current repository status

**Validated Benchmark / Research Prototype**

The repository currently demonstrates reusable evaluation logic and a public-dataset fraud-classification benchmark. It does not establish production fraud-detection performance.

## Current benchmark claim

The existing project report records an XGBoost average precision of approximately **0.8693** on the public ULB/Kaggle credit-card fraud dataset using the repository's current preparation, model, and threshold-selection procedure.

This should remain labeled **Benchmarked** only after the current branch is independently rerun in a clean environment and the result is captured as a reproducible artifact.

## Claims that should not appear without additional evidence

Do not state that this repository:

- prevents a given dollar amount of fraud;
- performs at the same level on a client's transaction stream;
- is production-ready merely because the scripts execute;
- meets an SLA or latency target;
- generalizes to another geography, processor, product, or fraud regime;
- improves business KPIs without a production experiment;
- is an LLM evaluation system when the current implementation is classical binary-classification evaluation.

## Benchmark reporting checklist

Before changing a metric in the README, capture:

1. dataset source and identity;
2. Python and dependency environment;
3. train/test split and random seed;
4. preprocessing steps;
5. estimator and hyperparameters;
6. threshold-selection method;
7. precision, recall, F1, average precision, FP and FN;
8. machine-readable result artifact;
9. command used to reproduce the run.

## Relationship to later IntelligenceOS work

This harness is a baseline measurement layer. Later model-adaptation, RAG, agent, or verification systems should define their own task-specific evaluations rather than presenting this fraud benchmark as proof of unrelated capabilities.