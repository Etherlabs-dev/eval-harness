# IntelligenceOS — Eval Harness

> Building a domain-specific AI platform for Finance Ops & Risk — in public, one project at a time.

This repository contains the open-source evaluation and measurement infrastructure for **IntelligenceOS** — a 12-project build toward a production AI platform.

---

## Projects

| Project | Layer | Status | Description |
|---------|-------|--------|-------------|
| [IOS Risk Eval Harness](./ios-risk-eval-harness) | Evaluation Layer | ✅ Complete | ML evaluation framework for fraud detection. Benchmarks three model architectures. XGBoost: avg_precision 0.869. |
| IOS Risk Data Foundry | Data Layer | 🔜 In Progress | Domain data pipeline — ingest, clean, label, version, export. |
| IOS Domain Intelligence Core | Model Families | ⏳ Upcoming | Fine-tuned Llama/Mistral on finance & risk domain data. |
| IOS Verification System | Governance Layer | ⏳ Upcoming | Structured, auditable, schema-validated model outputs. |
| IOS Agent Runtime v1 | Orchestration | 🚀 First Deploy | Closed-loop agent: Perceive → Plan → Act → Verify → Learn. |

---

## What Is IntelligenceOS

IntelligenceOS is a domain-specific AI platform being built from the ground up for Finance Ops & Risk.

The architecture: **Perceive → Understand → Plan → Act → Verify → Learn**

Built as a closed-loop system — every output is measurable, auditable, and feeds back into improvement. Not a wrapper around a general model. A platform.

---

## Build in Public

Every project is documented publicly as it's built:

- **GitHub** — all code, open source, Apache 2.0
- **Substack** — deep dives on every project
- **X / LinkedIn** — progress updates

---

## License

Copyright 2026 Ugo Chukwu / Etherlabs

Licensed under the Apache License, Version 2.0. See [LICENSE](./LICENSE) for full terms.

---

*IntelligenceOS v0.1 — built with purpose.*
