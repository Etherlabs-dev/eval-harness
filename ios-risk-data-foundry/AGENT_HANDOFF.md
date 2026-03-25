# Agent Handoff — IOS Risk Project 02: Domain Data Foundry

> Read this entire document before writing a single line of code.
> This is everything you need to continue building IntelligenceOS with the user.

---

## Who The User Is

- Name: Ugo (Poche Ether on GitHub)
- Goal: Build IntelligenceOS — a domain-specific AI platform for Finance Ops & Risk — over 12 projects across 12 months
- Current level: Learning ML engineering by building. Not a beginner, but new to this stack. Needs everything explained before it's built.
- GitHub org: `Etherlabs-dev`
- Repo: `https://github.com/Etherlabs-dev/eval-harness`
- Machine: MacBook Pro, Apple Silicon (arm64), macOS
- Python version: **3.14** — important, causes compatibility issues with some packages (wandb broken, xgboost needs `brew install libomp`)
- Shell: zsh
- Editor: Cursor IDE
- venv location: `eval-harness/ios-risk-eval-harness/venv/`

---

## How To Work With This User

These are non-negotiable — follow them exactly:

1. **Explain before building.** Before every function or concept, explain WHY it exists and WHAT it does in plain English. Use real examples from the project data, not abstract descriptions.
2. **Build step by step.** Never give the full file at once. Give one logical chunk at a time, wait for confirmation it's pasted, then give the next.
3. **Check indentation before running.** Python indentation errors are frequent. When the user has pasted multiple chunks, offer to read the file and verify before they run it. They will often ask "check indentation before I run."
4. **Commit frequently.** At the end of each meaningful step, give them a `git add / commit / push` block. They work across two Macs and use git to sync.
5. **PYTHONPATH prefix.** All scripts must be run as `PYTHONPATH=. python3 scripts/run_pipeline.py` from the project root — this is how Python finds the `ios_foundry` module.
6. **Never paste all code at once.** The user pastes code manually into Cursor. Long blocks cause indentation errors. Break it into logical steps.
7. **Read files before editing.** Always read a file before making changes so you have accurate line numbers.
8. **Never expose API keys.** If you see one in a terminal output or screenshot, flag it immediately and tell the user to revoke it.

---

## What Has Been Built — Project 01 Complete

**Repo path:** `eval-harness/ios-risk-eval-harness/`

### Files Built

| File | Purpose |
|------|---------|
| `ios_eval/metrics.py` | Three evaluation functions: `compute_core_metrics`, `evaluate_threshold_range`, `find_optimal_threshold` |
| `ios_eval/data_loader.py` | `load_and_prepare_data()` — loads CSV, drops Time, scales Amount, stratified split |
| `scripts/run_eval.py` | Logistic Regression baseline evaluation |
| `scripts/train_smote_rf.py` | SMOTE + Random Forest training and eval |
| `scripts/train_xgboost.py` | XGBoost training and eval |
| `scripts/generate_report.py` | Trains all 3 models and prints comparison table |
| `requirements.txt` | All dependencies frozen |
| `README.md` | Full documentation with results |

### Final Results (Project 01)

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
```

### Dataset (Kaggle Credit Card Fraud)
- 284,807 transactions, 492 fraud cases (0.17%)
- Columns: Time, V1–V28 (PCA-transformed), Amount, Class
- Stored at: `ios-risk-eval-harness/data/raw/creditcard.csv` (not committed to git)
- Source: `kaggle datasets download -d mlg-ulb/creditcardfraud`

### Known Issues
- **wandb** is broken on Python 3.14 — `WandbCoreNotAvailableError`. Run with `WANDB_MODE=disabled` for now or skip entirely. W&B will be revisited when support lands.
- **xgboost** requires `brew install libomp` on Apple Silicon Mac.
- **PYTHONPATH** must be set when running scripts: `PYTHONPATH=. python3 scripts/...`

---

## What You Are Building — Project 02: Domain Data Foundry

**Repo path:** `eval-harness/ios-risk-data-foundry/`

**The one-sentence purpose:** Build a reusable, documented pipeline that takes raw financial data → cleans it → engineers features → validates it → exports training-ready datasets with one command.

**Why this comes after Project 01:**
Project 01 built the measurement system (how do we know if a model is good?). Project 02 builds the data system (how do we feed good data to a model?). Every model you fine-tune in Project 03 will be trained on datasets produced by this pipeline.

**The roadmap description:**
> A fully documented dataset pipeline for your chosen wedge domain. Ingests raw sources → cleans → labels → versions → exports training-ready datasets. Reproducible with one command.

---

## Project 02 Structure (Already Created)

```
ios-risk-data-foundry/
│
├── ios_foundry/                  # Core pipeline library
│   ├── __init__.py
│   ├── ingest.py                 # Load raw data from any source
│   ├── clean.py                  # Remove nulls, fix dtypes, handle duplicates
│   ├── features.py               # Feature engineering (new columns, transforms)
│   ├── validate.py               # Schema validation, data quality checks
│   └── versioner.py              # Dataset versioning and export
│
├── scripts/
│   └── run_pipeline.py           # ONE command runs the full pipeline
│
├── tests/
│   ├── test_clean.py
│   ├── test_features.py
│   └── test_validate.py
│
├── configs/
│   └── pipeline_config.yaml      # Pipeline settings (paths, thresholds, splits)
│
├── data/
│   ├── raw/                      # Input: creditcard.csv (not committed)
│   ├── processed/                # Output: cleaned + featured datasets
│   └── versioned/                # Versioned snapshots with metadata
│
├── notebooks/                    # Exploration notebooks
├── AGENT_HANDOFF.md              # This file
├── README.md
└── .gitignore
```

---

## Build Plan — Day by Day

Follow this sequence exactly. Each day builds on the previous.

### Day 1 — Environment + Config + Ingest

**Goal:** Get the pipeline skeleton working. Raw data in, nothing out yet.

1. Set up venv and install dependencies:
```bash
cd ios-risk-data-foundry
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn pyyaml pytest dvc
pip freeze > requirements.txt
```

2. Build `configs/pipeline_config.yaml` — all settings in one place:
```yaml
data:
  raw_path: data/raw/creditcard.csv
  processed_path: data/processed/
  versioned_path: data/versioned/

pipeline:
  test_size: 0.2
  random_state: 42
  fraud_label_col: Class
  drop_cols: [Time]

validation:
  min_rows: 100000
  max_fraud_rate: 0.01
  min_fraud_rate: 0.001
  required_cols: [V1, V2, V3, Amount, Class]

features:
  scale_cols: [Amount]
  log_transform_cols: [Amount]
```

3. Build `ios_foundry/ingest.py` — one function: `load_raw(path)` that loads the CSV and returns a DataFrame with basic logging.

**Concept to teach:** Why configuration files exist — separating settings from code means you can change the data path or split ratio without touching the pipeline logic.

---

### Day 2 — Clean

**Goal:** `ios_foundry/clean.py` with `clean_dataset(df, config)`.

Steps the clean function performs (explain each one):
1. Drop configured columns (Time)
2. Drop rows with null values — log how many were dropped
3. Remove duplicate rows — log how many were removed
4. Fix dtypes — ensure Class is int, Amount is float
5. Return cleaned DataFrame + a `CleanReport` dict with stats

**Concept to teach:** Why cleaning happens before feature engineering — you can't reliably engineer features from dirty data.

---

### Day 3 — Feature Engineering

**Goal:** `ios_foundry/features.py` with `engineer_features(df, config)`.

Features to build:
1. `Amount_log` — log1p transform of Amount. Why: Amount is right-skewed (most transactions are small, a few are huge). Log transform makes it more normally distributed, which helps most ML models.
2. `Amount_scaled` — StandardScaler on Amount. Same reason as Project 01 — brings Amount to same scale as V1-V28.
3. `amount_above_mean` — binary flag: is this transaction above the mean amount? Fraud patterns often cluster around specific amount ranges.
4. `v_sum` — sum of all V features. A simple aggregate that captures overall signal strength.

**Concept to teach:** Feature engineering is the art of giving the model better inputs. You're not adding information, you're representing existing information in forms that are easier for algorithms to learn from.

---

### Day 4 — Validation

**Goal:** `ios_foundry/validate.py` with `validate_dataset(df, config)`.

Checks to implement:
1. Row count — must be above `min_rows` in config
2. Required columns — all columns from config must be present
3. Fraud rate — must be within `min_fraud_rate` and `max_fraud_rate`
4. No nulls — after cleaning, no nulls should remain
5. Class balance — log the exact fraud rate
6. Returns a `ValidationReport` dict: `{passed: bool, checks: {}, warnings: []}`

**Concept to teach:** Data validation is a contract. You're asserting that the data meets the minimum requirements for training. Without this, silent data corruption can flow through to a trained model and you'd never know why it suddenly got worse.

---

### Day 5 — Versioner + Full Pipeline

**Goal:** Wire everything together in `scripts/run_pipeline.py`. One command, full run.

`ios_foundry/versioner.py` — `save_versioned_dataset(df, path)`:
- Saves the processed dataset as a CSV with a timestamp in the filename
- Saves a `metadata.json` alongside it with: shape, fraud rate, feature list, timestamp, config hash

`scripts/run_pipeline.py` — calls all four modules in sequence:
```
load_raw() → clean_dataset() → engineer_features() → validate_dataset() → save_versioned_dataset()
```
Prints a pipeline summary at the end.

**Concept to teach:** Why versioning matters — when you train a model in Project 03, you need to know exactly which dataset version it was trained on. If you later discover a data bug, you need to trace it back. The metadata.json is your audit trail.

---

### Day 6 — Tests

**Goal:** `tests/test_clean.py`, `tests/test_features.py`, `tests/test_validate.py`

Key tests to write:
- `test_clean_removes_nulls` — inject nulls, verify they're gone
- `test_clean_removes_duplicates` — inject duplicates, verify count drops
- `test_features_amount_log_is_non_negative` — log1p(Amount) should never be negative
- `test_validate_catches_missing_columns` — remove a required column, verify validation fails
- `test_validate_catches_wrong_fraud_rate` — inject too much fraud, verify validation fails
- `test_full_pipeline_runs_end_to_end` — run the full pipeline on a small sample, verify output exists

Run with: `pytest tests/ -v`

---

### Day 7 — README + Commit

Write the README following the same structure as Project 01's README. Then final commit and tag.

---

## How Project 02 Connects to Project 01

The user built `ios_eval/data_loader.py` in Project 01. That was a minimal loader — just enough to get data into models. Project 02 is the full, production version of that concept.

In Project 03, when the user fine-tunes a model, they will use Project 02's pipeline to produce the training dataset. The eval harness from Project 01 will then score that model's outputs. These two projects are the foundation everything else builds on.

You can reference Project 01 code directly when relevant:
- `eval-harness/ios-risk-eval-harness/ios_eval/data_loader.py` — show how Project 02's pipeline is a more robust version
- `eval-harness/ios-risk-eval-harness/ios_eval/metrics.py` — available for evaluating pipeline output quality

---

## Running Commands

Always use these patterns:

```bash
# Run pipeline
cd ~/eval-harness/ios-risk-data-foundry
source venv/bin/activate
PYTHONPATH=. python3 scripts/run_pipeline.py

# Run tests
PYTHONPATH=. pytest tests/ -v

# Commit pattern
git add <specific files>
git commit -m "descriptive message"
git push origin main
```

---

## What NOT To Do

- Do not give the user the full implementation of any file at once
- Do not skip explaining concepts before writing code
- Do not use `wandb` — it's broken on Python 3.14
- Do not commit `data/raw/`, `data/processed/`, `venv/`, or `__pycache__/`
- Do not run `git add -A` or `git add .` — always add specific files
- Do not create files the build plan doesn't call for
- Do not over-engineer — keep each function focused on one job

---

## The Bigger Picture

This is Project 02 of 12. The user is building IntelligenceOS — a domain-specific AI platform for Finance Ops & Risk. The 12-project arc:

| # | Project | Status |
|---|---------|--------|
| 01 | IOS Risk Eval Harness | ✅ Complete |
| 02 | Domain Data Foundry | 🔨 You are here |
| 03 | Domain Intelligence Core (fine-tune Llama/Mistral) | Upcoming |
| 04 | Verification & Governance System | Upcoming |
| 05 | Agent Runtime v1 | 🚀 First Deploy |
| 06 | First SKU MVP | 🚀 Pilot Customers |

Every line of code is IntelligenceOS. Not a learning exercise. The real thing.
