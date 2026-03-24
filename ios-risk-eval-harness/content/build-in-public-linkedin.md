# LinkedIn Post — Build in Public

---

**Option A (Professional / Technical audience)**

I just completed the first project in a 12-month AI platform build.

Here's what I built, what I learned, and why the order of operations matters more than the model.

**The project:** A fraud detection evaluation harness. 284,807 real credit card transactions. 0.17% fraud rate.

**The approach most people take:** Pick a model. Train it. Check accuracy. Ship it.

**The problem with that approach:** A model that predicts "not fraud" on every transaction is 99.83% accurate. And completely useless. Accuracy is the wrong metric when your data is this imbalanced.

**What I did instead:** Built the measurement infrastructure first.

Before training a single model, I built a reusable evaluation module with three functions:
- compute_core_metrics() — precision, recall, F1, FPR, ROC AUC, average precision
- evaluate_threshold_range() — shows the full precision/recall tradeoff across every threshold
- find_optimal_threshold() — automatically selects the best threshold for a given business priority

Only then did I train models.

**The results across three models:**

Logistic Regression (baseline) → avg_precision: 0.716, false alarms: 1,441
SMOTE + Random Forest → avg_precision: 0.829, false alarms: 112 (-92%)
XGBoost → avg_precision: 0.869, missed fraud: 14, false alarms: 11

XGBoost caught 84 of 98 fraud cases in the test set while raising only 11 false alarms across 56,962 transactions.

**The lesson that will stick:**

Evaluation infrastructure outlasts any individual model. The functions I built in week 1 will evaluate every model I train for the next 12 months. Building the measurement layer first wasn't overhead — it was the most leveraged work I did.

This is Project 01 of IntelligenceOS — a 12-project build from eval harness to full AI platform.

Full case study and code in comments.

---

**Option B (Shorter / Story-driven)**

7 days ago I started building an AI platform from scratch.

Not a tutorial project. The real thing.

Project 01: a fraud detection evaluation harness.

The dataset has 284,807 transactions and 492 fraud cases. That's 0.17%. Before I trained a single model, I had to answer one question: how do I even know if a model is working?

Because accuracy is useless here. A model that never flags fraud is 99.83% accurate.

So I built the measurement infrastructure first. Precision, recall, threshold analysis, average precision — a full evaluation suite that every model runs through.

Then I trained three models:
→ Logistic Regression: missed 52 fraud cases
→ Random Forest + SMOTE: missed 20
→ XGBoost: missed 14

The same evaluation code ran on all three. The comparison is fair because the measurement is consistent.

21% improvement from baseline to best model. 38 additional fraud cases caught.

Building in public. 11 more projects to go.

Code: [GitHub link]
Deep dive: [Substack link]

#BuildInPublic #MachineLearning #FraudDetection #AI #Python

---

*Use Option A for a technical/ML audience. Use Option B for a broader professional audience. Add real links before posting.*
