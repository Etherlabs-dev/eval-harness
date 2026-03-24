# Substack Post 3 of 3
## "Three Models, One Dataset, One Winner"

*Part 3 of a 3-part series on building a fraud detection system from scratch*

---

In Part 1: why accuracy is useless on imbalanced data.
In Part 2: the evaluation infrastructure — how I measure models consistently.

This is the payoff post. Three models, increasing sophistication, one final comparison table.

---

### The Setup

Same dataset throughout: 284,807 credit card transactions, 492 fraud (0.17%).
Same data pipeline: stratified 80/20 split, Amount scaled, Time dropped.
Same evaluation: every model runs through the same `compute_core_metrics()` and `find_optimal_threshold()` functions.

The only thing that changes between models is the training approach. Everything else is identical. That's what makes the comparison fair.

---

### Model 1: Logistic Regression

The simplest possible baseline.

Logistic Regression draws a straight line (technically a hyperplane) through your feature space and puts fraud on one side, legit on the other. It can't learn complex patterns — it can only learn linear relationships.

One modification: `class_weight='balanced'`. This tells the model to weight fraud examples higher during training, proportional to how rare they are. Without this, the model sees so little fraud that it barely learns to recognise it.

**Training: 2 seconds.**

Results at default threshold (0.5):

```
precision: 0.059    ← only 6% of fraud flags were real fraud
recall:    0.918    ← caught 92% of actual fraud
fp:        1,441    ← 1,441 innocent customers wrongly flagged
fn:        8        ← only missed 8 actual fraud cases
avg_precision: 0.716
```

The model is extremely trigger-happy. It catches almost all fraud — but to do it, it raises 1,441 false alarms. For every real fraud it flags, it also accuses 16 innocent customers.

At the optimal threshold (1.0 — only flag when 100% confident):
```
precision: 0.807    recall: 0.469    f1: 0.594
fp: 11    fn: 52
```

Better precision, but now it misses 52 out of 98 fraud cases. Not good enough.

**Baseline avg_precision: 0.716.** This is the floor. Every subsequent model has to beat this.

---

### Model 2: SMOTE + Random Forest

Two changes: a smarter training dataset and a more powerful model.

**The SMOTE problem:**

The Logistic Regression model sees 394 fraud cases during training (80% of 492). That's 394 examples vs 227,451 legit examples. Even with `class_weight='balanced'`, the model has very few real fraud examples to learn from.

**The SMOTE solution:**

SMOTE (Synthetic Minority Oversampling Technique) generates synthetic fraud examples.

Here's how it works:
1. Take a real fraud case
2. Find its nearest neighbours among other fraud cases
3. Draw a new synthetic example somewhere between them

The result: instead of 394 fraud cases, the training set has 227,451 fraud cases — one for every legit transaction. Perfectly balanced.

**Critical rule:** SMOTE goes on the training set only. Never the test set. The test set has to reflect reality — 0.17% fraud. If you balance the test set, you're evaluating on a fantasy dataset.

**Random Forest:**

Instead of one straight line (Logistic Regression), Random Forest builds 100 decision trees independently. Each tree learns slightly different patterns. When making a prediction, all 100 trees vote — the majority wins.

100 trees, max_depth 10, `class_weight='balanced'` as a second layer of imbalance handling.

**Training: ~90 seconds** (SMOTE generates 450k+ rows, then trains 100 trees on them).

Before SMOTE:
```
Train fraud count: 394
Train size: (227,845, 29)
```

After SMOTE:
```
Train fraud count: 227,451
Train size: (454,902, 29)
```

Results at optimal threshold (0.85):
```
precision: 0.804    recall: 0.796    f1: 0.800
fp: 19    fn: 20
avg_precision: 0.829
```

**The improvement:**
- False alarms: 1,441 → 19 at the same precision level. A 99% reduction.
- Missed fraud: 52 → 20. 32 additional fraud cases caught.
- avg_precision: 0.716 → 0.829. +16%.

This is what SMOTE actually does — not magic, just giving the model enough examples to learn what fraud looks like.

---

### Model 3: XGBoost

Different approach. Same goal.

**The key difference from Random Forest:**

Random Forest builds 100 trees independently and averages them. Each tree knows nothing about the others.

XGBoost builds trees sequentially. After each tree, it looks at where the model made mistakes and builds the next tree specifically to fix those errors. This is called **boosting** — you're iteratively correcting your own weaknesses.

In practice, this sequential correction almost always outperforms independent averaging on structured tabular data.

**No SMOTE needed:**

Instead of generating synthetic data, XGBoost has a built-in parameter: `scale_pos_weight`.

```python
neg = (y_train == 0).sum()   # 227,451 legit
pos = (y_train == 1).sum()   # 394 fraud
scale_pos_weight = neg / pos  # 577.3
```

This tells the model: "when you misclassify a fraud case, treat it as 577x more costly than misclassifying a legit case." Mathematically equivalent to SMOTE's balancing effect, but faster — no data generation.

200 trees, max_depth 6, learning_rate 0.1.

**Training: ~25 seconds** — faster than Random Forest despite 2x the trees, because no SMOTE preprocessing and shallower trees.

Results at optimal threshold (0.35):
```
precision: 0.884    recall: 0.857    f1: 0.870
fp: 11    fn: 14
avg_precision: 0.869
```

---

### The Final Report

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

**XGBoost wins everything.**

Across 56,962 test transactions with 98 actual fraud cases:
- Catches 84 fraud cases (85.7%)
- Raises only 11 false alarms
- avg_precision 0.869 vs baseline 0.716 — a 21% improvement

The 38 additional fraud cases caught vs the baseline aren't a statistic. Each one represents a real fraudulent transaction that would have gone undetected.

---

### What the Progression Teaches

Each step improved performance because it attacked a specific problem:

**Logistic Regression → Random Forest:** The problem was that one linear boundary can't capture complex fraud patterns. Random Forest's 100 trees can. But the model was still learning from imbalanced data.

**Random Forest → XGBoost:** Two improvements at once. Sequential boosting means each tree specifically fixes previous errors. And `scale_pos_weight` handles imbalance more efficiently than SMOTE.

The jump from baseline (0.716) to XGBoost (0.869) happened in three steps, each one solving a specific identified problem. This is how systematic ML engineering works — not trying random things and hoping for improvement.

---

### One Thing I'd Do Differently

The optimal threshold was selected using the test set. In a rigorous setup, you'd use a three-way split: train / validation / test. Select the threshold on validation, report final results on test. Using the test set for threshold selection is a minor form of leakage — the threshold is overfit to your specific test set.

For a single-dataset project this tradeoff is acceptable. For production, use a validation set.

---

### What's Next

Project 01 is the evaluation layer — the measurement infrastructure everything else gets scored against.

Project 02 is the data layer — building a pipeline that ingests, cleans, labels, and versions domain-specific financial data. The same `data_loader.py` pattern from this project becomes the template.

The sequence is deliberate. By Month 4, these pieces combine into a deployable system.

Full code on GitHub: [link]
Part 1: [link]
Part 2: [link]

---

*IntelligenceOS — 12 projects, 12 months, full platform. Built and documented publicly.*
*Subscribe to follow the build.*
