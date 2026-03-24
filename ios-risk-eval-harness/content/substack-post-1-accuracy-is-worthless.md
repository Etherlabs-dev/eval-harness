# Substack Post 1 of 3
## "Why 99.8% Accuracy is Worthless — and What to Use Instead"

*Part 1 of a 3-part series on building a fraud detection system from scratch*

---

There's a number that looks great on a resume, sounds impressive in a demo, and means almost nothing in real fraud detection.

That number is accuracy.

Here's why.

---

### The Dataset

Imagine you're handed a dataset of 284,807 credit card transactions. Your job is to build a model that identifies which ones are fraudulent.

You open the data. You find 492 fraud cases.

That's 0.17% of all transactions.

Before you write a single line of code, I want you to think about what happens if your model just predicts "not fraud" on every single transaction, no matter what.

Let's count:
- 284,315 legitimate transactions → predicted "not fraud" → all correct
- 492 fraud cases → predicted "not fraud" → all wrong

Total correct: 284,315 out of 284,807.

**Accuracy: 99.83%.**

Your model caught zero fraud. It's completely useless. And it scores 99.83% accuracy.

This is the class imbalance problem. It breaks accuracy as a metric completely.

---

### What Actually Matters

When your model makes a prediction, every transaction falls into one of four buckets:

```
                    Predicted: Legit    Predicted: Fraud
Actual: Legit           TN                   FP
Actual: Fraud           FN                   TP
```

- **TP (True Positive):** Fraud correctly caught. This is the goal.
- **TN (True Negative):** Legitimate transaction correctly cleared. Good.
- **FP (False Positive):** Legitimate transaction wrongly flagged as fraud. Costs customer trust.
- **FN (False Negative):** Fraud missed entirely. Costs real money.

From these four numbers, the metrics that actually tell you something:

**Precision = TP / (TP + FP)**
*Of all the fraud flags my model raised, what percentage were real fraud?*

If your model flags 100 transactions as fraud and only 6 are actually fraud — your precision is 6%. You're crying wolf constantly.

**Recall = TP / (TP + FN)**
*Of all the real fraud in the dataset, what percentage did my model catch?*

If there are 98 fraud cases and your model catches 84 — your recall is 85.7%. You're catching most of the fraud.

**F1 = 2 × (Precision × Recall) / (Precision + Recall)**
*A single number that balances both.*

Useful when you care about both precision and recall equally. In practice, fraud teams usually weight recall higher — missing fraud is more expensive than a false alarm.

**Average Precision**
*The overall quality of your probability scores across all possible thresholds.*

This is the metric I trust most on imbalanced data. It answers: regardless of where you set your decision threshold, how good is this model at separating fraud from legit? Score of 1.0 is perfect. Score of 0.5 is barely better than random.

---

### The Threshold Nobody Talks About

Here's something most tutorials skip entirely.

Your model doesn't output a 0 or a 1. It outputs a probability. Something like: "I'm 73% confident this transaction is fraud."

You need a rule to convert that probability into a decision. That rule is the threshold.

The default threshold is 0.5 — if the model is more than 50% confident it's fraud, flag it as fraud.

But 0.5 is completely arbitrary.

Look at what happens when you sweep the threshold from 0.0 to 1.0 on a real model:

```
threshold  precision  recall    fpr
0.00       0.400      1.000    1.000   ← flags everything as fraud
0.15       0.571      1.000    0.500   ← still too many false alarms
0.35       0.884      0.857    0.000   ← sweet spot
0.70       1.000      0.500    0.000   ← misses half the fraud
0.95       0.000      0.000    0.000   ← flags nothing
```

At threshold 0.0: the model flags every transaction as fraud. Perfect recall (catches 100% of fraud) but terrible precision (flags innocent customers constantly).

At threshold 0.95: the model is so conservative it barely flags anything. Almost no false alarms, but it misses most of the fraud.

At threshold 0.35: the sweet spot for this model — 88% precision, 86% recall, zero false positive rate.

**The threshold is a business decision, not a technical default.** A bank that prioritises catching fraud sets a low threshold. A bank that prioritises customer experience sets a higher one. The data scientist's job is to show the tradeoff table, not to pick 0.5 by default.

---

### What My Baseline Model Actually Did

When I trained the simplest possible model (Logistic Regression with balanced class weights) on this dataset and evaluated it at the default 0.5 threshold:

- Caught 90 out of 98 fraud cases — recall: 91.8% ✓
- Raised 1,441 false alarms on innocent transactions ✗
- Precision: 5.9%

Every 16 fraud flags, only 1 was real fraud. The other 15 were innocent customers being incorrectly flagged.

That's not a usable fraud detection system. It's a false alarm machine that occasionally catches fraud.

**Average precision: 0.716.**

That number is the baseline. Everything I build from here has to beat it.

---

### Coming Up

In Part 2, I'll show exactly how I fixed the false alarm problem — using SMOTE to balance the training data and Random Forest to learn more complex fraud patterns. False alarms dropped from 1,441 to 112.

In Part 3, I'll show the final model comparison: three models, one dataset, one winner — and why XGBoost outperformed both without any synthetic data generation.

The code for everything in this series is on GitHub: [link]

---

*This is part of my build-in-public series documenting IntelligenceOS — a 12-project AI platform build across 12 months. Project 01 is the evaluation harness. Everything ships as real, working code.*

*Subscribe to follow the full build.*
