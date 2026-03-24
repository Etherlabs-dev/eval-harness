# X / Twitter Thread — Build in Public

---

**Tweet 1 (Hook)**
I spent 7 days building a fraud detection system from scratch.

Not a tutorial. Not a Kaggle notebook.

A real evaluation harness that proved a 21% performance improvement across 3 model architectures.

Here's everything I built and what I learned 🧵

---

**Tweet 2 (The Problem)**
The dataset: 284,807 credit card transactions.

492 are fraud. That's 0.17%.

If a model predicts "not fraud" on every single transaction — it's right 99.83% of the time.

And it's completely useless.

This is why accuracy is a lie in fraud detection.

---

**Tweet 3 (The Right Metrics)**
What actually matters:

• Precision — of every fraud flag raised, how many were real?
• Recall — of all real fraud, how much did you catch?
• Avg Precision — honest performance on imbalanced data
• FPR — how often did you wrongly accuse an innocent person?

These 4 numbers tell the real story.

---

**Tweet 4 (Build Order)**
Most people build the model first.

I built the measurement infrastructure first.

metrics.py → 3 functions:
- compute_core_metrics()
- evaluate_threshold_range()
- find_optimal_threshold()

Every model I ever train runs through these same functions. Results are always comparable.

---

**Tweet 5 (The Threshold Insight)**
Here's something most ML tutorials skip:

The 0.5 threshold is arbitrary.

This table shows precision and recall at every threshold from 0.0 to 1.0:

At 0.0 → catch everything, annoy everyone
At 0.95 → catch nothing, bother no one
At 0.35 → the sweet spot for XGBoost

Threshold is a business decision, not a technical default.

---

**Tweet 6 (Baseline Model)**
Model 1: Logistic Regression

Results at threshold 0.5:
• Caught 90/98 fraud cases ✓
• Raised 1,441 false alarms ✗
• avg_precision: 0.716

It catches fraud but at the cost of flagging 1,441 innocent customers.

This is the baseline. Everything has to beat this.

---

**Tweet 7 (SMOTE)**
The problem: 492 fraud cases vs 227,451 legit.

The model sees so few fraud examples it barely learns what fraud looks like.

Fix: SMOTE — generates synthetic fraud examples by interpolating between real ones.

Before: 394 fraud in training set
After: 227,451 fraud in training set

Same test set. No fake data in evaluation.

---

**Tweet 8 (Random Forest Results)**
Model 2: SMOTE + Random Forest

• Fraud missed: 52 → 20 (-62%)
• False alarms: 1,441 → 112 (-92%)
• avg_precision: 0.716 → 0.829 (+16%)

The model finally learned what fraud looks like.

But we're not done.

---

**Tweet 9 (XGBoost)**
Model 3: XGBoost

Different approach to imbalance — no SMOTE.

Instead: scale_pos_weight = 577 (legit/fraud ratio)
Each tree corrects the mistakes of the previous one.

Result:
• Fraud missed: 14 (down from 52)
• False alarms: 11
• avg_precision: 0.869

---

**Tweet 10 (Final Report)**
Final comparison across 56,962 test transactions:

```
Model               avg_prec  recall   f1    fp   fn
Logistic Regression  0.716    0.469   0.594  11   52
Random Forest        0.829    0.796   0.800  19   20
XGBoost              0.869    0.857   0.870  11   14
```

XGBoost wins everything.
38 additional fraud cases caught vs baseline.
Same false alarm count as Logistic Regression.

---

**Tweet 11 (What I Learned)**
The 5 things this project taught me:

1. Measure before you model
2. Accuracy is useless on imbalanced data
3. Threshold is a business decision
4. SMOTE before training, never before testing
5. Evaluation infrastructure outlasts any individual model

---

**Tweet 12 (What's Next)**
This is Project 01 of a 12-project AI platform I'm building over 12 months.

Next: Domain Data Foundry — building the pipeline that feeds real financial data into everything I just built.

Following the full build in public. Every project ships real code.

Repo: [GitHub link]
Full writeup: [Substack link]

---

*Note: Add actual GitHub and Substack links before posting. Post tweets 1-3 together for the hook, then space remaining tweets 30-60 mins apart for engagement.*
