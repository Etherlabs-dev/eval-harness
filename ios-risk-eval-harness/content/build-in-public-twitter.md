# Build in Public — X (Twitter) Thread

---

**Tweet 1 (Hook)**
Built a fraud detection system from scratch this week.

99.83% accuracy. Sounds great.

It caught zero fraud.

Here's why accuracy is the most dangerous metric in ML 🧵

---

**Tweet 2**
The dataset: 284,807 credit card transactions.

492 are fraud. That's 0.17%.

A model that says "not fraud" on every single transaction gets 99.83% accuracy.

That model is useless. And most teams would ship it.

---

**Tweet 3**
The problem is called class imbalance.

When your positive class (fraud) is 577x rarer than your negative class (legit), standard ML breaks down in 3 ways:

• Accuracy becomes meaningless
• Default thresholds fail
• Models learn the wrong thing

---

**Tweet 4**
So what metrics actually matter?

• Precision — of all fraud flags, how many were real?
• Recall — of all real fraud, how much did we catch?
• Avg Precision — overall quality on imbalanced data
• FPR — how often do we wrongly flag innocent customers?

Before I trained a single model, I built the measurement system.

---

**Tweet 5**
Baseline: Logistic Regression with class_weight='balanced'

At default threshold 0.5:
• Precision: 0.059
• Recall: 0.918
• False positives: 1,441

It caught 92% of fraud — but raised 1,441 false alarms to do it.

---

**Tweet 6**
The threshold insight that changed everything:

The 0.5 cutoff is arbitrary on imbalanced data.

I built a function that sweeps every threshold from 0.0 to 1.0 and shows you the precision/recall tradeoff at each point.

The real optimal threshold was 0.35 — not 0.5.

---

**Tweet 7**
Model 2: SMOTE + Random Forest

SMOTE generates synthetic fraud examples to balance training data.
394 fraud cases → 227,451 synthetic examples.

Result:
• Avg precision: 0.829 (+16% over baseline)
• False positives: 112 (down from 1,441)

One technique. 92% fewer false alarms.

---

**Tweet 8**
Model 3: XGBoost

Instead of SMOTE, XGBoost handles imbalance natively.
scale_pos_weight = 577 (legit/fraud ratio).

Builds trees sequentially — each one corrects the last one's mistakes.

Result:
• Avg precision: 0.869 (+21% over baseline)
• Caught 84 of 98 fraud cases
• Only 11 false alarms across 56,962 transactions

---

**Tweet 9**
Final comparison:

```
Model                  avg_precision  recall  fp   fn
Logistic Regression    0.716         0.469   11   52
SMOTE + Random Forest  0.829         0.796   19   20
XGBoost                0.869         0.857   11   14
```

Same data. Same eval system. Three different approaches to the same problem.

---

**Tweet 10**
The lesson:

Build your measurement system first.
Before the model. Before the training loop. Before anything.

You can't improve what you can't measure.

This eval harness is Project 01 of IntelligenceOS — the measurement infrastructure every future model gets scored against.

---

**Tweet 11**
What's next:

Project 02 — Domain Data Foundry
Building the pipeline that takes raw data → cleans → engineers features → versions → exports training-ready datasets with one command.

Building in public. Every project. Every step.

GitHub: https://github.com/Etherlabs-dev/eval-harness

---

**Tweet 12 (CTA)**
If you're building in fintech or fraud detection and want to talk shop — my DMs are open.

And if this was useful, repost the first tweet. Someone building in ML right now needs to hear that accuracy is a lie.

🔁
