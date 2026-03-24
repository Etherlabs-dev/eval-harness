# Reddit Posts — Build in Public

---

## Post 1: r/MachineLearning or r/learnmachinelearning

**Title:** Built a fraud detection eval harness from scratch — here's what the numbers actually look like on real imbalanced data

**Body:**

I just finished a week-long project building an evaluation harness for credit card fraud detection. Sharing the full results because I think the numbers tell an interesting story about imbalanced classification that tutorials often skip over.

**The dataset:** ULB Credit Card Fraud (Kaggle) — 284,807 transactions, 492 fraud. 0.17% positive class.

**What I built before training any model:**

A reusable metrics module with three functions:

1. `compute_core_metrics(y_true, y_pred, y_prob)` — calculates precision, recall, F1, FPR, ROC AUC, average precision from scratch using confusion matrix components. Zero-division guards throughout.

2. `evaluate_threshold_range(y_true, y_prob)` — sweeps thresholds 0.0 to 1.0 in 0.05 steps, returns a DataFrame. Useful for visualising the precision/recall tradeoff before committing to a threshold.

3. `find_optimal_threshold(y_true, y_prob, metric='f1')` — finds the threshold that maximises a given metric. Parameterised so you can optimise for recall if you're prioritising fraud capture, or F1 for balance.

**Results across three models (at optimal threshold for each):**

```
Model                  avg_prec  precision  recall    f1    fp   fn   threshold
Logistic Regression    0.7156    0.8070     0.4694  0.5935  11   52    1.00
SMOTE + Random Forest  0.8293    0.8041     0.7959  0.8000  19   20    0.85
XGBoost                0.8693    0.8842     0.8571  0.8705  11   14    0.35
```

**A few things worth noting:**

- ROC AUC was 0.97 for all three models. Average precision ranged from 0.716 to 0.869. On imbalanced data, avg_precision is the more honest metric — ROC AUC inflates because of the massive true negative count.

- The optimal threshold varied wildly: 1.0 for Logistic Regression, 0.85 for Random Forest, 0.35 for XGBoost. Default 0.5 would have given significantly worse results for all three.

- SMOTE dropped false positives from 1,441 to 112 at default threshold (0.5). That's the biggest single-step improvement in the whole project.

- XGBoost with `scale_pos_weight=577` performed better than SMOTE + RF without generating any synthetic data. Faster training too.

**What I'm not sure about:**

Using `find_optimal_threshold` on the test set to pick the threshold feels slightly leaky — ideally you'd pick the threshold on a validation set and evaluate on test. But for a single-dataset project without a three-way split, I used the full test set for both. Happy to hear thoughts on this.

Code on GitHub: [link]

---

## Post 2: r/buildinpublic or r/startups

**Title:** Month 1 of building an AI platform in public — first project complete, here's what I shipped

**Body:**

I'm building IntelligenceOS — a domain-specific AI platform for finance and risk — from scratch over 12 months. Sharing every project publicly as I go.

**Project 01 is done: IOS Risk Eval Harness**

The first project isn't a product. It's the measurement infrastructure that every future product gets evaluated against. This is intentional — you cannot improve what you cannot measure, and you cannot trust improvement claims without consistent measurement.

**What I shipped:**

- `ios_eval/metrics.py` — reusable evaluation module, three functions, works on any binary classifier
- `ios_eval/data_loader.py` — data pipeline with stratified splitting and scaling
- Three model scripts: Logistic Regression, SMOTE + Random Forest, XGBoost
- `scripts/generate_report.py` — runs all three models and outputs a comparison table in one command

**The headline result:**

21% improvement in average precision from baseline (0.716) to best model (0.869). XGBoost catches 84 of 98 fraud cases in the test set with only 11 false alarms across 56,962 transactions.

**Why I'm building in public:**

Accountability. I have a 12-project roadmap. Each project builds infrastructure the next one requires. The sequence is deliberate — by Month 4 I have something deployable. By Month 12 I have a platform.

If you're building something similar or have feedback on the approach, I'd love to hear it.

GitHub: [link]
Full writeup: [Substack link]

---

*Choose the post based on subreddit. r/MachineLearning and r/learnmachinelearning for Post 1. r/buildinpublic, r/startups, or r/SideProject for Post 2. Add links before posting.*
