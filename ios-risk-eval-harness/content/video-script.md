# Video Script
## "I Built a Fraud Detection System From Scratch — Here's Everything"

**Format:** Screen recording + voiceover
**Target length:** 10-12 minutes
**Tone:** Direct, technical but accessible. No filler. No hype.

---

### SECTION 1 — HOOK (0:00 – 1:00)
*[Screen: Show the final report output in terminal]*

"This table is the result of 7 days of work.

Three models. One dataset. 284,807 real credit card transactions.

What you're looking at is a comparison of three fraud detection models — and by the end of this video, you'll understand exactly what every number in that table means, how I built the system that generated it, and why I built it in this specific order.

This isn't a tutorial. There's no dataset.head() and then a sklearn import. This is the way you'd actually approach a real fraud detection problem — measurement first, models second.

Let's go."

---

### SECTION 2 — THE PROBLEM (1:00 – 2:30)
*[Screen: Open creditcard.csv, show shape, show Class value_counts()]*

"Here's the dataset. 284,807 transactions. 31 columns.

One column matters most: Class. Zero means legitimate. One means fraud.

Let me show you the distribution."

*[Run: df.Class.value_counts()]*

"492 fraud. 284,315 legitimate. That's 0.17%.

Now here's the question I want you to sit with: if I built a model that predicted 'not fraud' on every single transaction — no matter what — what would its accuracy be?

[pause]

99.83%. It would be right 99.83% of the time. And it would catch zero fraud.

This is why accuracy is completely useless as a metric in fraud detection. The class imbalance breaks it. A model can look great on paper while doing nothing useful.

So the first thing I had to build wasn't a model. It was the right way to measure one."

---

### SECTION 3 — THE METRICS (2:30 – 4:30)
*[Screen: Open metrics.py, walk through compute_core_metrics()]*

"Before I touched a model, I wrote this file — metrics.py.

This is the evaluation infrastructure. Every model I train — today, next month, next year — runs through the same functions. That's the point. Consistent measurement makes comparison meaningful.

The foundation is the confusion matrix. When a model makes a prediction, every transaction falls into one of four buckets."

*[Draw or show confusion matrix diagram]*

"True Positive — fraud correctly caught. This is the goal.
True Negative — legit correctly cleared. Good.
False Positive — legit flagged as fraud. Costs customer trust.
False Negative — fraud missed. Costs real money.

From those four numbers, every metric I care about is derived."

*[Scroll through the function, point to each metric]*

"Precision — of all the fraud flags my model raises, how many are real?
Recall — of all real fraud, how much am I catching?
Average precision — the honest overall quality score on imbalanced data.

Notice these zero-division guards on every line. If the model never predicts fraud, the denominator is zero. Without the guard — crash. With it — 0.0 and the code continues. This is the difference between research code and production code.

Now let me show you something more interesting — the threshold."

---

### SECTION 4 — THE THRESHOLD (4:30 – 6:00)
*[Screen: Run evaluate_threshold_range() demo, show output table]*

"Your model doesn't output a 0 or a 1. It outputs a probability. '73% confident this is fraud.'

You need a rule to convert that into a decision. That rule is the threshold. Default is 0.5. But 0.5 is completely arbitrary.

This function sweeps every threshold from 0.0 to 1.0 and shows you what happens to your metrics at each point.

Watch what happens."

*[Run the function, let the table print]*

"At threshold 0.0 — the model flags everything as fraud. Perfect recall, terrible precision. Every innocent customer gets flagged.

As you increase the threshold — precision goes up, recall goes down. You're catching less fraud but raising fewer false alarms.

The threshold is a business decision. A bank that's most worried about fraud losses sets it low. A bank that prioritises customer experience sets it higher. My job as the engineer is to show this table, not to pick 0.5 by default."

---

### SECTION 5 — MODEL 1: LOGISTIC REGRESSION (6:00 – 7:30)
*[Screen: Open run_eval.py, run it]*

"Model 1. The baseline. Logistic Regression.

I always start with the simplest possible model. Not because I think it'll win. Because I need a floor — a number that every subsequent model has to beat."

*[Wait for output to print]*

"At default threshold: precision 6%, recall 92%, 1,441 false alarms.

It catches almost all the fraud — but it flags 1,441 innocent customers to do it. For every real fraud flag, there are 16 false alarms.

At the optimal threshold — 1.0, only flagging when 100% confident — precision jumps to 81% but recall drops to 47%. It's now missing more than half the fraud.

Baseline average precision: 0.716. That's the number to beat."

---

### SECTION 6 — MODEL 2: SMOTE + RANDOM FOREST (7:30 – 9:00)
*[Screen: Open train_smote_rf.py, run it]*

"Model 2. Two changes: better training data and a more powerful model.

The core problem with the baseline is that the model only sees 394 fraud cases during training. That's not enough to learn what fraud looks like.

SMOTE fixes that. It generates synthetic fraud examples by interpolating between real ones. Watch the before and after."

*[Let it run, point to the SMOTE output lines]*

"Before SMOTE: 394 fraud cases. After: 227,451. One for every legitimate transaction.

Critical rule: SMOTE goes on the training data only. The test set stays untouched — it has to reflect reality.

Random Forest: 100 independent decision trees, each learning slightly different patterns. The majority vote wins."

*[Point to results]*

"False alarms dropped from 1,441 to 19. That's a 99% reduction.
Missed fraud: 52 down to 20.
Average precision: 0.829. Up from 0.716."

---

### SECTION 7 — MODEL 3: XGBOOST (9:00 – 10:30)
*[Screen: Open train_xgboost.py, run it]*

"Model 3. XGBoost.

Random Forest builds 100 trees independently and averages them. XGBoost builds trees sequentially — each tree specifically corrects the mistakes of the previous one. That's the key difference.

Also, no SMOTE. Instead: scale_pos_weight equals the legit-to-fraud ratio. 577. This tells the model that misclassifying a fraud case is 577 times more costly than misclassifying a legitimate one. Same effect as SMOTE — faster, no synthetic data."

*[Let it run, point to results]*

"Average precision: 0.869. The best yet.
14 missed fraud cases. 11 false alarms.
F1: 0.870.

And the optimal threshold is 0.35 — much lower than the other models. XGBoost's probability scores are better calibrated, so a lower threshold catches more fraud without flooding you with false alarms."

---

### SECTION 8 — FINAL REPORT (10:30 – 11:30)
*[Screen: Run generate_report.py]*

"Now the final report. One command. All three models trained and compared."

*[Let it run — takes 2-3 minutes, fast-forward or cut to result]*

"There it is.

XGBoost wins every metric that matters. Best average precision. Best F1. Fewest missed fraud cases.

The progression tells the story:
Logistic Regression: 0.716 — the floor
Random Forest: 0.829 — solved the data imbalance problem
XGBoost: 0.869 — solved it more elegantly and learned more complex patterns

38 additional fraud cases caught vs the baseline. Each one a real transaction that would have been missed."

---

### SECTION 9 — CLOSING (11:30 – 12:00)
*[Screen: Show GitHub repo]*

"Everything in this video is on GitHub. The metrics module, the data pipeline, all three training scripts, the report generator. Clean code, no notebooks.

This is Project 01 of a 12-project AI platform I'm building over 12 months. The eval harness I built here will score every model I train for the rest of the build.

Next project: Domain Data Foundry — building the data pipeline that feeds real financial data into everything I just built.

I'm documenting everything publicly. Links in the description.

If you have questions about anything I covered — leave a comment."

---

### Production Notes

**Recording setup:**
- Use a dark terminal theme — easier to read on video
- Increase font size to at least 16pt before recording
- Close all notifications
- Record at 1080p minimum

**Editing cuts to make:**
- Cut the SMOTE training wait time (it takes ~90 seconds) — jump cut to results
- Cut the generate_report.py model training (2-3 mins total) — jump cut to final table
- Add simple text overlays on the confusion matrix explanation

**Thumbnail:**
- Show the final comparison table
- Text overlay: "3 models. 1 dataset. 21% improvement."
- Keep it clean — no stock photos of credit cards

**Posting:**
- YouTube as primary
- Clip Section 2 (the 99.83% accuracy problem) as a standalone 60-second short
- LinkedIn video post using the Section 8 final report reveal

---

*Total recording time estimate: 45-60 mins with pauses and retakes. Edit down to 10-12 mins.*
