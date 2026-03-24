# Substack Post 2 of 3
## "How to Actually Measure a Fraud Detection Model"

*Part 2 of a 3-part series on building a fraud detection system from scratch*

---

In Part 1, I showed why accuracy is useless on imbalanced data and introduced the metrics that actually matter: precision, recall, F1, and average precision.

In this post I want to show you the code — specifically, the evaluation infrastructure I built before training a single model.

This is the piece most tutorials skip. They jump straight to the model. I think that's backwards.

---

### Build the Measurement Layer First

Here's the principle I used to design this project:

**You cannot improve what you cannot measure. And you cannot trust improvement claims without consistent measurement.**

If you build a model, evaluate it with some ad hoc code, then build a better model and evaluate it differently — your comparison is meaningless. You're not measuring the models against each other. You're measuring the models against two different rulers.

The solution is to build the evaluation infrastructure first and run every model through the same functions. The code I wrote in week 1 will evaluate every model I build for the next 12 months. That's the leverage.

---

### The Three Functions

All of this lives in `ios_eval/metrics.py`.

**Function 1: `compute_core_metrics()`**

```python
def compute_core_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    threshold: float = 0.5
) -> Dict[str, float]:
```

Takes three inputs:
- `y_true` — the real labels from the dataset (0 = legit, 1 = fraud)
- `y_pred` — what the model predicted (0 or 1)
- `y_prob` — the model's confidence score (0.0 to 1.0), optional

Returns a dictionary with every relevant metric:

```python
{
    'precision':     float,
    'recall':        float,
    'f1':            float,
    'fpr':           float,
    'tn':            int,
    'fp':            int,
    'fn':            int,
    'tp':            int,
    'roc_auc':       float,   # None if y_prob not provided
    'avg_precision': float,   # None if y_prob not provided
}
```

A few design decisions worth explaining:

**Why a dictionary?** If you return raw numbers (`return precision, recall, f1...`) the caller has to remember the exact order to unpack them. A dictionary means any code that calls this function can do `metrics['recall']` and get exactly what it asked for — unambiguous regardless of how long ago you wrote the calling code.

**Why `float()` and `int()` casting?** NumPy has its own number types (`np.float64`, `np.int64`) that look like Python numbers but cause silent bugs when you try to log them to JSON or experiment trackers. Casting to plain Python types prevents that.

**Why zero-division guards on every metric?**

```python
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
```

If a model never predicts fraud (which can happen at high thresholds), `tp + fp = 0`. Without the guard, Python crashes with a ZeroDivisionError. With it, you get 0.0 and execution continues. This matters in production — you don't want your evaluation pipeline crashing because one model was too conservative.

---

**Function 2: `evaluate_threshold_range()`**

```python
def evaluate_threshold_range(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> pd.DataFrame:
```

Sweeps thresholds from 0.0 to 1.0 in 0.05 steps and returns a full DataFrame.

The key line inside the function:

```python
y_pred = (y_prob >= thresh).astype(int)
```

This is doing the threshold conversion automatically. Take the probability scores, compare each one to the threshold, convert True/False to 1/0. One line.

The output on a real model looks like this:

```
threshold  precision  recall     f1      fpr
0.00       0.400      1.000    0.571    1.000
0.05       0.400      1.000    0.571    1.000
0.10       0.444      1.000    0.615    0.833
0.15       0.571      1.000    0.727    0.500
0.30       0.800      1.000    0.889    0.167
0.45       1.000      1.000    1.000    0.000
0.60       1.000      0.750    0.857    0.000
0.70       1.000      0.500    0.667    0.000
0.85       1.000      0.250    0.400    0.000
```

Read this table top to bottom:

As threshold increases, recall decreases and precision increases. You're trading off catching more fraud (lower threshold) against raising fewer false alarms (higher threshold).

This table is what you show a fraud team when they ask "how do we tune the system?" You don't pick a threshold. You show them the tradeoffs and let the business priority drive the decision.

---

**Function 3: `find_optimal_threshold()`**

```python
def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, Dict[str, float]]:
```

Takes the full threshold table and returns the threshold where the target metric is highest.

Default is F1 — balanced. But if a client says "we must catch at least 90% of fraud, no matter what" — you call it with `metric='recall'` and it finds the lowest threshold that maximises recall instead.

```python
best_threshold = float(df[metric].idxmax())
best_metrics   = df.loc[best_threshold].to_dict()
```

Two lines. Find the index (threshold value) where the metric column is maximum. Pull that entire row as a dictionary. Return both.

---

### The Data Pipeline

Before the model sees data, it goes through `data_loader.py`:

```python
X_train, X_test, y_train, y_test = load_and_prepare_data(
    data_path='data/raw/creditcard.csv',
    test_size=0.2,
    random_state=42
)
```

Three things happen inside:

**1. Drop `Time`**
The `Time` column is seconds elapsed since the first transaction in the dataset. It's a recording artifact — not a property of the transaction itself. A model that learns "fraud happens more at certain times in this recording" won't generalise to real data. Drop it.

**2. Scale `Amount`**
The dataset has 28 PCA-transformed features (V1–V28) that are already scaled to roughly -5 to 5. But `Amount` ranges from 0 to 25,000+. If you feed unscaled data to a model, the large `Amount` values distort the training.

```python
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])
```

StandardScaler transforms `Amount` to mean=0, standard deviation=1. Now everything is on the same scale.

**3. Stratified split**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # ← this line
)
```

Without `stratify=y`, the random split might put most of the 492 fraud cases in training and almost none in test — or vice versa. `stratify=y` guarantees the 0.17% fraud ratio is preserved in both splits.

The result:
```
X_train shape: (227845, 29)
X_test shape:  (56962, 29)
Train fraud %: 0.173
Test fraud %:  0.172
```

0.17% in both. Confirmed.

---

### One Critical Order

Scale after split, not before.

If you StandardScaler the full dataset before splitting, the scaler learns the mean and standard deviation from test set data. Information from your test set leaks into the training process. Your model has technically "seen" the test set during preprocessing.

This is called data leakage. It makes your evaluation results look better than they'll be in production. Always split first, then scale using only the training set's statistics.

---

### Coming Up

In Part 3, I'll show the three models — Logistic Regression, SMOTE + Random Forest, and XGBoost — and the final comparison table. You'll see exactly why each model improved and which one wins.

Part 3 also has the final report output — one command, all three models compared.

GitHub: [link]
Part 1: [link]
Part 3: [link]

---

*Part of my build-in-public series: IntelligenceOS — a 12-project AI platform built in 12 months. Real code, real results, shipped publicly.*
