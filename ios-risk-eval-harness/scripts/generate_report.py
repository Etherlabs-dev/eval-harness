"""
IOS Risk — Evaluation Harness
Final evaluation report. Runs all models and produces a comparison table.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from ios_eval.data_loader import load_and_prepare_data
from ios_eval.metrics import compute_core_metrics, find_optimal_threshold


def generate_report():
    print('Loading data...')
    X_train, X_test, y_train, y_test = load_and_prepare_data(
        test_size=0.2,
        random_state=42
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos

    print('Data loaded. Training all models...\n')
    results = []

    # --- Model 1: Logistic Regression ---
    print('Training Logistic Regression...')
    lr = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    )
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    best_thresh, best_metrics = find_optimal_threshold(y_test, y_prob)
    results.append({
        'model': 'Logistic Regression',
        'avg_precision': round(best_metrics['avg_precision'], 4),
        'precision':     round(best_metrics['precision'], 4),
        'recall':        round(best_metrics['recall'], 4),
        'f1':            round(best_metrics['f1'], 4),
        'fp':            int(best_metrics['fp']),
        'fn':            int(best_metrics['fn']),
        'best_threshold': best_thresh
    })
    print('  Done.')

    # --- Model 2: SMOTE + Random Forest ---
    print('Training SMOTE + Random Forest...')
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_balanced, y_train_balanced)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    best_thresh, best_metrics = find_optimal_threshold(y_test, y_prob)
    results.append({
        'model': 'SMOTE + Random Forest',
        'avg_precision': round(best_metrics['avg_precision'], 4),
        'precision':     round(best_metrics['precision'], 4),
        'recall':        round(best_metrics['recall'], 4),
        'f1':            round(best_metrics['f1'], 4),
        'fp':            int(best_metrics['fp']),
        'fn':            int(best_metrics['fn']),
        'best_threshold': best_thresh
    })
    print('  Done.')
    
    # --- Model 3: XGBoost ---
    print('Training XGBoost...')
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='aucpr',
        verbosity=0
    )
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    y_prob = xgb.predict_proba(X_test)[:, 1]
    best_thresh, best_metrics = find_optimal_threshold(y_test, y_prob)
    results.append({
        'model': 'XGBoost',
        'avg_precision': round(best_metrics['avg_precision'], 4),
        'precision':     round(best_metrics['precision'], 4),
        'recall':        round(best_metrics['recall'], 4),
        'f1':            round(best_metrics['f1'], 4),
        'fp':            int(best_metrics['fp']),
        'fn':            int(best_metrics['fn']),
        'best_threshold': best_thresh
    })
    print('  Done.\n')

    # --- Final Report ---
    df = pd.DataFrame(results).set_index('model')
    print('=' * 65)
    print('IOS RISK EVAL HARNESS — FINAL MODEL COMPARISON REPORT')
    print('=' * 65)
    print(df.to_string())
    print('=' * 65)
    print(f'\nBest model by avg_precision: {df["avg_precision"].idxmax()}')
    print(f'Best model by f1:            {df["f1"].idxmax()}')
    print(f'Fewest missed fraud (fn):    {df["fn"].idxmin()}')


if __name__ == '__main__':
    generate_report()
