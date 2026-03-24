"""
IOS Risk — Evaluation Harness
XGBoost training script.
"""
import numpy as np
from xgboost import XGBClassifier
from ios_eval.data_loader import load_and_prepare_data
from ios_eval.metrics import compute_core_metrics, find_optimal_threshold


def run_xgboost_eval():
    print('Loading data...')
    X_train, X_test, y_train, y_test = load_and_prepare_data(
        test_size=0.2,
        random_state=42
    )
    print(f'Train size: {X_train.shape}')

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f'Legit: {neg}, Fraud: {pos}, scale_pos_weight: {scale_pos_weight:.1f}')

    print('Training XGBoost...')
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='aucpr',
        verbosity=0
    )
    model.fit(X_train, y_train)
    print('Training complete.')

    print('Evaluating...')
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = compute_core_metrics(y_true=y_test, y_pred=y_pred, y_prob=y_prob)
    best_threshold, best_metrics = find_optimal_threshold(y_test, y_prob)

    print('\n--- Results at default threshold (0.5) ---')
    for k, v in metrics.items():
        print(f'  {k}: {v}')

    print(f'\n--- Best threshold: {best_threshold} ---')
    for k, v in best_metrics.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    run_xgboost_eval()
