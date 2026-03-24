"""
IOS Risk — Evaluation Harness
Baseline model training and evaluation script.
"""
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from ios_eval.data_loader import load_and_prepare_data
from ios_eval.metrics import compute_core_metrics, find_optimal_threshold


def log_run(config: dict, metrics: dict, best_threshold: float, best_metrics: dict):
    """Save run results to a JSON file in results/ folder."""
    Path('results').mkdir(exist_ok=True)
    run = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'metrics_at_default_threshold': metrics,
        'best_threshold': best_threshold,
        'metrics_at_best_threshold': best_metrics,
    }
    filename = f"results/{config['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w') as f:
        json.dump(run, f, indent=2)
    print(f'\nRun saved to {filename}')


def run_baseline_eval():
    config = {
        'name': 'baseline-logistic-regression',
        'model': 'LogisticRegression',
        'test_size': 0.2,
        'random_state': 42,
        'class_weight': 'balanced',
        'max_iter': 1000
    }

    print('Loading data...')
    X_train, X_test, y_train, y_test = load_and_prepare_data(
        test_size=config['test_size'],
        random_state=config['random_state']
    )
    print(f'Train size: {X_train.shape}, Test size: {X_test.shape}')

    print('Training model...')
    model = LogisticRegression(
        class_weight=config['class_weight'],
        max_iter=config['max_iter'],
        random_state=config['random_state']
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

    log_run(config, metrics, best_threshold, best_metrics)


if __name__ == '__main__':
    run_baseline_eval()
