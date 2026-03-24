"""
IOS Risk — Evaluation Harness
SMOTE + Random Forest training script.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from ios_eval.data_loader import load_and_prepare_data
from ios_eval.metrics import compute_core_metrics, find_optimal_threshold


def run_smote_rf_eval():
    print('Loading data...')
    X_train, X_test, y_train, y_test = load_and_prepare_data(
        test_size=0.2,
        random_state=42
    )
    print(f'Train size before SMOTE: {X_train.shape}')
    print(f'Train fraud count before SMOTE: {y_train.sum()}')

    print('Applying SMOTE...')
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    print(f'Train size after SMOTE: {X_train_balanced.shape}')
    print(f'Train fraud count after SMOTE: {y_train_balanced.sum()}')

    print('Training Random Forest...')
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_balanced, y_train_balanced)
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
    run_smote_rf_eval()
