"""
IOS Risk — Evaluation Harness
Data loader module. Handles loading, cleaning, scaling, and splitting the credit card fraud dataset.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def load_and_prepare_data(
    data_path: str = 'data/raw/creditcard.csv',
    test_size: float = 0.2,
    random_state: int = 42,
    scale_amount: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(data_path)
    df = df.drop(columns=['Time'])

    if scale_amount:
        scaler = StandardScaler()
        df['Amount'] = scaler.fit_transform(df[['Amount']])

    X = df.drop(columns=['Class']).values
    y = df['Class'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
