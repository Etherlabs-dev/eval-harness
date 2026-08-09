from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ios_eval.data_loader import PCA_COLUMNS


@pytest.fixture
def fraud_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 150
    frame = pd.DataFrame({"Time": np.arange(rows, dtype=float)})
    for column in PCA_COLUMNS:
        frame[column] = rng.normal(size=rows)
    frame["Amount"] = rng.lognormal(mean=3.0, sigma=1.0, size=rows)
    labels = np.zeros(rows, dtype=int)
    labels[rng.choice(rows, size=30, replace=False)] = 1
    frame["Class"] = labels
    return frame
