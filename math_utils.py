from __future__ import annotations

import numpy as np


def predict(X: np.ndarray, m: float, b: float) -> np.ndarray:
    return m * X + b


def mean_squared_error(X: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    y_pred = predict(X, m, b)
    return float(np.mean((y_pred - y) ** 2))
