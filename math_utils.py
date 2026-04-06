from __future__ import annotations

import numpy as np


def predict(X: np.ndarray, m: float, b: float) -> np.ndarray:
    return m * X + b


def mean_squared_error(X: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    y_pred = predict(X, m, b)
    return float(np.mean((y_pred - y) ** 2))


def compute_residuals(X: np.ndarray, y: np.ndarray, m: float, b: float) -> np.ndarray:
    return predict(X, m, b) - y


def compute_gradients(X: np.ndarray, y: np.ndarray, m: float, b: float) -> tuple[float, float]:
    predictions = predict(X, m, b)
    errors = predictions - y
    n = X.size

    # Derivatives of the average squared loss with respect to slope and intercept.
    grad_m = (2.0 / n) * float(np.sum(errors * X))
    grad_b = (2.0 / n) * float(np.sum(errors))
    return grad_m, grad_b
