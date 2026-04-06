from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GDStep:
    iteration: int
    m: float
    b: float
    mse: float
    grad_m: float
    grad_b: float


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


def ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_mean = float(np.mean(X))
    y_mean = float(np.mean(y))
    numerator = float(np.sum((X - x_mean) * (y - y_mean)))
    denominator = float(np.sum((X - x_mean) ** 2))

    if np.isclose(denominator, 0.0):
        return 0.0, y_mean

    m = numerator / denominator
    b = y_mean - (m * x_mean)
    return m, b


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    initial_m: float,
    initial_b: float,
    learning_rate: float,
    max_iterations: int,
) -> list[GDStep]:
    m = float(initial_m)
    b = float(initial_b)
    history: list[GDStep] = []

    for iteration in range(max_iterations):
        grad_m, grad_b = compute_gradients(X, y, m, b)
        mse = mean_squared_error(X, y, m, b)
        history.append(
            GDStep(
                iteration=iteration,
                m=m,
                b=b,
                mse=mse,
                grad_m=grad_m,
                grad_b=grad_b,
            )
        )

        m -= learning_rate * grad_m
        b -= learning_rate * grad_b

        if not np.isfinite(m) or not np.isfinite(b):
            break

    return history


def classify_learning_rate(history: list[GDStep]) -> str:
    if not history:
        return "No run"

    losses = np.array([step.mse for step in history], dtype=float)
    if np.any(~np.isfinite(losses)) or np.max(losses) > 1e8:
        return "Diverged"

    if losses[-1] < losses[0] * 0.05 or np.all(np.diff(losses[-5:]) <= 1e-6):
        return "Converged"

    trailing = losses[-min(8, len(losses)) :]
    if trailing.size >= 4 and np.std(trailing) > 0.1 * max(np.mean(trailing), 1e-9):
        return "Oscillating"

    return "Too Slow"


def build_loss_grid(
    X: np.ndarray,
    y: np.ndarray,
    m_range: tuple[float, float] = (-5.0, 5.0),
    b_range: tuple[float, float] = (-10.0, 10.0),
    resolution: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_values = np.linspace(m_range[0], m_range[1], resolution)
    b_values = np.linspace(b_range[0], b_range[1], resolution)
    M, B = np.meshgrid(m_values, b_values)
    Z = np.zeros_like(M, dtype=float)

    for i in range(B.shape[0]):
        for j in range(M.shape[1]):
            Z[i, j] = mean_squared_error(X, y, float(M[i, j]), float(B[i, j]))

    return M, B, Z
