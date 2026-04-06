from __future__ import annotations

import numpy as np


TRUE_SLOPE = 2.5
TRUE_INTERCEPT = 1.0


def generate_data(
    n: int,
    noise: float,
    outliers: bool,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.linspace(-5, 5, n)
    y = TRUE_SLOPE * X + TRUE_INTERCEPT + rng.normal(0, noise, n)

    if outliers and n >= 3:
        outlier_indices = rng.choice(n, size=3, replace=False)
        y[outlier_indices] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(10.0, 18.0, size=3)

    return X, y
