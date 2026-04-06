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


def generate_dataset(
    dataset_name: str,
    n: int,
    noise: float,
    add_outliers: bool,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset_name == "Clean Linear":
        return generate_data(n=n, noise=0.0, outliers=False, seed=seed)
    if dataset_name == "Noisy":
        return generate_data(n=n, noise=max(noise, 1.2), outliers=False, seed=seed)
    if dataset_name == "Heavy Outliers":
        return generate_data(n=n, noise=max(noise, 1.0), outliers=True, seed=seed)

    return generate_data(n=n, noise=noise, outliers=add_outliers, seed=seed)
