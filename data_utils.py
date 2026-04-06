from __future__ import annotations

import io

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


def inject_random_outlier(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    x_new = float(rng.uniform(-7.5, 7.5))
    y_new = float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 28.0) + TRUE_INTERCEPT)

    X_aug = np.append(X, x_new)
    y_aug = np.append(y, y_new)
    return X_aug, y_aug, (x_new, y_new)


def parse_uploaded_csv(file_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    raw = io.StringIO(file_bytes.decode("utf-8"))
    data = np.genfromtxt(raw, delimiter=",", names=True)

    if data.dtype.names is None or len(data.dtype.names) < 2:
        raw.seek(0)
        matrix = np.genfromtxt(raw, delimiter=",")
        if matrix.ndim != 2 or matrix.shape[1] < 2:
            raise ValueError("CSV must contain at least two numeric columns.")
        return matrix[:, 0].astype(float), matrix[:, 1].astype(float)

    columns = list(data.dtype.names)
    X = np.asarray(data[columns[0]], dtype=float)
    y = np.asarray(data[columns[1]], dtype=float)
    return X, y
