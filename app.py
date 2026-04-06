from __future__ import annotations

import numpy as np
import streamlit as st

from data_utils import generate_data, generate_dataset, inject_random_outlier, parse_uploaded_csv
from math_utils import build_loss_grid, classify_learning_rate, gradient_descent, mean_squared_error, ols_fit
from plot_utils import (
    compute_surface_minimum,
    create_error_plot,
    create_fit_plot,
    create_gd_animation_plot,
    create_loss_contour_plot,
    create_loss_surface_plot,
    create_loss_vs_iteration_plot,
    create_noise_comparison_plot,
)


st.set_page_config(layout="wide", page_title="Linear Regression Lab")

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top right, rgba(34, 197, 94, 0.12), transparent 28%),
            radial-gradient(circle at top left, rgba(59, 130, 246, 0.14), transparent 25%),
            linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
        color: #e5e7eb;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
    }
    div[data-testid="metric-container"] {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 0.8rem 1rem;
    }
    .callout {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        background: rgba(30, 41, 59, 0.75);
        border-left: 4px solid #22c55e;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "current_m": 1.0,
        "current_b": 0.0,
        "gd_history": [],
        "iteration_count": 0,
        "outlier_list": [],
        "robust_X": None,
        "robust_y": None,
        "robust_before_mse": None,
        "robust_after_mse": None,
        "robust_signature": None,
        "uploaded_signature": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def status_from_history(label: str, history: list) -> str:
    raw = classify_learning_rate(history)
    if label == "very small" and raw in {"Converged", "Too Slow"}:
        return "Converged (slow)"
    if raw == "Too Slow":
        return "Oscillating"
    return raw


init_state()

st.title("Linear Regression Lab")
st.write("Explore how a line learns from data, how squared error shapes the objective, and how optimization converges.")
