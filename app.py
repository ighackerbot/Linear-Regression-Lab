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

with st.sidebar:
    st.header("Controls")
    dataset_option = st.selectbox(
        "Dataset selector",
        ["Clean Linear", "Noisy", "Heavy Outliers", "Upload CSV"],
    )

    uploaded_file = None
    if dataset_option == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        st.caption("The first two numeric columns are used as x and y.")

    slope = st.slider("Slope (m)", min_value=-5.0, max_value=5.0, value=float(st.session_state.current_m), step=0.1)
    intercept = st.slider("Intercept (b)", min_value=-10.0, max_value=10.0, value=float(st.session_state.current_b), step=0.1)
    log_alpha = st.slider("Learning rate log10(α)", min_value=-4.0, max_value=0.0, value=-2.0, step=0.1)
    learning_rate = float(10 ** log_alpha)
    st.caption(f"Learning rate α = {learning_rate:.5f}")
    noise_level = st.slider("Noise level", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
    num_points = st.slider("Number of data points", min_value=20, max_value=200, value=60, step=5)
    show_residuals = st.toggle("Show Residuals", value=True)
    add_outliers = st.toggle("Add Outliers", value=False)
    animate_gd = st.toggle("Animate GD", value=True)

st.session_state.current_m = slope
st.session_state.current_b = intercept

seed_base = 42

if dataset_option == "Upload CSV":
    if uploaded_file is None:
        st.warning("Upload a CSV to populate the lab. Until then, the app uses a default clean dataset.")
        X, y = generate_data(n=num_points, noise=0.0, outliers=False, seed=seed_base)
    else:
        file_bytes = uploaded_file.getvalue()
        signature = (uploaded_file.name, len(file_bytes))
        try:
            X, y = parse_uploaded_csv(file_bytes)
            if st.session_state.uploaded_signature != signature:
                st.session_state.gd_history = []
                st.session_state.outlier_list = []
                st.session_state.uploaded_signature = signature
        except ValueError as exc:
            st.error(str(exc))
            X, y = generate_data(n=num_points, noise=0.0, outliers=False, seed=seed_base)
else:
    X, y = generate_dataset(
        dataset_name=dataset_option,
        n=num_points,
        noise=noise_level,
        add_outliers=add_outliers,
        seed=seed_base,
    )

ols_m, ols_b = ols_fit(X, y)
current_mse = mean_squared_error(X, y, st.session_state.current_m, st.session_state.current_b)
M, B, Z = build_loss_grid(X, y)
surface_min_m, surface_min_b, surface_min_loss = compute_surface_minimum(M, B, Z)

tabs = st.tabs(
    [
        "📊 Data & Line Fit",
        "📉 Error Visualization",
        "🗺️ Loss Landscape",
        "🚀 Gradient Descent Animation",
        "⚡ Learning Rate Experiments",
        "🔊 Noise & Robustness",
    ]
)

with tabs[0]:
    st.subheader("Data & Line Fit")
    st.write("The scatter plot shows the observed data, while the line from the sidebar gives your current hypothesis. The dashed line is the closed-form OLS solution, which minimizes mean squared error for this dataset.")
    st.markdown('<div class="callout"><strong>What to observe:</strong> Drag the slope and intercept sliders and watch how the current line rotates and shifts, then compare it to the best-fit line to see how close your guess is.</div>', unsafe_allow_html=True)
    st.info("💡 What to observe: matching the general tilt of the cloud helps quickly, but the intercept decides whether the whole line sits above or below the center of the data.")
    st.latex(r"\hat{y} = mx + b")
    fit_fig = create_fit_plot(
        X,
        y,
        st.session_state.current_m,
        st.session_state.current_b,
        ols_m,
        ols_b,
        show_residuals=show_residuals,
    )
    st.plotly_chart(fit_fig, use_container_width=True)
    eq_col, opt_col = st.columns(2)
    eq_col.metric("Current equation", f"y = {st.session_state.current_m:.2f}x + {st.session_state.current_b:.2f}")
    opt_col.metric("OLS best fit", f"y = {ols_m:.2f}x + {ols_b:.2f}")

with tabs[1]:
    st.subheader("Error Visualization")
    st.write("Residuals measure the vertical gap between what the line predicts and what the data actually says. Squaring those gaps makes all errors positive and heavily penalizes large misses.")
    st.info("💡 What to observe: the biggest red segments dominate the loss, and their squared-error rectangles grow much faster than the raw residual length.")
    st.latex(r"J(m,b) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2")
    metric_col, detail_col = st.columns([1, 2])
    metric_col.metric("MSE", f"{current_mse:.4f}")
    detail_col.write("Squaring matters because a residual of 4 contributes sixteen times as much loss as a residual of 1, so outliers and bad fits become very influential.")
    error_fig = create_error_plot(X, y, st.session_state.current_m, st.session_state.current_b)
    st.plotly_chart(error_fig, use_container_width=True)

with tabs[2]:
    st.subheader("Loss Landscape")
    st.write("Each point in parameter space corresponds to one line, and its height is the MSE for that line. Because linear regression with MSE is convex, the surface forms a smooth bowl with one global minimum.")
    st.info("💡 What to observe: move the sliders and track the red point across both views; every move uphill increases loss, while the star marks the unique lowest region.")
    st.latex(r"J(m,b) = \frac{1}{n}\sum_{i=1}^{n}(mx_i + b - y_i)^2")
    left_col, right_col = st.columns(2)
    surface_fig = create_loss_surface_plot(
        M,
        B,
        Z,
        st.session_state.current_m,
        st.session_state.current_b,
        current_mse,
        surface_min_m,
        surface_min_b,
        surface_min_loss,
    )
    contour_fig = create_loss_contour_plot(
        M,
        B,
        Z,
        st.session_state.current_m,
        st.session_state.current_b,
        surface_min_m,
        surface_min_b,
    )
    left_col.plotly_chart(surface_fig, use_container_width=True)
    right_col.plotly_chart(contour_fig, use_container_width=True)
