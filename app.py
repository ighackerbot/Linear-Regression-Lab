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

with tabs[3]:
    st.subheader("Gradient Descent Animation")
    st.write("Gradient descent follows the slope of the loss surface downhill. At each iteration it computes partial derivatives, then nudges the slope and intercept in the opposite direction of the gradient.")
    st.info("💡 What to observe: a stable learning rate produces smooth steps toward the star, while a larger rate can zig-zag or overshoot even on a convex loss surface.")
    st.latex(r"m \leftarrow m - \alpha \frac{\partial J}{\partial m}, \quad b \leftarrow b - \alpha \frac{\partial J}{\partial b}")
    max_iterations = st.slider("Max iterations", min_value=10, max_value=500, value=120, step=10, key="gd_max_iterations")
    run_gd = st.button("Run Gradient Descent", type="primary")

    if run_gd:
        progress = st.progress(0, text="Running gradient descent...")
        history = gradient_descent(
            X=X,
            y=y,
            initial_m=st.session_state.current_m,
            initial_b=st.session_state.current_b,
            learning_rate=learning_rate,
            max_iterations=max_iterations,
        )
        for idx in range(max(len(history), 1)):
            progress.progress(int(((idx + 1) / max(len(history), 1)) * 100), text=f"Computed step {idx + 1} of {max(len(history), 1)}")
        progress.empty()
        st.session_state.gd_history = history
        st.session_state.iteration_count = len(history)
        if history:
            st.session_state.current_m = history[-1].m
            st.session_state.current_b = history[-1].b

    gd_history = st.session_state.gd_history
    gd_col, chart_col = st.columns([1.2, 1.8])
    gd_table = [
        {
            "Iteration": step.iteration,
            "m": round(step.m, 5),
            "b": round(step.b, 5),
            "MSE": round(step.mse, 6),
            "∂J/∂m": round(step.grad_m, 6),
            "∂J/∂b": round(step.grad_b, 6),
        }
        for step in gd_history
    ]
    gd_col.dataframe(gd_table, use_container_width=True, height=380)
    gd_col.metric("Iterations stored", st.session_state.iteration_count)

    if gd_history:
        if animate_gd:
            gd_fig = create_gd_animation_plot(M, B, Z, gd_history, surface_min_m, surface_min_b)
        else:
            gd_fig = create_loss_contour_plot(
                M,
                B,
                Z,
                gd_history[-1].m,
                gd_history[-1].b,
                surface_min_m,
                surface_min_b,
                gd_history=gd_history,
                show_arrows=True,
            )
        chart_col.plotly_chart(gd_fig, use_container_width=True)
        arrow_fig = create_loss_contour_plot(
            M,
            B,
            Z,
            gd_history[-1].m,
            gd_history[-1].b,
            surface_min_m,
            surface_min_b,
            gd_history=gd_history,
            show_arrows=True,
        )
        chart_col.plotly_chart(arrow_fig, use_container_width=True)
        loss_curve = create_loss_vs_iteration_plot({"run": gd_history})
        chart_col.plotly_chart(loss_curve, use_container_width=True)
    else:
        chart_col.info("Run gradient descent to populate the animated path, arrows, and loss trace.")

with tabs[4]:
    st.subheader("Learning Rate Experiments")
    st.write("The same dataset can feel easy or impossible depending on the step size. Tiny rates are safe but slow, good rates converge quickly, and overly large rates can bounce or blow up.")
    st.info("💡 What to observe: compare the shape of each loss curve, not just the endpoint. Convergence speed, oscillation, and divergence all reveal how step size interacts with the same bowl-shaped loss.")
    st.latex(r"\alpha \text{ controls step size, so large updates can overshoot the minimum.}")

    experiment_rates = {
        "very small": max(learning_rate * 0.1, 1e-4),
        "small": max(learning_rate * 0.5, 1e-4),
        "optimal": learning_rate,
        "too large": min(learning_rate * 8.0, 1.0),
    }
    histories = {
        label: gradient_descent(
            X=X,
            y=y,
            initial_m=st.session_state.current_m,
            initial_b=st.session_state.current_b,
            learning_rate=rate,
            max_iterations=80,
        )
        for label, rate in experiment_rates.items()
    }

    exp_fig = create_loss_vs_iteration_plot(histories)
    st.plotly_chart(exp_fig, use_container_width=True)

    comparison_rows = []
    for label, rate in experiment_rates.items():
        history = histories[label]
        final_mse = history[-1].mse if history else float("nan")
        comparison_rows.append(
            {
                "Rate label": label,
                "α": f"{rate:.5f}",
                "Final MSE": f"{final_mse:.6f}" if np.isfinite(final_mse) else "inf",
                "Behavior": status_from_history(label, history),
            }
        )
    st.dataframe(comparison_rows, use_container_width=True)
    st.caption("Blue indicates too slow, green is healthy convergence, orange suggests unstable oscillation, and red marks divergence.")

with tabs[5]:
    st.subheader("Noise & Robustness")
    st.write("Ordinary least squares tries to reduce the average squared error, so a single extreme point can pull the fitted line much more than several moderate errors. This is one reason MSE-based regression is sensitive to outliers.")
    st.info("💡 What to observe: compare the fitted slopes before and after injection; one extreme point can visibly rotate or shift the line because its squared penalty dominates the objective.")
    st.latex(r"\text{Outliers are amplified because } (10)^2 = 100 \text{ is far larger than } (2)^2 = 4.")

    clean_X, clean_y = generate_data(n=num_points, noise=0.0, outliers=False, seed=seed_base)
    noisy_X, noisy_y = generate_data(n=num_points, noise=noise_level, outliers=add_outliers, seed=seed_base + 7)
    robustness_signature = (num_points, round(noise_level, 3), add_outliers)

    if (
        st.session_state.robust_X is None
        or st.session_state.robust_y is None
        or st.session_state.robust_signature != robustness_signature
    ):
        st.session_state.robust_X = noisy_X
        st.session_state.robust_y = noisy_y
        st.session_state.robust_before_mse = mean_squared_error(
            noisy_X, noisy_y, *ols_fit(noisy_X, noisy_y)
        )
        st.session_state.robust_after_mse = st.session_state.robust_before_mse
        st.session_state.robust_signature = robustness_signature
        st.session_state.outlier_list = []

    if st.button("Reset robustness scenario"):
        st.session_state.robust_X = noisy_X
        st.session_state.robust_y = noisy_y
        st.session_state.outlier_list = []
        base_fit = ols_fit(noisy_X, noisy_y)
        base_mse = mean_squared_error(noisy_X, noisy_y, *base_fit)
        st.session_state.robust_before_mse = base_mse
        st.session_state.robust_after_mse = base_mse
        st.session_state.robust_signature = robustness_signature

    if st.button("Inject Outlier"):
        before_fit = ols_fit(st.session_state.robust_X, st.session_state.robust_y)
        st.session_state.robust_before_mse = mean_squared_error(
            st.session_state.robust_X, st.session_state.robust_y, *before_fit
        )
        injected_seed = 99 + len(st.session_state.outlier_list)
        X_aug, y_aug, point = inject_random_outlier(
            st.session_state.robust_X, st.session_state.robust_y, seed=injected_seed
        )
        st.session_state.robust_X = X_aug
        st.session_state.robust_y = y_aug
        st.session_state.outlier_list.append(point)
        after_fit = ols_fit(X_aug, y_aug)
        st.session_state.robust_after_mse = mean_squared_error(X_aug, y_aug, *after_fit)

    clean_fit = ols_fit(clean_X, clean_y)
    robust_fit = ols_fit(st.session_state.robust_X, st.session_state.robust_y)
    robustness_fig = create_noise_comparison_plot(
        clean_X,
        clean_y,
        st.session_state.robust_X,
        st.session_state.robust_y,
        clean_fit,
        robust_fit,
    )
    st.plotly_chart(robustness_fig, use_container_width=True)

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("MSE before outlier", f"{st.session_state.robust_before_mse:.4f}")
    metric_b.metric("MSE after outlier", f"{st.session_state.robust_after_mse:.4f}")
    metric_c.metric("Injected outliers", len(st.session_state.outlier_list))
    if st.session_state.outlier_list:
        last_x, last_y = st.session_state.outlier_list[-1]
        st.caption(f"Latest injected point: x = {last_x:.2f}, y = {last_y:.2f}")
