from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from math_utils import GDStep, mean_squared_error, predict


PLOT_THEME = {
    "paper_bgcolor": "#0E1117",
    "plot_bgcolor": "#111827",
    "font_color": "#E5E7EB",
    "grid_color": "rgba(148, 163, 184, 0.18)",
}


def _base_layout(title: str = "") -> dict:
    return {
        "title": title,
        "paper_bgcolor": PLOT_THEME["paper_bgcolor"],
        "plot_bgcolor": PLOT_THEME["plot_bgcolor"],
        "font": {"color": PLOT_THEME["font_color"]},
        "margin": {"l": 40, "r": 20, "t": 55, "b": 40},
        "legend": {"bgcolor": "rgba(0,0,0,0)"},
    }


def create_fit_plot(
    X: np.ndarray,
    y: np.ndarray,
    current_m: float,
    current_b: float,
    ols_m: float,
    ols_b: float,
    show_residuals: bool = False,
) -> go.Figure:
    line_x = np.linspace(np.min(X), np.max(X), 100)
    y_current = predict(X, current_m, current_b)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=X,
            y=y,
            mode="markers",
            name="Data",
            marker={"color": "#60A5FA", "size": 9, "line": {"width": 1, "color": "#DBEAFE"}},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=predict(line_x, current_m, current_b),
            mode="lines",
            name="Current line",
            line={"color": "#F59E0B", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=predict(line_x, ols_m, ols_b),
            mode="lines",
            name="OLS best fit",
            line={"color": "#34D399", "width": 3, "dash": "dash"},
        )
    )

    if show_residuals:
        for xi, yi, ypi in zip(X, y, y_current):
            fig.add_trace(
                go.Scatter(
                    x=[xi, xi],
                    y=[yi, ypi],
                    mode="lines",
                    line={"color": "rgba(248, 113, 113, 0.65)", "width": 2},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    fig.update_layout(**_base_layout("Interactive Fit"))
    fig.update_xaxes(title="x", gridcolor=PLOT_THEME["grid_color"])
    fig.update_yaxes(title="y", gridcolor=PLOT_THEME["grid_color"])
    fig.add_annotation(
        x=0.02,
        y=0.96,
        xref="paper",
        yref="paper",
        text=f"y^ = {current_m:.2f}x + {current_b:.2f}",
        showarrow=False,
        bgcolor="rgba(15, 23, 42, 0.85)",
        bordercolor="#F59E0B",
        font={"size": 15},
    )
    return fig


def create_error_plot(X: np.ndarray, y: np.ndarray, m: float, b: float) -> go.Figure:
    y_pred = predict(X, m, b)
    residuals = y_pred - y
    squared_errors = residuals**2
    max_abs = max(float(np.max(np.abs(residuals))), 1e-9)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=X,
            y=y,
            mode="markers",
            name="Observed",
            marker={"color": "#93C5FD", "size": 9},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=X,
            y=y_pred,
            mode="markers",
            name="Predicted",
            marker={"color": "#F59E0B", "size": 8, "symbol": "diamond"},
        )
    )

    for xi, yi, ypi, residual, sq_err in zip(X, y, y_pred, residuals, squared_errors):
        ratio = min(abs(float(residual)) / max_abs, 1.0)
        line_color = f"rgba({int(255 * ratio)}, {int(200 * (1 - ratio))}, 90, 0.95)"
        fig.add_trace(
            go.Scatter(
                x=[xi, xi],
                y=[yi, ypi],
                mode="lines",
                line={"color": line_color, "width": 2},
                showlegend=False,
                hovertemplate=f"Residual: {residual:.3f}<extra></extra>",
            )
        )

        width = 0.18
        fig.add_shape(
            type="rect",
            x0=xi - width,
            x1=xi + width,
            y0=min(yi, ypi),
            y1=max(yi, ypi),
            fillcolor="rgba(239, 68, 68, 0.18)",
            line={"width": 0},
        )
        fig.add_annotation(
            x=xi,
            y=max(yi, ypi),
            text=f"{sq_err:.2f}",
            showarrow=False,
            yshift=12,
            font={"size": 10, "color": "#FCA5A5"},
        )

    fig.update_layout(**_base_layout("Residuals and Squared Errors"))
    fig.update_xaxes(title="x", gridcolor=PLOT_THEME["grid_color"])
    fig.update_yaxes(title="y", gridcolor=PLOT_THEME["grid_color"])
    return fig


def create_loss_surface_plot(
    M: np.ndarray,
    B: np.ndarray,
    Z: np.ndarray,
    current_m: float,
    current_b: float,
    current_loss: float,
    min_m: float,
    min_b: float,
    min_loss: float,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=M,
            y=B,
            z=Z,
            colorscale="Viridis",
            opacity=0.9,
            colorbar={"title": "Loss"},
            showscale=True,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[current_m],
            y=[current_b],
            z=[current_loss],
            mode="markers",
            name="Current",
            marker={"size": 6, "color": "#EF4444"},
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[min_m],
            y=[min_b],
            z=[min_loss],
            mode="markers+text",
            name="Global minimum",
            marker={"size": 7, "color": "#F8FAFC", "symbol": "diamond"},
            text=["★"],
            textposition="top center",
        )
    )
    fig.update_layout(
        **_base_layout("Loss Surface"),
        scene={
            "xaxis_title": "Slope (m)",
            "yaxis_title": "Intercept (b)",
            "zaxis_title": "J(m, b)",
            "bgcolor": PLOT_THEME["plot_bgcolor"],
            "xaxis": {"gridcolor": PLOT_THEME["grid_color"]},
            "yaxis": {"gridcolor": PLOT_THEME["grid_color"]},
            "zaxis": {"gridcolor": PLOT_THEME["grid_color"]},
        },
    )
    return fig


def create_loss_contour_plot(
    M: np.ndarray,
    B: np.ndarray,
    Z: np.ndarray,
    current_m: float,
    current_b: float,
    min_m: float,
    min_b: float,
    gd_history: list[GDStep] | None = None,
    show_arrows: bool = False,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=M[0],
            y=B[:, 0],
            z=Z,
            colorscale="Viridis",
            contours={"showlabels": True},
            colorbar={"title": "Loss"},
            name="Loss contours",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_m],
            y=[current_b],
            mode="markers",
            name="Current",
            marker={"size": 10, "color": "#EF4444"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[min_m],
            y=[min_b],
            mode="markers+text",
            name="Global minimum",
            marker={"size": 12, "color": "#F8FAFC", "symbol": "star"},
            text=["★"],
            textposition="top center",
        )
    )

    if gd_history:
        path_m = [step.m for step in gd_history]
        path_b = [step.b for step in gd_history]
        fig.add_trace(
            go.Scatter(
                x=path_m,
                y=path_b,
                mode="lines+markers",
                name="GD path",
                line={"color": "#F59E0B", "width": 3},
                marker={"size": 6},
            )
        )

        if show_arrows and len(gd_history) > 1:
            for start, end in zip(gd_history[:-1], gd_history[1:]):
                fig.add_annotation(
                    x=end.m,
                    y=end.b,
                    ax=start.m,
                    ay=start.b,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.1,
                    arrowwidth=1.5,
                    arrowcolor="#FDBA74",
                )

    fig.update_layout(**_base_layout("Loss Contours"))
    fig.update_xaxes(title="Slope (m)", gridcolor=PLOT_THEME["grid_color"])
    fig.update_yaxes(title="Intercept (b)", gridcolor=PLOT_THEME["grid_color"])
    return fig


def create_gd_animation_plot(
    M: np.ndarray,
    B: np.ndarray,
    Z: np.ndarray,
    history: list[GDStep],
    min_m: float,
    min_b: float,
) -> go.Figure:
    if not history:
        return create_loss_contour_plot(M, B, Z, 0.0, 0.0, min_m, min_b)

    path_m = [step.m for step in history]
    path_b = [step.b for step in history]
    frames = []
    for idx in range(1, len(history) + 1):
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=path_m[:idx],
                        y=path_b[:idx],
                        mode="lines+markers",
                        line={"color": "#F59E0B", "width": 3},
                        marker={"size": 7, "color": "#F97316"},
                        name="GD path",
                    )
                ],
                name=f"step_{idx}",
            )
        )

    fig = go.Figure(
        data=[
            go.Contour(
                x=M[0],
                y=B[:, 0],
                z=Z,
                colorscale="Viridis",
                contours={"showlabels": True},
                colorbar={"title": "Loss"},
            ),
            go.Scatter(
                x=[min_m],
                y=[min_b],
                mode="markers+text",
                name="Global minimum",
                marker={"size": 12, "color": "#F8FAFC", "symbol": "star"},
                text=["★"],
                textposition="top center",
            ),
            go.Scatter(
                x=[path_m[0]],
                y=[path_b[0]],
                mode="lines+markers",
                line={"color": "#F59E0B", "width": 3},
                marker={"size": 7, "color": "#F97316"},
                name="GD path",
            ),
        ],
        frames=frames,
    )
    fig.update_layout(
        **_base_layout("Gradient Descent Animation"),
        xaxis={"title": "Slope (m)", "gridcolor": PLOT_THEME["grid_color"]},
        yaxis={"title": "Intercept (b)", "gridcolor": PLOT_THEME["grid_color"]},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 250, "redraw": True}, "fromcurrent": True}],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
    )
    return fig


def create_loss_vs_iteration_plot(histories: dict[str, list[GDStep]]) -> go.Figure:
    color_map = {
        "very small": "#3B82F6",
        "small": "#F59E0B",
        "optimal": "#22C55E",
        "too large": "#EF4444",
        "run": "#F59E0B",
    }
    fig = go.Figure()
    for label, history in histories.items():
        fig.add_trace(
            go.Scatter(
                x=[step.iteration for step in history],
                y=[step.mse for step in history],
                mode="lines",
                name=label,
                line={"width": 3, "color": color_map.get(label, "#F59E0B")},
            )
        )

    fig.update_layout(**_base_layout("Loss vs Iteration"))
    fig.update_xaxes(title="Iteration", gridcolor=PLOT_THEME["grid_color"])
    fig.update_yaxes(title="MSE", gridcolor=PLOT_THEME["grid_color"], type="log")
    return fig


def create_noise_comparison_plot(
    clean_X: np.ndarray,
    clean_y: np.ndarray,
    noisy_X: np.ndarray,
    noisy_y: np.ndarray,
    clean_fit: tuple[float, float],
    noisy_fit: tuple[float, float],
) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Clean Data", "Noisy / Outlier Data"))
    clean_line_x = np.linspace(np.min(clean_X), np.max(clean_X), 100)
    noisy_line_x = np.linspace(np.min(noisy_X), np.max(noisy_X), 100)

    fig.add_trace(
        go.Scatter(x=clean_X, y=clean_y, mode="markers", marker={"color": "#60A5FA"}, name="Clean points"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=clean_line_x,
            y=predict(clean_line_x, clean_fit[0], clean_fit[1]),
            mode="lines",
            line={"color": "#22C55E", "width": 3},
            name="Clean fit",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=noisy_X, y=noisy_y, mode="markers", marker={"color": "#F87171"}, name="Perturbed points"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=noisy_line_x,
            y=predict(noisy_line_x, noisy_fit[0], noisy_fit[1]),
            mode="lines",
            line={"color": "#F59E0B", "width": 3},
            name="Perturbed fit",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(**_base_layout("Robustness Comparison"))
    fig.update_xaxes(gridcolor=PLOT_THEME["grid_color"])
    fig.update_yaxes(gridcolor=PLOT_THEME["grid_color"])
    return fig


def compute_surface_minimum(M: np.ndarray, B: np.ndarray, Z: np.ndarray) -> tuple[float, float, float]:
    idx = np.unravel_index(np.argmin(Z), Z.shape)
    return float(M[idx]), float(B[idx]), float(Z[idx])


def current_loss_for_point(X: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    return mean_squared_error(X, y, m, b)
