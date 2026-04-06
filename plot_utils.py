from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from math_utils import mean_squared_error, predict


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
