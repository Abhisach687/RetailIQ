"""Accessible, theme-aware Plotly charts for RetailIQ's forecasting story."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def palette():
    """Pair chart colors with the active Streamlit theme and keep meanings stable."""
    dark = st.context.theme.type != "light"
    if dark:
        return {
            "bg": "#111a2b",
            "ink": "#e8effa",
            "grid": "#34435b",
            "actual": "#49d2c2",
            "fit": "#69adff",
            "valid": "#b49bff",
            "hold": "#ffb46f",
            "quiet": "#7889a7",
            "up": "#ff9c72",
            "down": "#62c5db",
            "phase_train": "rgba(73,210,194,.045)",
            "phase_valid": "rgba(180,155,255,.075)",
            "phase_hold": "rgba(255,180,111,.075)",
        }
    return {
        "bg": "#ffffff",
        "ink": "#202c43",
        "grid": "#e0e5ed",
        "actual": "#007f76",
        "fit": "#226cb3",
        "valid": "#7046bc",
        "hold": "#ad501d",
        "quiet": "#72809a",
        "up": "#c05231",
        "down": "#147c91",
        "phase_train": "rgba(0,127,118,.035)",
        "phase_valid": "rgba(112,70,188,.055)",
        "phase_hold": "rgba(173,80,29,.055)",
    }


def layout(fig, height, ylabel=""):
    """Apply shared typography, margins, axes and hover styling."""
    colors = palette()
    fig.update_layout(
        template="none",
        height=height,
        margin=dict(l=18, r=28, t=55, b=24),
        paper_bgcolor=colors["bg"],
        plot_bgcolor=colors["bg"],
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=colors["ink"]),
        legend=dict(
            orientation="h",
            y=1.13,
            x=0,
            yanchor="bottom",
            traceorder="normal",
            bgcolor="rgba(0,0,0,0)",
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        hoverlabel=dict(bgcolor=colors["bg"], font_color=colors["ink"], bordercolor=colors["quiet"]),
        hovermode="x unified",
    )
    fig.update_yaxes(title=ylabel, gridcolor=colors["grid"], automargin=True, zeroline=False)
    fig.update_xaxes(showgrid=False, automargin=True)
    return fig


def ranking(frame, metric, label, selected):
    """Rank model errors from best to worst and make the selected model easy to spot."""
    colors = palette()
    rows = frame.sort_values(metric, ascending=True)
    values = rows[metric].astype(float).tolist()
    labels = rows.label.tolist()
    marker_colors = [
        colors["valid"] if model == selected else colors["quiet"]
        for model in rows.model
    ]
    text = [f"{value:.2f}%" if metric == "wape_pct" else f"{value:.4f}" for value in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=marker_colors,
            marker_line=dict(color=colors["bg"], width=1),
            text=text,
            textposition="outside",
            textfont_color=colors["ink"],
            cliponaxis=False,
            hovertemplate="%{y}<br>" + label + ": %{x:.4f}<extra></extra>",
        )
    )
    layout(fig, max(360, 36 * len(rows) + 80), label)
    fig.update_xaxes(
        range=[0, max(values, default=1) * 1.2],
        showgrid=True,
        gridcolor=colors["grid"],
    )
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def _shade_forecast_phases(fig, frame, colors):
    """Lightly tint the three parts of the timeline when all are visible."""
    if "validation" not in frame or "holdout" not in frame:
        return
    dates = pd.to_datetime(frame.dt, errors="coerce")
    start, end = dates.min(), dates.max()
    validation = pd.to_datetime(frame.loc[frame.validation.notna(), "dt"], errors="coerce")
    holdout = pd.to_datetime(frame.loc[frame.holdout.notna(), "dt"], errors="coerce")
    if pd.isna(start) or pd.isna(end) or validation.empty or holdout.empty:
        return

    validation_start = validation.min()
    holdout_start = holdout.min()
    if start < validation_start:
        fig.add_vrect(
            x0=start,
            x1=validation_start,
            fillcolor=colors["phase_train"],
            line_width=0,
            layer="below",
        )
    if validation_start < holdout_start:
        fig.add_vrect(
            x0=validation_start,
            x1=holdout_start,
            fillcolor=colors["phase_valid"],
            line_width=0,
            layer="below",
        )
    fig.add_vrect(
        x0=holdout_start,
        x1=end + pd.Timedelta(days=1),
        fillcolor=colors["phase_hold"],
        line_width=0,
        layer="below",
    )


def trend(frame, long=False):
    """Overlay actuals and each prediction phase on one date axis."""
    colors = palette()
    fig = go.Figure()

    # TimesFM's saved low/high estimates form a visual range around its point forecast.
    if {"timesfm3_q10", "timesfm3_q90"}.issubset(frame.columns):
        fig.add_scatter(
            x=frame.dt,
            y=frame.timesfm3_q90,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=frame.dt,
            y=frame.timesfm3_q10,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(149,126,224,.2)",
            name="TimesFM 10th-90th percentile",
            hoverinfo="skip",
        )

    if long:
        _shade_forecast_phases(fig, frame, colors)

    series = [
        ("actual", "Actual sales", "actual", "solid", "circle"),
        ("fitted", "Training fit (in-sample)", "fit", "dot", "cross"),
        ("validation", "Rolling validation forecast", "valid", "dash", "diamond"),
        ("holdout", "Held-out evaluation forecast", "hold", "dashdot", "square"),
        ("prediction", "Forecast", "valid", "dash", "diamond"),
    ]
    for column, label, color, dash, symbol in series:
        if column not in frame or frame[column].isna().all():
            continue
        is_long_actual = long and column in {"actual", "fitted"} and len(frame) > 60
        fig.add_scatter(
            x=frame.dt,
            y=frame[column],
            name=label,
            connectgaps=False,
            mode="lines" if is_long_actual else "lines+markers",
            line=dict(color=colors[color], width=2.6 if column == "actual" else 2.2, dash=dash),
            marker=dict(size=5 if len(frame) > 50 else 7, symbol=symbol),
            hovertemplate=label + " · %{y:.3f} normalized sales<extra></extra>",
        )

    layout(fig, 440 if long else 330, "Normalized sales")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        type="date",
        tickformat="%b %d" if len(frame) < 50 else "%b '%y",
        nticks=8,
    )
    if long:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.09))
    fig.update_yaxes(rangemode="tozero")
    return fig


def bars(x, y, label, signed=False):
    """Show category comparisons or signed forecast misses with clear directions."""
    colors = palette()
    values = list(y)
    if signed:
        marker_colors = [colors["up"] if value >= 0 else colors["down"] for value in values]
    else:
        chart_colors = [colors["valid"], colors["actual"], colors["hold"], colors["fit"]]
        marker_colors = [chart_colors[index % len(chart_colors)] for index in range(len(values))]
    fig = go.Figure(
        go.Bar(
            x=x,
            y=values,
            marker_color=marker_colors,
            marker_line=dict(color=colors["bg"], width=1),
            hovertemplate="%{x}<br>" + label + " · %{y:.3f}<extra></extra>",
        )
    )
    layout(fig, 270, label)
    fig.update_yaxes(
        zeroline=True,
        zerolinecolor=colors["quiet"],
        rangemode="tozero" if not signed else None,
    )
    if signed:
        fig.add_hline(y=0, line_color=colors["quiet"], line_width=1)
    return fig


def horizon(rows):
    """Show how validation error changes as the forecast looks further ahead."""
    colors = palette()
    fig = go.Figure(
        go.Scatter(
            x=rows.horizon_day,
            y=rows.mae,
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(132,114,235,.16)",
            line=dict(color=colors["valid"], width=3),
            marker=dict(color=colors["actual"], size=9, line=dict(color=colors["bg"], width=1)),
            hovertemplate="Day %{x} · MAE %{y:.4f}<extra></extra>",
        )
    )
    layout(fig, 285, "Validation MAE · lower is better")
    fig.update_xaxes(title="Days after forecast origin", dtick=1)
    fig.update_yaxes(rangemode="tozero")
    return fig


def share(value, label):
    """Show a measured share and its complement without implying cause or impact."""
    colors = palette()
    fig = go.Figure(
        go.Pie(
            labels=[label, "Other observations"],
            values=[value, 100 - value],
            sort=False,
            hole=0.76,
            textinfo="none",
            showlegend=False,
            marker_colors=[colors["hold"], colors["grid"]],
            hovertemplate="%{label} · %{value:.1f}%<extra></extra>",
        )
    )
    layout(fig, 205)
    fig.add_annotation(
        text=f"<b>{value:g}%</b>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=25, color=colors["ink"]),
    )
    return fig
