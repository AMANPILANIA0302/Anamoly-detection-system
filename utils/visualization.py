"""Plotly charts for the UI and a matplotlib-based heatmap overlay (same 'jet' colormap as the notebook)."""
from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import config as C

RED, GREEN, BLUE, GREY = "#e5484d", "#30a46c", "#3e63dd", "#8b8d98"


def gauge(prob, thr):
    col = RED if prob >= thr else GREEN
    fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Video anomaly score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": col}, "threshold": {"line": {"color": "black", "width": 3}, "value": thr * 100},
               "steps": [{"range": [0, thr * 100], "color": "rgba(48,164,108,.15)"}, {"range": [thr * 100, 100], "color": "rgba(229,72,77,.15)"}]}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def prob_bars(items, title, color=BLUE):
    names = [n for n, _ in items][::-1]; vals = [v * 100 for _, v in items][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=color, text=[f"{v:.1f}%" for v in vals], textposition="outside"))
    fig.update_layout(title=title, height=60 + 38 * len(items), xaxis=dict(range=[0, 105], title="softmax probability (%)"), margin=dict(l=10, r=30, t=40, b=30))
    return fig


def timeline(result, selected=None):
    t = result.timestamps; fps = C.SAMPLING_FPS
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.35, 0.65], vertical_spacing=0.06,
                        subplot_titles=("Window scores (32-frame windows, stride 16)", "Frame scores"))
    for i, (s, p) in enumerate(zip(result.win_starts, result.win_prob)):
        e = min(s + C.WINDOW_SIZE, len(t)) - 1
        fig.add_trace(go.Scatter(x=[t[s], t[e] + 1 / fps], y=[p, p], mode="lines", line=dict(width=5, color=BLUE if i % 2 == 0 else "#7c9cf0"),
                                 hovertemplate=f"window {i}: %{{y:.3f}}<extra></extra>", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=result.frame_scores, name="frame score (mean of windows)", line=dict(width=1, color=GREY)), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=result.smoothed, name="smoothed (2 s)", line=dict(width=3, color=BLUE)), row=2, col=1)
    fig.add_hline(y=C.FRAME_THRESHOLD, line_dash="dash", line_color="black", row=2, col=1,
                  annotation_text=f"frame threshold {C.FRAME_THRESHOLD:.3f}", annotation_position="bottom right")
    for iv in result.intervals:
        sel = selected is not None and iv["id"] == selected
        for r in (1, 2):
            fig.add_vrect(x0=iv["start"], x1=iv["end"], fillcolor=RED, opacity=0.35 if sel else 0.15, line_width=2 if sel else 0, line_color=RED, row=r, col=1)
    fig.update_yaxes(range=[0, 1.02], title_text="probability", row=1, col=1); fig.update_yaxes(range=[0, 1.02], title_text="probability", row=2, col=1)
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def history_charts(hist):
    import pandas as pd
    df = pd.DataFrame(hist)
    a = df.groupby("prediction").size().reset_index(name="n")
    f1 = go.Figure(go.Pie(labels=a.prediction, values=a.n, hole=0.5, marker_colors=[GREEN if x == "Normal" else RED for x in a.prediction]))
    f1.update_layout(title="Normal vs anomalous", height=300, margin=dict(l=10, r=10, t=40, b=10))
    an = df[df.prediction == "Anomalous"]
    f2 = None
    if len(an):
        c = an.groupby("specific").size().sort_values().reset_index(name="n")
        f2 = go.Figure(go.Bar(x=c.n, y=c.specific, orientation="h", marker_color=BLUE)); f2.update_layout(title="Predicted specific class (anomalous videos)", height=300, margin=dict(l=10, r=10, t=40, b=10))
    return f1, f2

from utils.overlay import heatmap_overlay  # noqa: E402,F401  (re-export)
