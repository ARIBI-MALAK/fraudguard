"""Graphiques Plotly du Dashboard."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go

NAVY = "#0b1f33"
TEAL = "#0f766e"
AMBER = "#b45309"
RED = "#b91c1c"
SOFT = "#94a3b8"

LEVEL_COLORS = {
    "LOW": TEAL,
    "MEDIUM": AMBER,
    "HIGH": "#c2410c",
    "CRITICAL": RED,
    "FAIBLE": TEAL,
    "MOYEN": AMBER,
    "ÉLEVÉ": "#c2410c",
    "CRITIQUE": RED,
}


def _layout(fig: go.Figure, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title or "", font=dict(family="DM Sans", size=16, color=NAVY)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans", color=NAVY),
        margin=dict(l=20, r=20, t=50 if title else 20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e8eef5")
    fig.update_yaxes(showgrid=True, gridcolor="#e8eef5")
    return fig


def timeseries_chart(points: list[dict[str, Any]]) -> go.Figure:
    x = [p["bucket_start"] for p in points]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[p["total"] for p in points], name="Volume", mode="lines+markers", line=dict(color=NAVY, width=2)))
    fig.add_trace(go.Scatter(x=x, y=[p["suspicious"] for p in points], name="Suspectes", mode="lines+markers", line=dict(color=RED, width=2)))
    return _layout(fig, "Volume des transactions dans le temps")


def risk_level_pie(by_risk_level: dict[str, int]) -> go.Figure:
    labels_fr = {"LOW": "Faible", "MEDIUM": "Moyen", "HIGH": "Élevé", "CRITICAL": "Critique"}
    labels = [labels_fr.get(k, k) for k in by_risk_level]
    values = list(by_risk_level.values())
    colors = [LEVEL_COLORS.get(k, SOFT) for k in by_risk_level]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.55, marker=dict(colors=colors))])
    return _layout(fig, "Répartition par niveau de risque")


def histogram_chart(bins: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                x=[(b["bin_start"] + b["bin_end"]) / 2 for b in bins],
                y=[b["count"] for b in bins],
                width=[(b["bin_end"] - b["bin_start"]) * 0.9 for b in bins],
                marker_color=TEAL,
                name="Effectif",
            )
        ]
    )
    fig.update_xaxes(title_text="Score de risque (0-100)")
    fig.update_yaxes(title_text="Nombre de transactions")
    return _layout(fig, "Distribution des scores de risque")


def amount_vs_risk_scatter(points: list[dict[str, Any]]) -> go.Figure:
    if not points:
        fig = go.Figure()
        return _layout(fig, "Montant vs score de risque")
    fig = px.scatter(
        points,
        x="amount",
        y="risk_score",
        color="prediction",
        hover_name="transaction_id",
        color_discrete_map={"NORMAL": TEAL, "SUSPICIOUS": RED},
        labels={"amount": "Montant", "risk_score": "Score de risque", "prediction": "Décision"},
    )
    return _layout(fig, "Montant vs score de risque")
