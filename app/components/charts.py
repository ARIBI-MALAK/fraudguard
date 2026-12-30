"""Graphiques Plotly. Violet = normal, orange = à vérifier (mêmes couleurs que styles.css)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import plotly.graph_objects as go

INK = "#f4f0ff"
COOL = "#8b6cff"
HOT = "#ff8a3d"
MUTE = "#c3b8e6"
GRID = "rgba(200,180,255,.18)"

LEVEL_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
LEVEL_LABELS = {"LOW": "Faible", "MEDIUM": "Moyen", "HIGH": "Élevé", "CRITICAL": "Critique"}
LEVEL_COLORS = {"LOW": COOL, "MEDIUM": "#c4b5ff", "HIGH": "#ffb27f", "CRITICAL": HOT}


def _base(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Segoe UI, sans-serif", color=INK, size=15),
        margin=dict(l=8, r=36, t=12, b=8),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=14)),
        hoverlabel=dict(bgcolor="#231856", font=dict(family="Outfit, Segoe UI, sans-serif", size=14)),
        bargap=0.32,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, tickfont=dict(color=MUTE))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, tickfont=dict(color=MUTE))
    return fig


def risk_levels_horizontal(counts: dict[str, int]) -> go.Figure:
    values = [int(counts.get(k, 0) or 0) for k in LEVEL_ORDER]
    fig = go.Figure(
        go.Bar(
            y=[LEVEL_LABELS[k] for k in LEVEL_ORDER],
            x=values,
            orientation="h",
            marker=dict(color=[LEVEL_COLORS[k] for k in LEVEL_ORDER]),
            text=values,
            textposition="outside",
            textfont=dict(size=17, color=INK),
            cliponaxis=False,
            hovertemplate="%{y} : %{x} paiements<extra></extra>",
        )
    )
    _base(fig, 250)
    fig.update_xaxes(visible=False, range=[0, max(values + [1]) * 1.12])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=16))
    return fig


def activity_chart(points: list[dict[str, Any]]) -> go.Figure:
    """Volume horaire : paiements normaux et à vérifier empilés."""
    x = [_hour_label(p.get("bucket_start")) for p in points]
    totals = [int(p.get("total") or 0) for p in points]
    fig = go.Figure()
    for key, name, color in (("normal", "Normaux", COOL), ("suspicious", "À vérifier", HOT)):
        fig.add_bar(
            x=x,
            y=[int(p.get(key) or 0) for p in points],
            name=name,
            marker=dict(color=color),
            width=0.5 if len(x) < 4 else None,
            hovertemplate="%{y} " + name.lower() + "<extra></extra>",
        )
    for label, total in zip(x, totals):
        fig.add_annotation(x=label, y=total, text=str(total), showarrow=False, yshift=12, font=dict(size=16, color=INK))
    _base(fig, 290)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, max(totals + [1]) * 1.15])
    return fig


def _hour_label(value: Any) -> str:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime("%d/%m, %H h")
    except ValueError:
        return str(value)


def verdict_donut(normal: int, suspicious: int) -> go.Figure:
    """Part des paiements jugés normaux et à vérifier."""
    fig = go.Figure(
        go.Pie(
            labels=["Normal", "À vérifier"],
            values=[int(normal or 0), int(suspicious or 0)],
            hole=0.68,
            sort=False,
            marker=dict(colors=[COOL, HOT], line=dict(color="#130b35", width=4)),
            textinfo="percent",
            textposition="outside",
            textfont=dict(size=17, color=INK),
            hovertemplate="%{label} : %{value} (%{percent})<extra></extra>",
        )
    )
    _base(fig, 290)
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=28),
        annotations=[dict(text=f"<b>{int(normal or 0) + int(suspicious or 0)}</b><br>paiements", showarrow=False, font=dict(size=20, color=INK))],
    )
    return fig


def decisions_bar(counts: dict[str, int]) -> go.Figure:
    """Où en est la vérification humaine."""
    order = [
        ("PENDING_REVIEW", "En attente", "#ffb27f"),
        ("CONFIRMED_FRAUD", "Fraudes confirmées", HOT),
        ("FALSE_POSITIVE", "Fausses alertes", "#c4b5ff"),
        ("NOT_REQUIRED", "Sans vérification", COOL),
    ]
    values = [int(counts.get(key) or 0) for key, _, _ in order]
    fig = go.Figure(
        go.Bar(
            y=[label for _, label, _ in order],
            x=values,
            orientation="h",
            marker=dict(color=[color for _, _, color in order]),
            text=values,
            textposition="outside",
            textfont=dict(size=17, color=INK),
            cliponaxis=False,
            hovertemplate="%{y} : %{x}<extra></extra>",
        )
    )
    _base(fig, 250)
    fig.update_xaxes(visible=False, range=[0, max(values + [1]) * 1.15])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=16))
    return fig


def score_distribution(bins: list[dict[str, Any]]) -> go.Figure:
    """Répartition des notes de tous les paiements, avec la limite d'alerte."""
    centers = [(b["bin_start"] + b["bin_end"]) / 2 for b in bins]
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=[int(b["count"] or 0) for b in bins],
            width=[(b["bin_end"] - b["bin_start"]) * 0.86 for b in bins],
            marker=dict(color=[COOL if c < 50 else HOT for c in centers]),
            hovertemplate="Note %{x:.0f} environ : %{y} paiements<extra></extra>",
        )
    )
    _base(fig, 290)
    fig.add_vline(x=50, line_width=2, line_dash="dash", line_color=INK)
    fig.add_annotation(x=50, y=1, yref="paper", text="Limite d'alerte : 50", showarrow=False, xanchor="left", xshift=8)
    fig.update_xaxes(title_text="Note de risque", range=[0, 100])
    fig.update_yaxes(title_text="Paiements")
    return fig


def prediction_split(fraud: int, non_fraud: int) -> go.Figure:
    """Une seule barre : part des fraudes probables dans le fichier."""
    fig = go.Figure()
    for value, name, color in ((non_fraud, "Rien de suspect", COOL), (fraud, "Fraude probable", HOT)):
        fig.add_bar(
            x=[int(value or 0)],
            y=[""],
            orientation="h",
            name=name,
            marker=dict(color=color),
            text=[int(value or 0)] if value else None,
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(size=22, color="#1c0d3d"),
            hovertemplate=name + " : %{x}<extra></extra>",
        )
    _base(fig, 190)
    fig.update_layout(barmode="stack", bargap=0.1)
    fig.update_xaxes(visible=False)
    return fig


def score_histogram_bars(bins: list[dict[str, Any]]) -> go.Figure:
    labels = [str(b.get("bucket")) for b in bins]
    starts = [int(label.split("-")[0]) for label in labels]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=[int(b.get("count") or 0) for b in bins],
            marker=dict(color=[COOL if s < 50 else HOT for s in starts]),
            hovertemplate="Note %{x} : %{y} paiements<extra></extra>",
        )
    )
    _base(fig, 270)
    fig.update_xaxes(title_text="Note de risque", type="category")
    fig.update_yaxes(title_text="Paiements")
    return fig
