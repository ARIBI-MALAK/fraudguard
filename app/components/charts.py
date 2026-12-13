"""Graphiques Plotly professionnels — activité opérationnelle."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

TEAL = "#0f766e"
GREEN = "#16a34a"
AMBER = "#ea580c"
RED = "#dc2626"
BLUE = "#0369a1"


def _is_dark() -> bool:
    """Suit uniquement le thème Streamlit (Light/Dark), pas le thème OS."""
    try:
        from app.components.ui import _streamlit_is_dark

        return _streamlit_is_dark()
    except Exception:
        return False


def _palette() -> dict[str, str]:
    if _is_dark():
        return {
            "navy": "#e8eef6",
            "slate": "#9fb3c7",
            "grid": "#2a3b52",
            "muted": "#94a3b8",
            "plot": "rgba(21, 32, 51, 0.35)",
        }
    return {
        "navy": "#0a1c2e",
        "slate": "#64748b",
        "grid": "#e8eef4",
        "muted": "#94a3b8",
        "plot": "#ffffff",
    }

LEVEL_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
LEVEL_LABELS = {"LOW": "Faible", "MEDIUM": "Moyen", "HIGH": "Élevé", "CRITICAL": "Critique"}
LEVEL_COLORS = {"LOW": GREEN, "MEDIUM": AMBER, "HIGH": "#ea580c", "CRITICAL": RED}


def _base(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    colors = _palette()
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="DM Sans", size=15, color=colors["navy"]),
            x=0,
            xanchor="left",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=colors["plot"],
        font=dict(family="IBM Plex Sans", color=colors["navy"], size=12),
        margin=dict(l=48, r=24, t=52, b=40),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=colors["slate"]),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=colors["grid"],
        tickfont=dict(size=11, color=colors["slate"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=colors["grid"],
        zeroline=False,
        tickfont=dict(size=11, color=colors["slate"]),
    )
    return fig


def activity_area_chart(points: list[dict[str, Any]]) -> go.Figure:
    """Évolution du volume — aire empilée professionnelle."""
    colors = _palette()
    x = [p.get("bucket_start") for p in points]
    total = [int(p.get("total") or 0) for p in points]
    suspicious = [int(p.get("suspicious") or 0) for p in points]
    normal = [int(p.get("normal") or 0) for p in points]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=normal,
            name="Normales",
            mode="lines",
            line=dict(width=0.5, color=TEAL),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.28)",
            hovertemplate="%{y} normales<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=suspicious,
            name="Suspectes",
            mode="lines",
            line=dict(width=0.5, color=RED),
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.22)",
            hovertemplate="%{y} suspectes<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=total,
            name="Volume total",
            mode="lines+markers",
            line=dict(color=colors["navy"], width=2.4),
            marker=dict(size=6, color=colors["navy"]),
            hovertemplate="%{y} transactions<extra></extra>",
        )
    )
    fig = _base(fig, "Activité en direct — volume horaire", height=340)
    fig.update_yaxes(title_text="Transactions")
    return fig


def risk_levels_horizontal(counts: dict[str, int]) -> go.Figure:
    labels = [LEVEL_LABELS[k] for k in LEVEL_ORDER]
    values = [int(counts.get(k, 0) or 0) for k in LEVEL_ORDER]
    colors = [LEVEL_COLORS[k] for k in LEVEL_ORDER]
    fig = go.Figure(
        data=[
            go.Bar(
                y=labels[::-1],
                x=values[::-1],
                orientation="h",
                marker=dict(color=colors[::-1], line=dict(width=0), cornerradius=6),
                text=values[::-1],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y} : %{x}<extra></extra>",
            )
        ]
    )
    fig = _base(fig, "Répartition des niveaux de risque", height=300)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Nombre de transactions", range=[0, max(values + [1]) * 1.18])
    return fig


def analysis_donut(normal: int, suspicious: int) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normale", "Suspecte"],
                values=[int(normal or 0), int(suspicious or 0)],
                hole=0.72,
                marker=dict(colors=[TEAL, RED], line=dict(color="#fff", width=3)),
                textinfo="label+percent",
                textfont=dict(size=12),
                hovertemplate="%{label}<br>%{value} (%{percent})<extra></extra>",
                sort=False,
            )
        ]
    )
    total = int(normal or 0) + int(suspicious or 0)
    colors = _palette()
    fig = _base(fig, "Verdict de l'analyse automatique", height=300)
    fig.update_layout(
        annotations=[
            dict(
                text=(
                    f"<b>{total}</b><br>"
                    f"<span style='font-size:11px;color:{colors['slate']}'>analysées</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=18, color=colors["navy"], family="DM Sans"),
            )
        ],
        showlegend=False,
        margin=dict(l=20, r=20, t=52, b=20),
    )
    return fig


def decisions_stacked(counts: dict[str, int]) -> go.Figure:
    order = [
        ("PENDING_REVIEW", "En attente", AMBER),
        ("CONFIRMED_FRAUD", "Fraude confirmée", RED),
        ("FALSE_POSITIVE", "Faux positif", GREEN),
        ("NOT_REQUIRED", "Sans revue", "#94a3b8"),
    ]
    fig = go.Figure()
    for key, label, color in order:
        fig.add_trace(
            go.Bar(
                x=[label],
                y=[int(counts.get(key, 0) or 0)],
                name=label,
                marker=dict(color=color, cornerradius=5),
                text=[int(counts.get(key, 0) or 0)],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x} : %{y}<extra></extra>",
            )
        )
    fig = _base(fig, "Décisions humaines de validation", height=300)
    fig.update_layout(barmode="group", showlegend=False)
    fig.update_yaxes(title_text="Nombre")
    return fig


def score_distribution(bins: list[dict[str, Any]]) -> go.Figure:
    centers = [(b["bin_start"] + b["bin_end"]) / 2 for b in bins]
    counts = [int(b["count"] or 0) for b in bins]
    colors = [TEAL if c < 50 else (AMBER if c < 75 else RED) for c in centers]
    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=counts,
                width=[(b["bin_end"] - b["bin_start"]) * 0.88 for b in bins],
                marker=dict(color=colors, line=dict(width=0), cornerradius=3),
                hovertemplate="Score %{x:.0f}<br>%{y} transactions<extra></extra>",
                name="Effectif",
            )
        ]
    )
    colors = _palette()
    fig.add_vline(
        x=50,
        line_width=2,
        line_dash="dash",
        line_color=colors["navy"],
        annotation_text="Seuil d'alerte",
        annotation_position="top",
        annotation_font=dict(size=11, color=colors["navy"]),
    )
    fig = _base(fig, "Distribution des scores de risque (0–100)", height=320)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Score de risque", range=[0, 100])
    fig.update_yaxes(title_text="Transactions")
    return fig


# Compatibilité éventuelle anciens appels
def pie_counts(counts: dict[str, int], title: str, label_map: dict[str, str] | None = None) -> go.Figure:
    label_map = label_map or {}
    if set(counts.keys()) <= set(LEVEL_ORDER):
        return risk_levels_horizontal(counts)
    if set(counts.keys()) <= {"NORMAL", "SUSPICIOUS"}:
        return analysis_donut(int(counts.get("NORMAL") or 0), int(counts.get("SUSPICIOUS") or 0))
    keys = list(counts.keys())
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[label_map.get(k, k) for k in keys],
                values=[int(counts[k] or 0) for k in keys],
                hole=0.65,
            )
        ]
    )
    return _base(fig, title)


def timeseries_chart(points: list[dict[str, Any]], title: str = "Évolution des transactions") -> go.Figure:
    return activity_area_chart(points)


def histogram_chart(bins: list[dict[str, Any]]) -> go.Figure:
    return score_distribution(bins)


def review_status_bar(counts: dict[str, int]) -> go.Figure:
    return decisions_stacked(counts)


def missing_values_bar(missing_by_column: dict[str, int], title: str = "Valeurs manquantes par colonne") -> go.Figure:
    """Barres horizontales pour le rapport de qualité dataset (Analyzer)."""
    items = sorted(
        ((str(k), int(v)) for k, v in (missing_by_column or {}).items() if int(v) > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:30]
    colors = _palette()
    if not items:
        fig = go.Figure()
        fig.add_annotation(text="Aucune valeur manquante", showarrow=False, font=dict(color=colors["slate"]))
        return _base(fig, title, height=220)
    labels = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=AMBER),
                hovertemplate="%{y} : %{x}<extra></extra>",
            )
        ]
    )
    fig = _base(fig, title, height=max(240, 28 * len(labels) + 80))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Occurrences")
    fig.update_yaxes(title_text="")
    return fig


def label_distribution_bar(
    value_counts: dict[str, int],
    title: str = "Distribution des valeurs (telles qu'observées)",
) -> go.Figure:
    """Distribution d'un label candidat — sans interprétation fraud/normal."""
    items = sorted(
        ((str(k), int(v)) for k, v in (value_counts or {}).items()),
        key=lambda x: x[1],
        reverse=True,
    )[:20]
    colors = _palette()
    if not items:
        fig = go.Figure()
        fig.add_annotation(text="Aucune valeur", showarrow=False, font=dict(color=colors["slate"]))
        return _base(fig, title, height=220)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=TEAL),
                hovertemplate="%{x} : %{y}<extra></extra>",
            )
        ]
    )
    fig = _base(fig, title, height=300)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Valeur observée")
    fig.update_yaxes(title_text="Occurrences")
    return fig


def prediction_donut(fraud: int, non_fraud: int) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["NON_FRAUD (modèle)", "FRAUD (modèle)"],
                values=[int(non_fraud or 0), int(fraud or 0)],
                hole=0.72,
                marker=dict(colors=[TEAL, RED], line=dict(color="#fff", width=3)),
                textinfo="label+percent",
                textfont=dict(size=11),
                hovertemplate="%{label}<br>%{value} (%{percent})<extra></extra>",
                sort=False,
            )
        ]
    )
    total = int(fraud or 0) + int(non_fraud or 0)
    colors = _palette()
    fig = _base(fig, "Prédictions du modèle (pas des fraudes confirmées)", height=300)
    fig.update_layout(
        annotations=[
            dict(
                text=(
                    f"<b>{total}</b><br>"
                    f"<span style='font-size:11px;color:{colors['slate']}'>scorées</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=18, color=colors["navy"], family="DM Sans"),
            )
        ],
        showlegend=False,
        margin=dict(l=20, r=20, t=52, b=20),
    )
    return fig


def score_histogram_bars(bins: list[dict[str, Any]]) -> go.Figure:
    labels = [str(b.get("bucket")) for b in bins]
    counts = [int(b.get("count") or 0) for b in bins]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker=dict(color=TEAL, line=dict(width=0), cornerradius=4),
                hovertemplate="Score %{x}<br>%{y} transactions scorées<extra></extra>",
            )
        ]
    )
    fig = _base(fig, "Histogramme des risk scores (lignes scorées)", height=300)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Tranche de score")
    fig.update_yaxes(title_text="Transactions")
    return fig


def amount_by_risk_bars(rows: list[dict[str, Any]]) -> go.Figure:
    labels = [LEVEL_LABELS.get(r.get("risk_level"), r.get("risk_level")) for r in rows]
    values = [float(r.get("amount_sum") or 0) for r in rows]
    colors = [LEVEL_COLORS.get(r.get("risk_level"), TEAL) for r in rows]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, cornerradius=5),
                hovertemplate="%{x} : %{y:.2f}<extra></extra>",
            )
        ]
    )
    fig = _base(fig, "Montant total par niveau de risque (prédictions)", height=300)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Montant")
    return fig
