"""Composants UI partagés du Dashboard (français)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.client.api_client import ApiError, get_client

STYLES = Path(__file__).resolve().parents[1] / "styles.css"

RISK_LABELS = {
    "LOW": "FAIBLE",
    "MEDIUM": "MOYEN",
    "HIGH": "ÉLEVÉ",
    "CRITICAL": "CRITIQUE",
}

PREDICTION_LABELS = {
    "NORMAL": "NORMALE",
    "SUSPICIOUS": "SUSPECTE",
}


def inject_styles() -> None:
    if STYLES.exists():
        st.markdown(f"<style>{STYLES.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_setup(title: str, subtitle: str | None = None) -> None:
    st.set_page_config(page_title=f"{title} · FraudGuard", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
    inject_styles()
    with st.sidebar:
        st.markdown('<div class="brand-mark">FraudGuard</div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Détection de fraude · surveillance</div>', unsafe_allow_html=True)
        st.caption(f"API : `{get_client().base_url.rstrip('/')}`")
        if st.button("Rafraîchir les données", use_container_width=True, key=f"refresh_{title}"):
            st.cache_data.clear()
            st.rerun()
    st.markdown(f'<div class="hero-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="hero-sub">{subtitle}</div>', unsafe_allow_html=True)


def risk_badge(level: str) -> str:
    css = {
        "LOW": "badge-low",
        "MEDIUM": "badge-medium",
        "HIGH": "badge-high",
        "CRITICAL": "badge-critical",
    }.get(level, "badge-medium")
    label = RISK_LABELS.get(level, level)
    return f'<span class="badge {css}">{label}</span>'


def prediction_badge(prediction: str) -> str:
    css = "badge-suspicious" if prediction == "SUSPICIOUS" else "badge-normal"
    label = PREDICTION_LABELS.get(prediction, prediction)
    return f'<span class="badge {css}">{label}</span>'


def show_api_error(exc: ApiError) -> None:
    details = ""
    if exc.details:
        lines = [f"- **{d.get('field', '?')}** : {d.get('message', '')}" for d in exc.details[:8]]
        details = "<br/>" + "<br/>".join(lines)
    code = f" ({exc.code})" if exc.code else ""
    status = f" HTTP {exc.status_code}" if exc.status_code else ""
    st.markdown(
        f'<div class="error-banner"><strong>Erreur API{status}{code}</strong><br/>{exc.message}{details}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, hint: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br/><span class="note-muted">{hint}</span></div>',
        unsafe_allow_html=True,
    )


def kpi_row(cards: list[dict[str, str]]) -> None:
    cells = []
    for card in cards:
        cells.append(
            f'<div class="kpi-card"><div class="kpi-label">{card["label"]}</div>'
            f'<div class="kpi-value">{card["value"]}</div>'
            f'<div class="kpi-hint">{card.get("hint", "")}</div></div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


@st.cache_data(ttl=15, show_spinner=False)
def cached_overview(params_key: str) -> dict[str, Any]:
    import json

    return get_client().stats_overview(json.loads(params_key) if params_key else None)


@st.cache_data(ttl=15, show_spinner=False)
def cached_timeseries(params_key: str) -> dict[str, Any]:
    import json

    return get_client().stats_timeseries(json.loads(params_key))


@st.cache_data(ttl=15, show_spinner=False)
def cached_risk(params_key: str) -> dict[str, Any]:
    import json

    return get_client().stats_risk(json.loads(params_key) if params_key else None)


@st.cache_data(ttl=10, show_spinner=False)
def cached_transactions(params_key: str) -> dict[str, Any]:
    import json

    return get_client().list_transactions(json.loads(params_key))


@st.cache_data(ttl=10, show_spinner=False)
def cached_health() -> dict[str, Any]:
    return get_client().health()
