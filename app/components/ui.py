"""Composants UI partagés FraudGuard (français métier)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from app.client.api_client import ApiError, get_client

STYLES = Path(__file__).resolve().parents[1] / "styles.css"

RISK_LABELS = {"LOW": "FAIBLE", "MEDIUM": "MOYEN", "HIGH": "ÉLEVÉ", "CRITICAL": "CRITIQUE"}
PREDICTION_LABELS = {"NORMAL": "NORMALE", "SUSPICIOUS": "SUSPECTE"}
REVIEW_LABELS = {
    "PENDING_REVIEW": "En attente",
    "CONFIRMED_FRAUD": "Fraude confirmée",
    "FALSE_POSITIVE": "Faux positif",
    "NOT_REQUIRED": "Non requis",
}

ENGINE_LEAK_TOKENS = (
    "xgboost",
    "random forest",
    "randomforest",
    "mlflow",
    "model_name",
    "model_version",
    "booster",
    "scale_pos_weight",
    "isolation forest",
)


def _streamlit_is_dark() -> bool:
    try:
        return str(getattr(st.context.theme, "type", "")).lower() == "dark"
    except Exception:
        return False


def _theme_css_override() -> str:
    """Force les variables selon le thème Streamlit actif (Light/Dark)."""
    if _streamlit_is_dark():
        return """
:root, html, body, .stApp {
  --navy: #e8eef6 !important;
  --navy-soft: #1a2b40 !important;
  --surface: #0b1220 !important;
  --card: #152033 !important;
  --border: #2a3b52 !important;
  --text: #e8eef6 !important;
  --muted: #9fb3c7 !important;
  --shadow: 0 10px 24px rgba(0, 0, 0, 0.35) !important;
  --panel: #152033 !important;
  --banner-error-bg: #3f1d1d !important;
  --banner-error-fg: #fecaca !important;
  --banner-ok-bg: #134e4a !important;
  --banner-ok-fg: #99f6e4 !important;
  --banner-warn-bg: #422006 !important;
  --banner-warn-fg: #fdba74 !important;
  --empty-bg: rgba(21, 32, 51, 0.9) !important;
}
"""
    return """
:root, html, body, .stApp {
  --navy: #0a1c2e !important;
  --navy-soft: #123049 !important;
  --surface: #f2f5f9 !important;
  --card: #ffffff !important;
  --border: #d7e0ea !important;
  --text: #10233a !important;
  --muted: #5b6b7c !important;
  --shadow: 0 10px 24px rgba(10, 28, 46, 0.06) !important;
  --panel: #ffffff !important;
  --banner-error-bg: #fef2f2 !important;
  --banner-error-fg: #7f1d1d !important;
  --banner-ok-bg: #f0fdfa !important;
  --banner-ok-fg: #115e59 !important;
  --banner-warn-bg: #fffbeb !important;
  --banner-warn-fg: #92400e !important;
  --empty-bg: rgba(255, 255, 255, 0.8) !important;
}
"""


def inject_styles() -> None:
    if not STYLES.exists():
        return
    css = STYLES.read_text(encoding="utf-8") + "\n" + _theme_css_override()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_setup(title: str, subtitle: str | None = None) -> None:
    """Styles de page (branding sidebar géré par Home.py)."""
    inject_styles()


def risk_badge(level: str) -> str:
    css = {
        "LOW": "badge-low",
        "MEDIUM": "badge-medium",
        "HIGH": "badge-high",
        "CRITICAL": "badge-critical",
    }.get(level, "badge-notreq")
    return f'<span class="badge {css}">{RISK_LABELS.get(level, level)}</span>'


def prediction_badge(prediction: str) -> str:
    css = "badge-suspicious" if prediction == "SUSPICIOUS" else "badge-normal"
    return f'<span class="badge {css}">{PREDICTION_LABELS.get(prediction, prediction)}</span>'


def review_badge(status: str) -> str:
    css = {
        "PENDING_REVIEW": "badge-pending",
        "CONFIRMED_FRAUD": "badge-confirmed",
        "FALSE_POSITIVE": "badge-false",
        "NOT_REQUIRED": "badge-notreq",
    }.get(status, "badge-notreq")
    return f'<span class="badge {css}">{REVIEW_LABELS.get(status, status)}</span>'


def show_api_error(exc: ApiError) -> None:
    details = ""
    if exc.details:
        lines = [f"- **{d.get('field', '?')}** : {d.get('message', '')}" for d in exc.details[:8]]
        details = "<br/>" + "<br/>".join(lines)
    code = f" ({exc.code})" if exc.code else ""
    status = f" HTTP {exc.status_code}" if exc.status_code else ""
    hint = ""
    if exc.is_conflict:
        if exc.code == "duplicate_dataset":
            hint = "<br/>Ce CSV a déjà été importé (empreinte SHA-256 identique)."
        else:
            hint = "<br/>Conflit de version : actualisez la transaction puis réessayez."
    elif exc.is_not_found:
        if exc.code and "dataset" in str(exc.code):
            hint = "<br/>Dataset ou rapport introuvable. Générez le profilage / la validation si besoin."
        else:
            hint = "<br/>Transaction introuvable."
    elif exc.is_validation:
        hint = "<br/>Données invalides (fichier, commentaire, statut ou version)."
    elif exc.is_unavailable:
        hint = "<br/>Vérifiez que l'API (et MongoDB pour les pages opérationnelles) sont démarrés."
    st.markdown(
        f'<div class="error-banner"><strong>Erreur API{status}{code}</strong><br/>{exc.message}{details}{hint}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, hint: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br/><span class="note-muted">{hint}</span></div>',
        unsafe_allow_html=True,
    )


def success_banner(message: str) -> None:
    st.markdown(f'<div class="ok-banner"><strong>{message}</strong></div>', unsafe_allow_html=True)


def warn_banner(message: str) -> None:
    st.markdown(f'<div class="warn-banner">{message}</div>', unsafe_allow_html=True)


def kpi_row(cards: list[dict[str, str]]) -> None:
    cells = []
    for card in cards:
        tone = card.get("tone", "")
        css = f"kpi-card {tone}".strip()
        cells.append(
            f'<div class="{css}"><div class="kpi-label">{card["label"]}</div>'
            f'<div class="kpi-value">{card["value"]}</div>'
            f'<div class="kpi-hint">{card.get("hint", "")}</div></div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def health_strip(health: dict[str, Any] | None) -> None:
    if not health:
        st.markdown(
            '<div class="health-strip">'
            '<span class="health-pill"><span class="health-dot down"></span>Services indisponibles</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    def pill(label: str, status: str) -> str:
        up = status == "up"
        return (
            f'<span class="health-pill"><span class="health-dot {"up" if up else "down"}"></span>'
            f'{label} : {"disponible" if up else "indisponible"}</span>'
        )

    api = (health.get("api") or {}).get("status", "down")
    engine = (health.get("detection_engine") or {}).get("status", "down")
    database = (health.get("database") or {}).get("status", "down")
    st.markdown(
        '<div class="health-strip">'
        f'{pill("API", api)}'
        f'{pill("Service d\'analyse", engine)}'
        f'{pill("Base de données", database)}'
        "</div>",
        unsafe_allow_html=True,
    )


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def fmt_money(value: Any) -> str:
    try:
        return f"{float(value):,.2f}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def wait_label(created_at: Any) -> str:
    if not created_at:
        return "—"
    try:
        created = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        minutes = max(0, int((datetime.now(timezone.utc) - created).total_seconds() // 60))
        if minutes < 60:
            return f"{minutes} min"
        hours, mins = divmod(minutes, 60)
        return f"{hours} h {mins:02d}"
    except (TypeError, ValueError):
        return "—"


def assert_no_engine_leak(payload: Any) -> None:
    text = json.dumps(payload, default=str).lower()
    for token in ENGINE_LEAK_TOKENS:
        if token in text:
            raise AssertionError(f"Fuite technique détectée dans une réponse API: {token}")


def transactions_table_rows(items: list[dict[str, Any]], *, include_wait: bool = False) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        result = item.get("result") or {}
        review = item.get("review") or {}
        row = {
            "ID": item.get("transaction_id"),
            "Date (UTC)": item.get("created_at"),
            "Montant": item.get("amount"),
            "Score": result.get("risk_score"),
            "Risque": RISK_LABELS.get(result.get("risk_level", ""), result.get("risk_level")),
            "Analyse": PREDICTION_LABELS.get(result.get("prediction", ""), result.get("prediction")),
            "Validation": REVIEW_LABELS.get(review.get("status", ""), review.get("status")),
        }
        if include_wait:
            row["Attente"] = wait_label(item.get("created_at"))
        rows.append(row)
    return rows


def render_transaction_detail(detail: dict[str, Any]) -> None:
    result = detail.get("result") or {}
    review = detail.get("review") or {}
    st.markdown(
        f"{prediction_badge(result.get('prediction', ''))} {risk_badge(result.get('risk_level', ''))} "
        f"{review_badge(review.get('status', ''))}",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score de risque", result.get("risk_score", "—"))
    c2.metric("Montant", detail.get("amount", "—"))
    c3.metric("Validation", REVIEW_LABELS.get(review.get("status", ""), review.get("status", "—")))
    c4.metric("Version", review.get("version", "—"))
    st.markdown(
        f"**Identifiant** : `{detail.get('transaction_id')}`  \n"
        f"**Horodatage (UTC)** : {detail.get('created_at', '—')}  \n"
        f"**Réviseur** : {review.get('reviewer_id') or '—'}  \n"
        f"**Commentaire** : {review.get('comment') or '—'}"
    )
    history = detail.get("review_history") or []
    if history:
        st.markdown("**Décisions humaines**")
        rows = [
            {
                "De": REVIEW_LABELS.get(h.get("from_status", ""), h.get("from_status")),
                "Vers": REVIEW_LABELS.get(h.get("to_status", ""), h.get("to_status")),
                "Réviseur": h.get("reviewer_id"),
                "Commentaire": h.get("comment"),
                "Date (UTC)": h.get("at"),
                "Version": h.get("version"),
            }
            for h in history
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    with st.expander("Variables anonymisées (non interprétées)"):
        st.caption("Variables techniques anonymisées. Aucune signification financière n'est inventée.")
        st.json(detail.get("transaction") or {})


def utc_now_label() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def week_start_utc() -> datetime:
    """Lundi 00:00 UTC de la semaine civile en cours."""
    now = datetime.now(timezone.utc)
    return (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)


# --- caches API -----------------------------------------------------------------------------


@st.cache_data(ttl=8, show_spinner=False)
def cached_operational(params_key: str = "{}") -> dict[str, Any]:
    data = get_client().stats_operational(json.loads(params_key) if params_key else None)
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=8, show_spinner=False)
def cached_timeseries(params_key: str) -> dict[str, Any]:
    data = get_client().stats_timeseries(json.loads(params_key))
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=8, show_spinner=False)
def cached_risk(params_key: str = "{}") -> dict[str, Any]:
    data = get_client().stats_risk(json.loads(params_key) if params_key else None)
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=5, show_spinner=False)
def cached_transactions(params_key: str) -> dict[str, Any]:
    data = get_client().list_transactions(json.loads(params_key))
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=5, show_spinner=False)
def cached_pending(params_key: str = '{"limit": 50}') -> dict[str, Any]:
    data = get_client().list_pending_reviews(json.loads(params_key))
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=5, show_spinner=False)
def cached_review_history(params_key: str) -> dict[str, Any]:
    data = get_client().list_review_history(json.loads(params_key))
    assert_no_engine_leak(data)
    return data


@st.cache_data(ttl=10, show_spinner=False)
def cached_health() -> dict[str, Any]:
    data = get_client().health()
    assert_no_engine_leak(data)
    return data
