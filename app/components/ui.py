"""Composants UI partagés FraudGuard (français métier)."""

from __future__ import annotations

import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from app.client.api_client import ApiError, get_client

STYLES = Path(__file__).resolve().parents[1] / "styles.css"

RISK_LABELS = {"LOW": "Faible", "MEDIUM": "Moyen", "HIGH": "Élevé", "CRITICAL": "Critique"}
PREDICTION_LABELS = {"NORMAL": "Normal", "SUSPICIOUS": "À vérifier"}
REVIEW_LABELS = {
    "PENDING_REVIEW": "En attente",
    "CONFIRMED_FRAUD": "Fraude confirmée",
    "FALSE_POSITIVE": "Fausse alerte",
    "NOT_REQUIRED": "Aucune vérification",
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


def inject_styles() -> None:
    if STYLES.exists():
        st.markdown(f"<style>{STYLES.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_head(title: str, text: str) -> None:
    """Titre de page et phrase qui dit à quoi elle sert."""
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    note_html = f'<p class="section-note">{note}</p>' if note else ""
    st.markdown(f'<div class="section-title">{title}</div>{note_html}', unsafe_allow_html=True)


def _badge(text: str, tone: str = "") -> str:
    return f'<span class="badge {tone}">{html.escape(str(text))}</span>'


def review_badge(status: str) -> str:
    tone = {"PENDING_REVIEW": "hot", "CONFIRMED_FRAUD": "bad", "FALSE_POSITIVE": "cool"}.get(status, "")
    return _badge(REVIEW_LABELS.get(status, status), tone)


def risk_dots(items: list[dict[str, Any]]) -> str:
    """Ligne de risque : un point par transaction, empilés par tranche de 2 points de score."""
    stacks: dict[int, int] = {}
    dots = []
    for item in sorted(items, key=lambda i: float((i.get("result") or {}).get("risk_score") or 0)):
        result = item.get("result") or {}
        score = min(100.0, max(0.0, float(result.get("risk_score") or 0)))
        hot = result.get("prediction") == "SUSPICIOUS"
        # Un score proche de 50 reste du bon côté de la limite.
        slot = max(26, int(score // 2)) if hot else min(23, int(score // 2))
        slot = min(49, slot)
        row = stacks.get(slot, 0)
        stacks[slot] = row + 1
        dots.append((slot, row, hot))
    step = 20 if max(stacks.values(), default=0) <= 14 else 9
    height = max(92, max(stacks.values(), default=0) * step + 34)
    marks = "".join(
        f'<b class="{"hot" if hot else ""}" style="left:{slot * 2 + 1}%;bottom:{row * step + 4}px"></b>'
        for slot, row, hot in dots
    )
    return (
        f'<div class="dots" role="img" aria-label="Répartition des transactions selon leur note de risque">'
        f'<div class="dots-plot" style="height:{height}px"><div class="dots-limit"><span>Limite d\'alerte : 50</span></div>{marks}</div>'
        '<div class="dots-axis"><span>0 : habituel</span><span>100 : très inhabituel</span></div></div>'
    )


def explain_score(prediction: str, score: Any, level: str) -> tuple[str, str]:
    """Titre et phrase simples pour une transaction."""
    if prediction == "SUSPICIOUS":
        title = "Ce paiement est à vérifier"
        if level == "CRITICAL":
            text = "Sa note est très au-dessus de la limite d'alerte : il ressemble fortement à des fraudes déjà connues."
        else:
            text = "Sa note dépasse la limite d'alerte, mais de peu : la vérification humaine est ici particulièrement utile."
        return title, text
    if level == "MEDIUM":
        return "Ce paiement est jugé normal, avec un léger doute", (
            "Sa note reste sous la limite d'alerte. Il présente quelques points inhabituels, sans déclencher de vérification."
        )
    return "Ce paiement est jugé normal", "Sa note est loin sous la limite d'alerte : il ressemble aux paiements habituels."


def verdict_card(detail: dict[str, Any]) -> None:
    """Fiche lisible : verdict, jauge, puis les informations utiles."""
    result = detail.get("result") or {}
    prediction = str(result.get("prediction") or "")
    level = str(result.get("risk_level") or "")
    score = float(result.get("risk_score") or 0)
    hot = prediction == "SUSPICIOUS"
    title, text = explain_score(prediction, score, level)
    tone = "hot" if hot else ""
    facts = [
        ("Note de risque", f"{score:.0f} sur 100"),
        ("Niveau", RISK_LABELS.get(level, level)),
        ("Montant", fmt_money(detail.get("amount"))),
        ("Reçu le", fmt_date(detail.get("created_at"))),
        ("Identifiant", str(detail.get("transaction_id") or "—")),
    ]
    dl = "".join(f"<div><dt>{k}</dt><dd>{html.escape(v)}</dd></div>" for k, v in facts)
    st.markdown(
        f'<div class="verdict {tone}"><h3>{title}</h3><p>{text}</p>'
        f'<div class="gauge {tone}"><u></u><i style="left:{min(98.0, max(2.0, score)):.1f}%"></i>'
        "<span>0</span><span>50, limite d'alerte</span><span>100</span></div>"
        f"<dl>{dl}</dl></div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=600, show_spinner=False)
def cached_explanation(transaction_id: str) -> dict[str, Any]:
    return get_client().get_explanation(transaction_id)


def why_card(transaction_id: str, prediction: str) -> None:
    """« Pourquoi cette note ? » : les éléments qui ont le plus pesé."""
    title = "Pourquoi cette alerte ?" if prediction == "SUSPICIOUS" else "Pourquoi cette note ?"
    try:
        with st.spinner("Recherche des raisons…"):
            data = cached_explanation(transaction_id)
    except ApiError:
        st.caption("L'explication n'est pas disponible pour le moment. Vous pouvez quand même décider.")
        return
    top = data.get("top_features") or []
    if not top:
        return
    biggest = max(abs(float(f["contribution"])) for f in top) or 1.0
    rows = []
    for f in top:
        up = f["direction"] == "increases_risk"
        name = "Montant du paiement" if f["feature"] == "Amount" else f"Indice anonyme {f['feature']}"
        width = max(3.0, abs(float(f["contribution"])) / biggest * 100)
        rows.append(
            f'<div class="row"><b>{html.escape(name)}</b><span><i class="{"up" if up else "down"}" style="width:{width:.0f}%"></i></span>'
            f'<em>{"fait monter la note" if up else "fait baisser la note"}</em></div>'
        )
    st.markdown(
        f'<div class="why"><h4>{title}</h4><p>Les {len(top)} éléments qui ont le plus pesé, parmi {data.get("total_features")}. '
        f'Plus la barre est longue, plus l\'élément a compté.</p>{"".join(rows)}'
        "<p>Les indices V1 à V28 sont anonymes : on sait qu'ils ont pesé, pas ce qu'ils représentent.</p></div>",
        unsafe_allow_html=True,
    )


def show_api_error(exc: ApiError) -> None:
    details = ""
    if exc.details:
        lines = [f"{html.escape(str(d.get('field', '?')))} : {html.escape(str(d.get('message', '')))}" for d in exc.details[:8]]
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
        hint = "<br/>Vérifiez que les services sont démarrés : <code>docker compose ps</code> doit afficher « healthy »."
    st.markdown(
        f'<div class="message hot"><strong>La demande a échoué{status}{code}</strong><br/>{html.escape(str(exc.message))}{details}{hint}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, hint: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br/><span class="note-muted">{hint}</span></div>',
        unsafe_allow_html=True,
    )


def success_banner(message: str) -> None:
    st.markdown(f'<div class="message"><strong>{message}</strong></div>', unsafe_allow_html=True)


def warn_banner(message: str) -> None:
    st.markdown(f'<div class="message hot">{message}</div>', unsafe_allow_html=True)


def kpi_row(cards: list[dict[str, str]]) -> None:
    """Bandeau de chiffres. ``tone`` : "hot" (à vérifier), "cool" (normal) ou vide."""
    cells = "".join(
        f'<div class="{card.get("tone", "")}"><strong>{card["value"]}</strong><span>{card["label"]}</span>'
        f'<small>{card.get("hint", "")}</small></div>'
        for card in cards
    )
    st.markdown(f'<div class="figures">{cells}</div>', unsafe_allow_html=True)


def health_strip(health: dict[str, Any] | None) -> None:
    parts = {"api": "le serveur", "detection_engine": "le modèle d'analyse", "database": "la base de données"}
    down = [label for key, label in parts.items() if ((health or {}).get(key) or {}).get("status") != "up"]
    if down:
        st.markdown(f'<p class="health down">Ne répond pas : {", ".join(down)}.</p>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<p class="health"><b>Tout fonctionne :</b> le serveur, le modèle d\'analyse et la base de données répondent.</p>',
            unsafe_allow_html=True,
        )


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def fmt_money(value: Any) -> str:
    try:
        return f"{float(value):,.2f}".replace(",", " ").replace(".", ",")
    except (TypeError, ValueError):
        return "—"


def fmt_date(value: Any) -> str:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return "—"
    return moment.strftime("%d/%m/%Y à %H:%M") + " (UTC)"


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


TABLE_COLUMNS = {
    "Note de risque": st.column_config.ProgressColumn(
        "Note de risque", min_value=0, max_value=100, format="%.0f", color="#c4b5ff", help="De 0 à 100. Alerte à partir de 50."
    ),
    "Montant": st.column_config.NumberColumn("Montant", format="%.2f"),
}


def transactions_table_rows(items: list[dict[str, Any]], *, include_wait: bool = False) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        result = item.get("result") or {}
        review = item.get("review") or {}
        row = {
            "Identifiant": item.get("transaction_id"),
            "Note de risque": result.get("risk_score"),
            "Avis du modèle": PREDICTION_LABELS.get(result.get("prediction", ""), result.get("prediction")),
            "Montant": item.get("amount"),
            "Décision humaine": REVIEW_LABELS.get(review.get("status", ""), review.get("status")),
            "Reçu le": fmt_date(item.get("created_at")),
        }
        if include_wait:
            row["Attend depuis"] = wait_label(item.get("created_at"))
        rows.append(row)
    return rows


def transactions_table(items: list[dict[str, Any]], *, include_wait: bool = False) -> None:
    st.dataframe(
        transactions_table_rows(items, include_wait=include_wait),
        width="stretch",
        hide_index=True,
        column_config=TABLE_COLUMNS,
    )


def render_transaction_detail(detail: dict[str, Any]) -> None:
    review = detail.get("review") or {}
    verdict_card(detail)
    why_card(str(detail.get("transaction_id")), str((detail.get("result") or {}).get("prediction") or ""))
    line = f"Décision humaine : {review_badge(str(review.get('status') or ''))}"
    if review.get("comment"):
        line += f" par {html.escape(str(review.get('reviewer_id') or '—'))} : « {html.escape(str(review['comment']))} »"
    st.markdown(f"<p>{line}</p>", unsafe_allow_html=True)
    history = detail.get("review_history") or []
    if history:
        with st.expander("Voir toutes les décisions sur ce paiement"):
            st.dataframe(
                [
                    {
                        "Avant": REVIEW_LABELS.get(h.get("from_status", ""), h.get("from_status")),
                        "Après": REVIEW_LABELS.get(h.get("to_status", ""), h.get("to_status")),
                        "Vérifié par": h.get("reviewer_id"),
                        "Raison": h.get("comment"),
                        "Date": fmt_date(h.get("at")),
                    }
                    for h in history
                ],
                width="stretch",
                hide_index=True,
            )
    with st.expander("Données techniques (V1 à V28)"):
        st.caption(
            "Ces valeurs ont été rendues anonymes par la source des données pour protéger les clients. "
            "On ne peut donc pas dire ce que chacune représente."
        )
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
