"""Page Tableau de bord — ce que le système a trouvé."""

from __future__ import annotations

import json
import time

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.charts import (
    activity_chart,
    decisions_bar,
    risk_levels_horizontal,
    score_distribution,
    verdict_donut,
)
from app.components.ui import (
    cached_health,
    cached_operational,
    cached_risk,
    cached_timeseries,
    cached_transactions,
    empty_state,
    fmt_int,
    health_strip,
    kpi_row,
    page_head,
    render_transaction_detail,
    risk_dots,
    section,
    show_api_error,
    transactions_table,
)

DOTS_LIMIT = 100


def _hero(total: int, suspicious: int, items: list[dict]) -> None:
    plural = "s" if suspicious > 1 else ""
    title = (
        f"{fmt_int(suspicious)} paiement{plural} à vérifier sur {fmt_int(total)}"
        if suspicious
        else f"Aucun paiement suspect sur {fmt_int(total)}"
    )
    scope = "Chaque point est un paiement."
    if total > len(items):
        scope = f"Chaque point est un paiement ; seuls les {len(items)} derniers sont dessinés."
    st.markdown(
        f'<div class="stage"><h1>{title}</h1>'
        f"<p>{scope} Plus il est à droite, plus il ressemble à une fraude connue.</p>{risk_dots(items)}</div>",
        unsafe_allow_html=True,
    )


def render_dashboard() -> None:
    try:
        operational = cached_operational("{}")
        risk = cached_risk("{}")
        series = cached_timeseries(json.dumps({"bucket": "hour"}))
        recent = cached_transactions(
            json.dumps({"limit": DOTS_LIMIT, "offset": 0, "sort": "created_at_desc"}, sort_keys=True)
        )
    except ApiError as exc:
        page_head("Tableau de bord", "Les résultats s'affichent ici dès que le serveur répond.")
        show_api_error(exc)
        st.stop()

    total = int(operational.get("total_received") or 0)
    items = recent.get("items") or []
    if total == 0:
        page_head("Tableau de bord", "Ce que le système a trouvé dans les paiements reçus.")
        empty_state(
            "Aucun paiement reçu pour l'instant",
            "Envoyez les 30 paiements d'exemple : <code>docker compose exec api python scripts/send_diverse_transactions.py</code>",
        )
        return

    _hero(total, int(operational.get("suspicious_analysis") or 0), items)

    kpi_row(
        [
            {"label": "jugés normaux", "value": fmt_int(operational.get("normal_analysis")), "hint": "Note sous 50", "tone": "cool"},
            {"label": "attendent une décision", "value": fmt_int(operational.get("pending_review")), "hint": "Une personne doit les vérifier", "tone": "hot"},
            {"label": "fraudes confirmées", "value": fmt_int(operational.get("confirmed_fraud")), "hint": "Par une personne"},
            {"label": "fausses alertes", "value": fmt_int(operational.get("false_positive")), "hint": "Signalés à tort par le modèle"},
        ]
    )
    pages = st.session_state.get("pages") or {}
    if pages and int(operational.get("pending_review") or 0):
        st.page_link(pages["alertes"], label="Vérifier les alertes en attente", icon=":material/notifications:")

    config = {"displayModeBar": False}
    left, right = st.columns(2, gap="large")
    with left:
        section("Avis du modèle", "Part des paiements normaux et à vérifier.")
        st.plotly_chart(
            verdict_donut(operational.get("normal_analysis"), operational.get("suspicious_analysis")), width="stretch", config=config
        )
        section("Vérification humaine", "Où en sont les décisions.")
        st.plotly_chart(
            decisions_bar(
                {
                    "PENDING_REVIEW": operational.get("pending_review"),
                    "CONFIRMED_FRAUD": operational.get("confirmed_fraud"),
                    "FALSE_POSITIVE": operational.get("false_positive"),
                    "NOT_REQUIRED": operational.get("not_required"),
                }
            ),
            width="stretch",
            config=config,
        )
    with right:
        section("Activité par heure", "Paiements reçus, et part à vérifier (heure UTC).")
        st.plotly_chart(activity_chart(series.get("points") or []), width="stretch", config=config)
        section("Niveaux de risque", "Combien de paiements dans chaque niveau.")
        st.plotly_chart(risk_levels_horizontal(operational.get("by_risk_level") or {}), width="stretch", config=config)
    if risk.get("histogram"):
        section("Répartition des notes", "Tous les paiements reçus, classés par note de risque.")
        st.plotly_chart(score_distribution(risk["histogram"]), width="stretch", config=config)

    section("Derniers paiements", "Choisissez un paiement sous le tableau pour comprendre sa note.")
    transactions_table(items[:20])
    ids = [i.get("transaction_id") for i in items[:20] if i.get("transaction_id")]
    selected = st.selectbox("Paiement à expliquer", options=ids, index=None, placeholder="Choisir un identifiant")
    if selected:
        try:
            detail = get_client().get_transaction(selected)
        except ApiError as exc:
            show_api_error(exc)
        else:
            render_transaction_detail(detail)

    st.divider()
    try:
        health_strip(cached_health())
    except ApiError:
        health_strip(None)
    if st.toggle("Actualiser toutes les 8 secondes", value=False):
        time.sleep(8)
        st.cache_data.clear()
        st.rerun()
