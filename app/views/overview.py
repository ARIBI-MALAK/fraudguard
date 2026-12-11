"""Contenu de la page Vue d'ensemble."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import streamlit as st

from app.client.api_client import ApiError
from app.components.charts import risk_level_pie, timeseries_chart
from app.components.ui import (
    cached_health,
    cached_overview,
    cached_timeseries,
    cached_transactions,
    empty_state,
    kpi_row,
    prediction_badge,
    risk_badge,
    show_api_error,
)


def render_overview() -> None:
    st.info(
        "FraudGuard s'appuie exclusivement sur l'API FastAPI. "
        "Le score de risque (0-100) est un indicateur de triage, pas une probabilité de fraude. "
        "Une décision SUSPECTE signifie un risque élevé estimé, non une fraude confirmée."
    )

    try:
        health = cached_health()
        overview = cached_overview("{}")
        series = cached_timeseries(json.dumps({"bucket": "hour"}))
        recent = cached_transactions(json.dumps({"limit": 8, "sort": "created_at_desc"}))
    except ApiError as exc:
        show_api_error(exc)
        return

    model = health.get("model", {})
    mongo = health.get("mongodb", {})
    if health.get("status") != "ok":
        st.markdown(
            '<div class="error-banner"><strong>Système dégradé</strong><br/>'
            f"Modèle : {model.get('status', '?')} · MongoDB : {mongo.get('status', '?')}</div>",
            unsafe_allow_html=True,
        )
    else:
        detail = model.get("detail") or {}
        st.markdown(
            '<div class="ok-banner"><strong>Système opérationnel</strong><br/>'
            f"Modèle {detail.get('name', '—')} {detail.get('version', '')} · "
            f"base {(mongo.get('detail') or {}).get('database', '—')}</div>",
            unsafe_allow_html=True,
        )

    total = overview.get("total_transactions", 0)
    suspicious = overview.get("suspicious_count", 0)
    rate = overview.get("suspicious_rate", 0.0) * 100
    avg_score = overview.get("avg_risk_score")
    kpi_row(
        [
            {"label": "Transactions", "value": f"{total:,}".replace(",", " "), "hint": "Volume total enregistré"},
            {"label": "Suspectes", "value": f"{suspicious:,}".replace(",", " "), "hint": f"Taux {rate:.1f} %"},
            {"label": "Score moyen", "value": "—" if avg_score is None else f"{avg_score:.1f}", "hint": "Échelle 0-100"},
            {
                "label": "Niveau critique",
                "value": str((overview.get("by_risk_level") or {}).get("CRITICAL", 0)),
                "hint": "Transactions en CRITICAL",
            },
        ]
    )

    if total == 0:
        empty_state(
            "Aucune transaction enregistrée pour le moment",
            "Utilisez la page « Tester une transaction » ou appelez POST /predict pour peupler l'historique.",
        )
        return

    left, right = st.columns((1.6, 1))
    with left:
        points = series.get("points") or []
        if points:
            st.plotly_chart(timeseries_chart(points), use_container_width=True)
        else:
            empty_state("Pas encore de série temporelle", "Les buckets apparaîtront dès que des transactions seront horodatées.")
    with right:
        st.plotly_chart(risk_level_pie(overview.get("by_risk_level") or {}), use_container_width=True)

    st.subheader("Dernières transactions")
    rows = []
    for item in recent.get("items") or []:
        result = item.get("result") or {}
        rows.append(
            {
                "Identifiant": item.get("transaction_id"),
                "Horodatage (UTC)": item.get("created_at"),
                "Montant": item.get("amount"),
                "Décision": result.get("prediction"),
                "Score": result.get("risk_score"),
                "Niveau": result.get("risk_level"),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)
    for item in (recent.get("items") or [])[:5]:
        result = item.get("result") or {}
        st.markdown(
            f"{prediction_badge(result.get('prediction', ''))} {risk_badge(result.get('risk_level', ''))} "
            f"`{item.get('transaction_id')}` · score {result.get('risk_score')} · montant {item.get('amount')}",
            unsafe_allow_html=True,
        )
    st.caption(f"Dernière actualisation : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
