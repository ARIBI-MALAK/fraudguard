"""Alertes et transactions suspectes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.client.api_client import ApiError
from app.components.ui import (
    cached_overview,
    cached_transactions,
    empty_state,
    kpi_row,
    page_setup,
    prediction_badge,
    risk_badge,
    show_api_error,
)

page_setup(
    "Alertes & Fraudes",
    "Transactions signalées comme suspectes ou à risque élevé. SUSPECTE ≠ fraude confirmée.",
)

st.warning(
    "Cette vue filtre les décisions du modèle. Aucun statut manuel de traitement n'est géré en Phase 6. "
    "Les alertes dérivent de `prediction=SUSPICIOUS` et des niveaux HIGH / CRITICAL."
)

filtre = st.radio(
    "Périmètre des alertes",
    options=["Suspectes uniquement", "HIGH et CRITICAL", "CRITICAL seulement"],
    horizontal=True,
)

try:
    overview = cached_overview("{}")
except ApiError as exc:
    show_api_error(exc)
    st.stop()

by_level = overview.get("by_risk_level") or {}
kpi_row(
    [
        {"label": "Suspectes", "value": str(overview.get("suspicious_count", 0)), "hint": "prediction = SUSPICIOUS"},
        {"label": "Élevé", "value": str(by_level.get("HIGH", 0)), "hint": "risk_level = HIGH"},
        {"label": "Critique", "value": str(by_level.get("CRITICAL", 0)), "hint": "risk_level = CRITICAL"},
        {"label": "Taux suspect", "value": f"{100 * overview.get('suspicious_rate', 0):.1f} %", "hint": "Sur le volume total"},
    ]
)

try:
    if filtre == "Suspectes uniquement":
        data = cached_transactions(json.dumps({"prediction": "SUSPICIOUS", "sort": "risk_score_desc", "limit": 50}, sort_keys=True))
        items = data.get("items") or []
        total = data.get("total") or 0
    elif filtre == "CRITICAL seulement":
        data = cached_transactions(json.dumps({"risk_level": "CRITICAL", "sort": "risk_score_desc", "limit": 50}, sort_keys=True))
        items = data.get("items") or []
        total = data.get("total") or 0
    else:
        high = cached_transactions(json.dumps({"risk_level": "HIGH", "sort": "risk_score_desc", "limit": 50}, sort_keys=True))
        crit = cached_transactions(json.dumps({"risk_level": "CRITICAL", "sort": "risk_score_desc", "limit": 50}, sort_keys=True))
        items = (crit.get("items") or []) + (high.get("items") or [])
        items.sort(key=lambda x: (x.get("result") or {}).get("risk_score") or 0, reverse=True)
        total = (crit.get("total") or 0) + (high.get("total") or 0)
except ApiError as exc:
    show_api_error(exc)
    st.stop()

st.caption(f"{total} alerte(s) dans le périmètre sélectionné")
if not items:
    empty_state("Aucune alerte", "Aucune transaction ne correspond à ce filtre pour le moment.")
    st.stop()

for item in items:
    result = item.get("result") or {}
    st.markdown(
        f"{prediction_badge(result.get('prediction', ''))} {risk_badge(result.get('risk_level', ''))} "
        f"**{item.get('transaction_id')}** · score {result.get('risk_score')} · "
        f"montant {item.get('amount')} · {item.get('created_at')}",
        unsafe_allow_html=True,
    )
