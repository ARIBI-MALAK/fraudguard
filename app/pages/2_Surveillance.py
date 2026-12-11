"""Surveillance des transactions — historique filtrable."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import (
    PREDICTION_LABELS,
    RISK_LABELS,
    cached_transactions,
    empty_state,
    page_setup,
    prediction_badge,
    risk_badge,
    show_api_error,
)

page_setup("Surveillance des transactions", "Historique paginé des transactions scorées et stockées.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    prediction = st.selectbox("Décision", options=["(toutes)", "NORMAL", "SUSPICIOUS"], index=0)
with c2:
    risk_level = st.selectbox("Niveau de risque", options=["(tous)", "LOW", "MEDIUM", "HIGH", "CRITICAL"], index=0)
with c3:
    sort = st.selectbox(
        "Tri",
        options=["created_at_desc", "created_at_asc", "risk_score_desc", "risk_score_asc", "amount_desc", "amount_asc"],
        format_func=lambda s: {
            "created_at_desc": "Plus récentes",
            "created_at_asc": "Plus anciennes",
            "risk_score_desc": "Score ↓",
            "risk_score_asc": "Score ↑",
            "amount_desc": "Montant ↓",
            "amount_asc": "Montant ↑",
        }[s],
    )
with c4:
    limit = st.slider("Résultats par page", min_value=10, max_value=100, value=25, step=5)

c5, c6, c7 = st.columns(3)
with c5:
    q = st.text_input("Recherche d'identifiant", placeholder="ex. tx-0001")
with c6:
    min_score = st.number_input("Score min.", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
with c7:
    max_score = st.number_input("Score max.", min_value=0.0, max_value=100.0, value=100.0, step=1.0)

offset = st.number_input("Offset", min_value=0, value=0, step=limit)

params = {
    "limit": int(limit),
    "offset": int(offset),
    "sort": sort,
    "q": q or None,
    "prediction": None if prediction.startswith("(") else prediction,
    "risk_level": None if risk_level.startswith("(") else risk_level,
    "min_risk_score": float(min_score) if min_score > 0 else None,
    "max_risk_score": float(max_score) if max_score < 100 else None,
}

try:
    data = cached_transactions(json.dumps(params, sort_keys=True))
except ApiError as exc:
    show_api_error(exc)
    st.stop()

total = data.get("total", 0)
items = data.get("items") or []
st.caption(f"{total} transaction(s) correspondent aux filtres · affichage de {len(items)} ligne(s)")

if total == 0:
    empty_state("Aucun résultat", "Élargissez les filtres ou scorez de nouvelles transactions.")
    st.stop()

rows = []
for item in items:
    result = item.get("result") or {}
    rows.append(
        {
            "Identifiant": item.get("transaction_id"),
            "UTC": item.get("created_at"),
            "Montant": item.get("amount"),
            "Décision": PREDICTION_LABELS.get(result.get("prediction", ""), result.get("prediction")),
            "Score": result.get("risk_score"),
            "Niveau": RISK_LABELS.get(result.get("risk_level", ""), result.get("risk_level")),
            "Modèle": f"{(item.get('model') or {}).get('name')} {(item.get('model') or {}).get('version')}",
        }
    )
st.dataframe(rows, use_container_width=True, hide_index=True)

st.subheader("Détail d'une transaction")
ids = [item.get("transaction_id") for item in items]
selected = st.selectbox("Sélectionner un identifiant", options=ids)
if selected:
    try:
        detail = get_client().get_transaction(selected)
    except ApiError as exc:
        show_api_error(exc)
    else:
        result = detail.get("result") or {}
        st.markdown(
            f"{prediction_badge(result.get('prediction', ''))} {risk_badge(result.get('risk_level', ''))}",
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score de risque", result.get("risk_score"))
        m2.metric("Montant", detail.get("amount"))
        m3.metric("Score modèle", f"{result.get('model_score'):.6f}" if result.get("model_score") is not None else "—")
        m4.metric("Seuil", result.get("decision_threshold"))
        with st.expander("Features envoyées au modèle (V1–V28, Amount)"):
            st.json(detail.get("transaction") or {})
