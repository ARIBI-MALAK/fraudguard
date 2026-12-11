"""Tester une transaction via POST /predict."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import page_setup, prediction_badge, risk_badge, show_api_error
from api.schemas import MODEL_FEATURES

page_setup(
    "Tester une transaction",
    "Envoie une transaction à l'API, affiche la décision et l'enregistre dans MongoDB.",
)

st.markdown(
    '<p class="note-muted">Renseignez V1–V28 et Amount. Le champ Time est optionnel et ignoré. '
    "Class et tout autre champ sont refusés par l'API.</p>",
    unsafe_allow_html=True,
)

with st.form("predict_form"):
    tid = st.text_input("Identifiant de transaction (optionnel)", value=f"demo-{uuid.uuid4().hex[:8]}")
    amount = st.number_input("Amount", min_value=0.0, value=12.5, step=0.5)
    preset = st.selectbox(
        "Préréglage des features V1–V28",
        options=["Zéros", "Faible bruit", "Personnalisé (avancé)"],
    )
    include_time = st.checkbox("Inclure Time (ignoré par le modèle)", value=False)
    time_value = st.number_input("Time", value=0.0, disabled=not include_time)

    advanced = {}
    if preset == "Personnalisé (avancé)":
        st.caption("Saisissez des valeurs numériques pour chaque feature.")
        cols = st.columns(4)
        for i, name in enumerate(MODEL_FEATURES[:-1]):
            with cols[i % 4]:
                advanced[name] = st.number_input(name, value=0.0, key=f"feat_{name}")

    submitted = st.form_submit_button("Scorer la transaction", use_container_width=True)

if submitted:
    body = {name: 0.0 for name in MODEL_FEATURES}
    body["Amount"] = float(amount)
    if preset == "Faible bruit":
        for i, name in enumerate(MODEL_FEATURES[:-1], start=1):
            body[name] = ((i % 7) - 3) * 0.01
    elif preset == "Personnalisé (avancé)":
        body.update(advanced)
        body["Amount"] = float(amount)
    if tid.strip():
        body["transaction_id"] = tid.strip()
    if include_time:
        body["Time"] = float(time_value)

    try:
        result = get_client().predict(body)
    except ApiError as exc:
        show_api_error(exc)
    else:
        st.markdown('<div class="ok-banner"><strong>Prédiction enregistrée</strong></div>', unsafe_allow_html=True)
        st.markdown(
            f"{prediction_badge(result.get('prediction', ''))} {risk_badge(result.get('risk_level', ''))}",
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score de risque", result.get("risk_score"))
        m2.metric("Décision", result.get("prediction"))
        m3.metric("Score modèle", f"{result.get('model_score'):.6f}" if result.get("model_score") is not None else "—")
        m4.metric("Seuil", result.get("decision_threshold"))
        st.json(result)
        st.caption(result.get("note") or "")
