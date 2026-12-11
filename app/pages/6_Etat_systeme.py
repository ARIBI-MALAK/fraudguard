"""État du système — santé API, modèle et MongoDB."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import empty_state, page_setup, show_api_error
from src.config import get_settings

page_setup("État du système", "Vérification de l'API, du modèle chargé et de MongoDB.")

settings = get_settings()
st.markdown(
    f"- **URL API** : `{settings.api_base_url}`\n"
    f"- **Base MongoDB configurée** : `{settings.mongodb_db_name}`\n"
    f"- **Collection** : `{settings.mongodb_collection}`\n"
    f"- **Dossier modèle** : `{settings.model_dir}`"
)

if st.button("Interroger GET /health", use_container_width=True):
    st.cache_data.clear()

try:
    started = datetime.now(timezone.utc)
    health = get_client().health()
    latency_ms = (datetime.now(timezone.utc) - started).total_seconds() * 1000
except ApiError as exc:
    show_api_error(exc)
    empty_state("API injoignable", "Démarrez uvicorn puis réessayez.")
    st.stop()

status = health.get("status")
if status == "ok":
    st.markdown('<div class="ok-banner"><strong>Statut global : OK</strong></div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="error-banner"><strong>Statut global : INDISPONIBLE</strong></div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
model = health.get("model") or {}
mongo = health.get("mongodb") or {}
c1.metric("Modèle", str(model.get("status", "?")).upper())
c2.metric("MongoDB", str(mongo.get("status", "?")).upper())
c3.metric("Latence health", f"{latency_ms:.0f} ms")

st.subheader("Détails")
st.json(health)
st.caption(
    "Le Dashboard n'accède jamais directement à MongoDB ni au dataset. "
    "Documentation API : docs/API.md · Swagger : /docs"
)
