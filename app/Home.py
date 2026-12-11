"""Point d'entrée du Dashboard FraudGuard (Streamlit)."""

from __future__ import annotations

import app.path_setup  # noqa: F401

from app.components.ui import page_setup
from app.views.overview import render_overview

page_setup(
    "Vue d'ensemble",
    "Pilotage en temps réel des décisions du modèle de détection de fraude.",
)
render_overview()
