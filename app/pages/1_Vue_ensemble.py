"""Page Vue d'ensemble (même contenu que la page d'accueil)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.ui import page_setup
from app.views.overview import render_overview

page_setup(
    "Vue d'ensemble",
    "Pilotage en temps réel des décisions du modèle de détection de fraude.",
)
render_overview()
