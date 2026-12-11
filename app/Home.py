"""Point d'entrée FraudGuard — navigation à 3 pages."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from app.components.ui import inject_styles, page_setup
from app.views.dashboard import render_dashboard
from app.views.historique import render_historique
from app.views.review import render_review


def _dashboard_page() -> None:
    page_setup("Dashboard")
    render_dashboard()


def _review_page() -> None:
    page_setup("Review")
    render_review()


def _historique_page() -> None:
    page_setup("Historique")
    render_historique()


st.set_page_config(
    page_title="FraudGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

nav = st.navigation(
    {
        "FraudGuard": [
            st.Page(_dashboard_page, title="Dashboard", icon="📊", default=True),
            st.Page(_review_page, title="Review", icon="🔍"),
            st.Page(_historique_page, title="Historique", icon="📁"),
        ]
    }
)
nav.run()
