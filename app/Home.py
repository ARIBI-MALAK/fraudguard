"""Point d'entrée FraudGuard — navigation à 4 pages."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from app.components.ui import inject_styles, page_setup
from app.views.dashboard import render_dashboard
from app.views.dataset_analyzer import render_dataset_analyzer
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


def _dataset_analyzer_page() -> None:
    page_setup("Dataset Analyzer")
    render_dataset_analyzer()


st.set_page_config(
    page_title="FraudGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="sidebar-logo">FG</div>
          <div>
            <div class="brand-mark">FraudGuard</div>
            <div class="brand-sub">Surveillance financière</div>
          </div>
        </div>
        <div class="sidebar-divider"></div>
        """,
        unsafe_allow_html=True,
    )

nav = st.navigation(
    [
        st.Page(_dashboard_page, title="Dashboard", icon="📊", default=True),
        st.Page(_review_page, title="Review", icon="🔍"),
        st.Page(_historique_page, title="Historique", icon="📁"),
        st.Page(_dataset_analyzer_page, title="Dataset Analyzer", icon="📑"),
    ]
)
nav.run()
