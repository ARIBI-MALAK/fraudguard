"""Point d'entrée FraudGuard — navigation à 5 pages."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from app.components.ui import inject_styles
from app.views.accueil import render_accueil
from app.views.dashboard import render_dashboard
from app.views.dataset_analyzer import render_dataset_analyzer
from app.views.historique import render_historique
from app.views.review import render_review

# Adresse du guide vue depuis le navigateur (peut être remplacée par le lien public).
GUIDE_URL = os.getenv("GUIDE_URL", "http://127.0.0.1:8000/guide")

# Dépôt Git de l'équipe : la page liste les branches de chaque membre.
BRANCHES_URL = os.getenv("BRANCHES_URL", "https://github.com/ARIBI-MALAK/fraudguard/branches/all")

# Affichés en permanence dans la barre latérale.
SUPERVISOR = "M. Bakkaliyedri Othman"
TEAM = ("Malak Aribi", "Oumaima Amtot", "Aicha Benabdelhanine", "Mohtada Yacour", "Badr Ilala")

st.set_page_config(
    page_title="FraudGuard",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()
st.logo(str(Path(__file__).parent / "static" / "logo.svg"), size="large")

PAGES = {
    "accueil": st.Page(render_accueil, title="Accueil", icon=":material/home:", url_path="accueil", default=True),
    "dashboard": st.Page(render_dashboard, title="Tableau de bord", icon=":material/monitoring:", url_path="tableau-de-bord"),
    "alertes": st.Page(render_review, title="Alertes à vérifier", icon=":material/notifications:", url_path="alertes"),
    "historique": st.Page(render_historique, title="Historique", icon=":material/history:", url_path="historique"),
    "fichier": st.Page(render_dataset_analyzer, title="Analyser un fichier", icon=":material/upload_file:", url_path="fichier"),
}
# Permet aux pages de créer des liens entre elles.
st.session_state["pages"] = PAGES
st.session_state["guide_url"] = GUIDE_URL

nav = st.navigation(list(PAGES.values()))

with st.sidebar:
    st.markdown(
        '<div class="side-key">'
        '<p><i style="background:#a08bff"></i>Violet : paiement jugé normal</p>'
        '<p><i style="background:#ff8a3d"></i>Orange : paiement à vérifier</p>'
        f'<a class="side-guide" href="{GUIDE_URL}" target="_blank" rel="noopener">Ouvrir le guide du projet</a>'
        "</div>"
        f'<div class="side-team"><small>Encadrant</small><b>{SUPERVISOR}</b>'
        f'<small>Équipe</small>{"".join(f"<span>{name}</span>" for name in TEAM)}'
        f'<a href="{BRANCHES_URL}" target="_blank" rel="noopener">Voir les branches Git</a></div>',
        unsafe_allow_html=True,
    )

nav.run()
