"""Analyse des risques — distributions et nuages de points."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.client.api_client import ApiError
from app.components.charts import amount_vs_risk_scatter, histogram_chart, risk_level_pie
from app.components.ui import empty_state, kpi_row, page_setup, show_api_error, cached_risk

page_setup("Analyse des risques", "Distributions des scores et relation montant / risque.")

try:
    data = cached_risk("{}")
except ApiError as exc:
    show_api_error(exc)
    st.stop()

sample = data.get("sample_size", 0)
if sample == 0:
    empty_state("Pas encore de données d'analyse", "Scorez des transactions pour construire les distributions.")
    st.stop()

by_pred = data.get("by_prediction") or {}
kpi_row(
    [
        {"label": "Échantillon", "value": str(sample), "hint": "Scores inclus dans l'histogramme"},
        {"label": "Normales", "value": str(by_pred.get("NORMAL", 0)), "hint": "Décision NORMAL"},
        {"label": "Suspectes", "value": str(by_pred.get("SUSPICIOUS", 0)), "hint": "Décision SUSPICIOUS"},
        {"label": "Points scatter", "value": str(data.get("scatter_size", 0)), "hint": "Plafond 500 points"},
    ]
)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(histogram_chart(data.get("histogram") or []), use_container_width=True)
with c2:
    counts = {k: (v or {}).get("count", 0) for k, v in (data.get("by_risk_level") or {}).items()}
    st.plotly_chart(risk_level_pie(counts), use_container_width=True)

st.plotly_chart(amount_vs_risk_scatter(data.get("amount_vs_risk") or []), use_container_width=True)

st.subheader("Moyennes par niveau de risque")
rows = []
for level, stats in (data.get("by_risk_level") or {}).items():
    rows.append(
        {
            "Niveau": level,
            "Effectif": (stats or {}).get("count", 0),
            "Montant moyen": (stats or {}).get("avg_amount"),
            "Score moyen": (stats or {}).get("avg_risk_score"),
        }
    )
st.dataframe(rows, use_container_width=True, hide_index=True)
st.caption("Le score de risque n'est pas une probabilité calibrée de fraude.")
