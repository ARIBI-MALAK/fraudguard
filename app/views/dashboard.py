"""Page Dashboard — surveillance opérationnelle en direct."""

from __future__ import annotations

import json
import time

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.charts import (
    activity_area_chart,
    analysis_donut,
    decisions_stacked,
    risk_levels_horizontal,
    score_distribution,
)
from app.components.ui import (
    cached_health,
    cached_operational,
    cached_risk,
    cached_timeseries,
    cached_transactions,
    empty_state,
    fmt_int,
    health_strip,
    kpi_row,
    render_transaction_detail,
    show_api_error,
    transactions_table_rows,
    week_start_utc,
)


def render_dashboard() -> None:
    auto = st.toggle("Actualisation automatique (8 s)", value=False)
    week_from = week_start_utc().isoformat()

    health = None
    try:
        health = cached_health()
    except ApiError:
        health = None
    health_strip(health)

    try:
        operational = cached_operational("{}")
        risk = cached_risk("{}")
        series = cached_timeseries(json.dumps({"bucket": "hour"}))
        recent = cached_transactions(
            json.dumps(
                {
                    "limit": 20,
                    "offset": 0,
                    "sort": "created_at_desc",
                    "from": week_from,
                },
                sort_keys=True,
            )
        )
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    kpi_row(
        [
            {"label": "Total reçues", "value": fmt_int(operational.get("total_received")), "hint": "Via API", "tone": "kpi-total"},
            {"label": "Normales", "value": fmt_int(operational.get("normal_analysis")), "hint": "Analyse auto", "tone": "kpi-ok"},
            {"label": "Suspectes", "value": fmt_int(operational.get("suspicious_analysis")), "hint": "Analyse auto", "tone": "kpi-warn"},
            {"label": "En attente", "value": fmt_int(operational.get("pending_review")), "hint": "Review", "tone": "kpi-warn"},
            {"label": "Fraudes confirmées", "value": fmt_int(operational.get("confirmed_fraud")), "hint": "Validation humaine", "tone": "kpi-danger"},
            {"label": "Faux positifs", "value": fmt_int(operational.get("false_positive")), "hint": "Validation humaine", "tone": "kpi-ok"},
        ]
    )

    if int(operational.get("total_received") or 0) == 0:
        empty_state("Aucune transaction", "")
    else:
        st.markdown('<div class="section-title">Pilotage de surveillance</div>', unsafe_allow_html=True)
        points = series.get("points") or []
        if points:
            st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
            st.plotly_chart(activity_area_chart(points), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
            st.plotly_chart(
                analysis_donut(
                    int(operational.get("normal_analysis") or 0),
                    int(operational.get("suspicious_analysis") or 0),
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
            st.plotly_chart(
                risk_levels_horizontal(operational.get("by_risk_level") or {}),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
            st.plotly_chart(
                decisions_stacked(
                    {
                        "PENDING_REVIEW": int(operational.get("pending_review") or 0),
                        "CONFIRMED_FRAUD": int(operational.get("confirmed_fraud") or 0),
                        "FALSE_POSITIVE": int(operational.get("false_positive") or 0),
                        "NOT_REQUIRED": int(operational.get("not_required") or 0),
                    }
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

        if risk.get("histogram"):
            st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
            st.plotly_chart(
                score_distribution(risk["histogram"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Dernières transactions</div>', unsafe_allow_html=True)
    items = recent.get("items") or []
    if not items:
        empty_state("Aucune transaction cette semaine", "")
    else:
        st.dataframe(transactions_table_rows(items), use_container_width=True, hide_index=True)
        ids = [i.get("transaction_id") for i in items if i.get("transaction_id")]
        selected = st.selectbox("Consulter le détail", options=["(aucun)"] + ids)
        if selected and selected != "(aucun)":
            try:
                detail = get_client().get_transaction(selected)
            except ApiError as exc:
                show_api_error(exc)
            else:
                render_transaction_detail(detail)

    if auto:
        time.sleep(8)
        st.cache_data.clear()
        st.rerun()
