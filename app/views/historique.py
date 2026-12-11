"""Page Historique — transactions opérationnelles et décisions humaines."""

from __future__ import annotations

import json
from datetime import date

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import (
    REVIEW_LABELS,
    cached_review_history,
    cached_transactions,
    empty_state,
    fmt_int,
    render_transaction_detail,
    show_api_error,
    transactions_table_rows,
)


def render_historique() -> None:
    tab_tx, tab_decisions = st.tabs(["Transactions", "Décisions humaines"])

    with tab_tx:
        _render_transactions()
    with tab_decisions:
        _render_decisions()


def _render_transactions() -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        prediction = st.selectbox("Analyse", ["(toutes)", "NORMAL", "SUSPICIOUS"], key="hist_pred")
    with c2:
        risk_level = st.selectbox(
            "Niveau de risque",
            ["(tous)", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
            key="hist_risk",
        )
    with c3:
        review_status = st.selectbox(
            "Validation",
            ["(tous)", "PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NOT_REQUIRED"],
            format_func=lambda x: REVIEW_LABELS.get(x, x) if not x.startswith("(") else x,
            key="hist_review",
        )
    with c4:
        limit = st.slider("Par page", 10, 100, 25, 5, key="hist_limit")

    q = st.text_input("Recherche par identifiant", placeholder="ex. demo-ps-001", key="hist_q")
    use_dates = st.checkbox("Filtrer par période (UTC)", value=False, key="hist_dates")
    day_from = day_to = None
    if use_dates:
        d1, d2 = st.columns(2)
        with d1:
            day_from = st.date_input("Du", value=date.today(), key="hist_from")
        with d2:
            day_to = st.date_input("Au", value=date.today(), key="hist_to")

    offset = st.number_input("Offset", min_value=0, value=0, step=limit, key="hist_offset")
    params = {
        "limit": int(limit),
        "offset": int(offset),
        "sort": "created_at_desc",
        "q": q or None,
        "prediction": None if prediction.startswith("(") else prediction,
        "risk_level": None if risk_level.startswith("(") else risk_level,
        "review_status": None if review_status.startswith("(") else review_status,
        "from": f"{day_from.isoformat()}T00:00:00+00:00" if use_dates and day_from else None,
        "to": f"{day_to.isoformat()}T23:59:59+00:00" if use_dates and day_to else None,
    }

    try:
        data = cached_transactions(json.dumps(params, sort_keys=True))
    except ApiError as exc:
        show_api_error(exc)
        return

    total = int(data.get("total") or 0)
    items = data.get("items") or []
    st.metric("Transactions", fmt_int(total))

    if not items:
        empty_state("Aucune transaction", "")
        return

    st.dataframe(transactions_table_rows(items), use_container_width=True, hide_index=True)
    ids = [i.get("transaction_id") for i in items if i.get("transaction_id")]
    selected = st.selectbox("Détail", options=["(aucun)"] + ids, key="hist_detail")
    if selected and selected != "(aucun)":
        try:
            detail = get_client().get_transaction(selected)
        except ApiError as exc:
            show_api_error(exc)
        else:
            render_transaction_detail(detail)


def _render_decisions() -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        to_status = st.selectbox(
            "Décision",
            ["(toutes)", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "PENDING_REVIEW"],
            format_func=lambda x: REVIEW_LABELS.get(x, x) if not x.startswith("(") else x,
            key="dec_status",
        )
    with c2:
        reviewer = st.text_input("Réviseur", value="", key="dec_reviewer")
    with c3:
        limit = st.slider("Résultats", 10, 100, 25, 5, key="dec_limit")

    offset = st.number_input("Offset", min_value=0, value=0, step=limit, key="dec_offset")
    q = st.text_input("Filtrer localement par transaction ID", value="", key="dec_q")
    params = {
        "limit": int(limit),
        "offset": int(offset),
        "to_status": None if to_status.startswith("(") else to_status,
        "reviewer_id": reviewer.strip() or None,
    }

    try:
        data = cached_review_history(json.dumps(params, sort_keys=True))
    except ApiError as exc:
        show_api_error(exc)
        return

    items = data.get("items") or []
    if q.strip():
        needle = q.strip().lower()
        items = [i for i in items if needle in str(i.get("transaction_id", "")).lower()]

    total = int(data.get("total") or 0)
    st.metric("Décisions", fmt_int(total))
    if not items:
        empty_state("Aucune décision", "")
        return

    rows = [
        {
            "Transaction ID": i.get("transaction_id"),
            "Statut précédent": REVIEW_LABELS.get(i.get("from_status", ""), i.get("from_status")),
            "Décision": REVIEW_LABELS.get(i.get("to_status", ""), i.get("to_status")),
            "Commentaire": i.get("comment"),
            "Réviseur": i.get("reviewer_id"),
            "Date (UTC)": i.get("at"),
            "Version": i.get("version"),
        }
        for i in items
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    ids = sorted({i.get("transaction_id") for i in items if i.get("transaction_id")})
    selected = st.selectbox("Consulter la transaction liée", options=["(aucun)"] + ids, key="dec_detail")
    if selected and selected != "(aucun)":
        try:
            detail = get_client().get_transaction(selected)
        except ApiError as exc:
            show_api_error(exc)
        else:
            render_transaction_detail(detail)
