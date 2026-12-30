"""Page Historique — tous les paiements reçus et toutes les décisions humaines."""

from __future__ import annotations

import json
from datetime import date

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import (
    PREDICTION_LABELS,
    REVIEW_LABELS,
    RISK_LABELS,
    cached_review_history,
    cached_transactions,
    empty_state,
    fmt_date,
    fmt_int,
    page_head,
    render_transaction_detail,
    show_api_error,
    transactions_table,
)

PAGE_SIZE = 25


def _choice(label: str, options: dict[str, str], key: str) -> str | None:
    """Liste déroulante en français ; ``None`` = pas de filtre."""
    return st.selectbox(label, list(options), format_func=options.get, index=None, placeholder="Tous", key=key)


def _page(total: int, key: str) -> int:
    pages = max(1, -(-total // PAGE_SIZE))
    if pages == 1:
        return 1
    return int(st.number_input(f"Page (sur {pages})", min_value=1, max_value=pages, value=1, step=1, key=key))


def render_historique() -> None:
    page_head("Historique", "Retrouvez un paiement ou une décision, même ancienne.")
    tab_tx, tab_decisions = st.tabs(["Paiements", "Décisions humaines"])
    with tab_tx:
        _render_transactions()
    with tab_decisions:
        _render_decisions()


def _show_detail(ids: list[str], key: str) -> None:
    selected = st.selectbox("Paiement à expliquer", options=ids, index=None, placeholder="Choisir un identifiant", key=key)
    if not selected:
        return
    try:
        detail = get_client().get_transaction(selected)
    except ApiError as exc:
        show_api_error(exc)
    else:
        render_transaction_detail(detail)


def _render_transactions() -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        prediction = _choice("Avis du modèle", PREDICTION_LABELS, "hist_pred")
    with c2:
        risk_level = _choice("Niveau de risque", RISK_LABELS, "hist_risk")
    with c3:
        review_status = _choice("Décision humaine", REVIEW_LABELS, "hist_review")
    with c4:
        q = st.text_input("Identifiant", placeholder="tx-141100-11", key="hist_q")
    period = st.date_input("Période", value=(), max_value=date.today(), format="DD/MM/YYYY", key="hist_period")
    day_from, day_to = period if isinstance(period, tuple) and len(period) == 2 else (None, None)

    params = {
        "limit": PAGE_SIZE,
        "offset": 0,
        "sort": "created_at_desc",
        "q": q.strip() or None,
        "prediction": prediction,
        "risk_level": risk_level,
        "review_status": review_status,
        "from": f"{day_from.isoformat()}T00:00:00+00:00" if day_from else None,
        "to": f"{day_to.isoformat()}T23:59:59+00:00" if day_to else None,
    }
    try:
        data = cached_transactions(json.dumps(params, sort_keys=True))
        total = int(data.get("total") or 0)
        page = _page(total, "hist_page")
        if page > 1:
            params["offset"] = (page - 1) * PAGE_SIZE
            data = cached_transactions(json.dumps(params, sort_keys=True))
    except ApiError as exc:
        show_api_error(exc)
        return

    items = data.get("items") or []
    if not items:
        empty_state("Aucun paiement ne correspond", "Retirez un filtre pour élargir la recherche.")
        return
    st.markdown(f"**{fmt_int(total)} paiement{'s' if total > 1 else ''}**")
    transactions_table(items)
    _show_detail([i["transaction_id"] for i in items if i.get("transaction_id")], "hist_detail")


def _render_decisions() -> None:
    labels = {k: REVIEW_LABELS[k] for k in ("CONFIRMED_FRAUD", "FALSE_POSITIVE", "PENDING_REVIEW")}
    c1, c2 = st.columns(2)
    with c1:
        to_status = _choice("Décision", labels, "dec_status")
    with c2:
        reviewer = st.text_input("Vérifié par", placeholder="demo-analyst", key="dec_reviewer")

    params = {"limit": PAGE_SIZE, "offset": 0, "to_status": to_status, "reviewer_id": reviewer.strip() or None}
    try:
        data = cached_review_history(json.dumps(params, sort_keys=True))
        total = int(data.get("total") or 0)
        page = _page(total, "dec_page")
        if page > 1:
            params["offset"] = (page - 1) * PAGE_SIZE
            data = cached_review_history(json.dumps(params, sort_keys=True))
    except ApiError as exc:
        show_api_error(exc)
        return

    items = data.get("items") or []
    if not items:
        empty_state("Aucune décision trouvée", "Prenez une première décision dans la page « Alertes à vérifier ».")
        return
    st.markdown(f"**{fmt_int(total)} décision{'s' if total > 1 else ''}**")
    st.dataframe(
        [
            {
                "Identifiant": i.get("transaction_id"),
                "Avant": REVIEW_LABELS.get(i.get("from_status", ""), i.get("from_status")),
                "Décision": REVIEW_LABELS.get(i.get("to_status", ""), i.get("to_status")),
                "Raison": i.get("comment"),
                "Vérifié par": i.get("reviewer_id"),
                "Date": fmt_date(i.get("at")),
            }
            for i in items
        ],
        width="stretch",
        hide_index=True,
    )
    _show_detail(sorted({i["transaction_id"] for i in items if i.get("transaction_id")}), "dec_detail")
