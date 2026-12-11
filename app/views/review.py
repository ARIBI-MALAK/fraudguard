"""Page Review — validation inline + décisions de la semaine."""

from __future__ import annotations

import json

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import (
    REVIEW_LABELS,
    cached_transactions,
    empty_state,
    fmt_int,
    show_api_error,
    success_banner,
    transactions_table_rows,
    week_start_utc,
)


def render_review() -> None:
    week_from = week_start_utc().isoformat()

    with st.sidebar:
        reviewer_id = st.text_input("Réviseur", value="demo-analyst", key="reviewer_id")
    if not (reviewer_id or "").strip():
        st.error("Identifiant du réviseur requis.")
        st.stop()
    reviewer_id = reviewer_id.strip()

    try:
        pending = cached_transactions(
            json.dumps(
                {
                    "review_status": "PENDING_REVIEW",
                    "from": week_from,
                    "sort": "created_at_desc",
                    "limit": 50,
                    "offset": 0,
                },
                sort_keys=True,
            )
        )
        confirmed = cached_transactions(
            json.dumps(
                {
                    "review_status": "CONFIRMED_FRAUD",
                    "from": week_from,
                    "sort": "created_at_desc",
                    "limit": 50,
                    "offset": 0,
                },
                sort_keys=True,
            )
        )
        false_pos = cached_transactions(
            json.dumps(
                {
                    "review_status": "FALSE_POSITIVE",
                    "from": week_from,
                    "sort": "created_at_desc",
                    "limit": 50,
                    "offset": 0,
                },
                sort_keys=True,
            )
        )
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    pending_items = pending.get("items") or []
    decided_items = (confirmed.get("items") or []) + (false_pos.get("items") or [])
    decided_items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)

    # --- Tableau 1 : à valider + actions dans le même bloc ---------------------------------
    st.markdown('<div class="section-title">À valider</div>', unsafe_allow_html=True)
    st.metric("En attente", fmt_int(pending.get("total") or 0))

    if not pending_items:
        empty_state("Aucune alerte en attente", "Cette semaine.")
    else:
        st.dataframe(
            transactions_table_rows(pending_items, include_wait=True),
            use_container_width=True,
            hide_index=True,
        )
        ids = [i.get("transaction_id") for i in pending_items if i.get("transaction_id")]
        selected = st.selectbox("Transaction", options=ids, key="review_selected")

        detail = None
        try:
            detail = get_client().get_transaction(selected)
        except ApiError as exc:
            show_api_error(exc)

        if detail and (detail.get("review") or {}).get("status") == "PENDING_REVIEW":
            result = detail.get("result") or {}
            review = detail.get("review") or {}
            expected_version = int(review.get("version") or 1)

            c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
            c1.metric("Score", result.get("risk_score", "—"))
            c2.metric("Risque", result.get("risk_level", "—"))
            c3.metric("Analyse", result.get("prediction", "—"))
            c4.metric("Montant", detail.get("amount", "—"))

            comment = st.text_input(
                "Commentaire",
                placeholder="Obligatoire (min. 5 caractères)",
                key=f"review_comment_{selected}",
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Valider (d'accord)", type="primary", use_container_width=True):
                    _submit(
                        selected,
                        "CONFIRMED_FRAUD",
                        comment,
                        reviewer_id,
                        expected_version,
                    )
            with b2:
                if st.button("Contester (faux positif)", use_container_width=True):
                    _submit(
                        selected,
                        "FALSE_POSITIVE",
                        comment,
                        reviewer_id,
                        expected_version,
                    )

    st.markdown('<div class="divider-soft"></div>', unsafe_allow_html=True)

    # --- Tableau 2 : décisions déjà prises cette semaine -----------------------------------
    st.markdown('<div class="section-title">Mes décisions (semaine)</div>', unsafe_allow_html=True)
    st.metric("Décidées", fmt_int(len(decided_items)))

    if not decided_items:
        empty_state("Aucune décision cette semaine", "")
        return

    decided_rows = []
    for item in decided_items:
        result = item.get("result") or {}
        review = item.get("review") or {}
        decided_rows.append(
            {
                "ID": item.get("transaction_id"),
                "Date (UTC)": item.get("created_at"),
                "Montant": item.get("amount"),
                "Score": result.get("risk_score"),
                "Risque": result.get("risk_level"),
                "Analyse": result.get("prediction"),
                "Ma décision": REVIEW_LABELS.get(review.get("status", ""), review.get("status")),
                "Réviseur": review.get("reviewer_id"),
                "Commentaire": review.get("comment"),
            }
        )
    st.dataframe(decided_rows, use_container_width=True, hide_index=True)


def _submit(
    transaction_id: str,
    status: str,
    comment: str | None,
    reviewer_id: str,
    expected_version: int,
) -> None:
    text = (comment or "").strip()
    if len(text) < 5:
        st.error("Commentaire obligatoire (5 caractères minimum).")
        return
    body = {
        "status": status,
        "comment": text,
        "reviewer_id": reviewer_id,
        "expected_version": expected_version,
    }
    try:
        get_client().submit_review(transaction_id, body)
    except ApiError as exc:
        show_api_error(exc)
        return
    success_banner("Décision enregistrée.")
    st.cache_data.clear()
    st.rerun()
