"""Page Alertes à vérifier — une personne confirme la fraude ou signale une fausse alerte."""

from __future__ import annotations

import json

import streamlit as st

from app.client.api_client import ApiError, get_client
from app.components.ui import (
    REVIEW_LABELS,
    cached_transactions,
    empty_state,
    fmt_date,
    fmt_int,
    page_head,
    section,
    show_api_error,
    transactions_table,
    verdict_card,
    why_card,
)

MIN_COMMENT = 5


def _load(status: str) -> dict:
    params = {"review_status": status, "sort": "created_at_desc", "limit": 50, "offset": 0}
    return cached_transactions(json.dumps(params, sort_keys=True))


def render_review() -> None:
    page_head(
        "Alertes à vérifier",
        "Le modèle signale, vous décidez. Lisez la fiche, écrivez la raison de votre choix, puis tranchez.",
    )
    done = st.session_state.pop("review_done", None)
    if done:
        st.success(done)

    try:
        pending = _load("PENDING_REVIEW")
        confirmed = _load("CONFIRMED_FRAUD")
        false_pos = _load("FALSE_POSITIVE")
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    items = pending.get("items") or []
    if not items:
        empty_state("Aucune alerte en attente", "Toutes les alertes ont été vérifiées. Les prochaines apparaîtront ici.")
    else:
        _render_pending(items, int(pending.get("total") or 0))

    decided = (confirmed.get("items") or []) + (false_pos.get("items") or [])
    decided.sort(key=lambda x: str((x.get("review") or {}).get("reviewed_at") or ""), reverse=True)
    section("Décisions déjà prises", "" if decided else "Vos décisions s'afficheront ici.")
    if decided:
        st.dataframe(
            [
                {
                    "Identifiant": i.get("transaction_id"),
                    "Décision": REVIEW_LABELS.get((i.get("review") or {}).get("status", ""), "—"),
                    "Raison": (i.get("review") or {}).get("comment"),
                    "Vérifié par": (i.get("review") or {}).get("reviewer_id"),
                    "Note de risque": (i.get("result") or {}).get("risk_score"),
                    "Date": fmt_date((i.get("review") or {}).get("reviewed_at")),
                }
                for i in decided
            ],
            width="stretch",
            hide_index=True,
        )


def _render_pending(items: list[dict], total: int) -> None:
    ids = [i.get("transaction_id") for i in items if i.get("transaction_id")]
    scores = {i.get("transaction_id"): (i.get("result") or {}).get("risk_score") for i in items}
    c1, c2 = st.columns([2, 1])
    with c1:
        selected = st.selectbox(
            f"Alerte à traiter ({fmt_int(total)} en attente)",
            options=ids,
            format_func=lambda x: f"{x}, note {float(scores.get(x) or 0):.0f} sur 100",
            key="review_selected",
        )
    with c2:
        reviewer_id = st.text_input("Votre nom (sans espace)", value="demo-analyst", key="reviewer_id").strip()

    try:
        detail = get_client().get_transaction(selected)
    except ApiError as exc:
        show_api_error(exc)
        return
    if (detail.get("review") or {}).get("status") != "PENDING_REVIEW":
        st.info("Cette alerte vient d'être traitée. Choisissez-en une autre.")
        return

    verdict_card(detail)
    why_card(selected, "SUSPICIOUS")
    version = int((detail.get("review") or {}).get("version") or 1)
    comment = st.text_input(
        "Raison de votre décision",
        placeholder="Exemple : note très élevée, montant inhabituel",
        help=f"Obligatoire, {MIN_COMMENT} caractères minimum.",
        key=f"review_comment_{selected}",
    )
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Confirmer la fraude", type="primary", width="stretch"):
            _submit(selected, "CONFIRMED_FRAUD", comment, reviewer_id, version)
    with b2:
        if st.button("C'est une fausse alerte", width="stretch"):
            _submit(selected, "FALSE_POSITIVE", comment, reviewer_id, version)

    with st.expander("Voir toutes les alertes en attente"):
        transactions_table(items, include_wait=True)


def _submit(transaction_id: str, status: str, comment: str | None, reviewer_id: str, expected_version: int) -> None:
    text = (comment or "").strip()
    if not reviewer_id:
        st.error("Indiquez votre nom avant de décider.")
        return
    if len(text) < MIN_COMMENT:
        st.error(f"Écrivez la raison de votre décision ({MIN_COMMENT} caractères minimum).")
        return
    body = {"status": status, "comment": text, "reviewer_id": reviewer_id, "expected_version": expected_version}
    try:
        get_client().submit_review(transaction_id, body)
    except ApiError as exc:
        show_api_error(exc)
        return
    st.session_state["review_done"] = f"Décision enregistrée pour {transaction_id} : {REVIEW_LABELS[status].lower()}."
    st.cache_data.clear()
    st.rerun()
