"""Dataset Analyzer — workflow métier en 3 étapes (D6).

1. Import → 2. Détection (batch External manuel) → 3. Validation humaine (fichier dataset).

Sans MongoDB, sans pages ULB Dashboard/Review/Historique, sans onglets techniques.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from app.client.api_client import ApiClient, ApiError, get_client
from app.components.charts import prediction_donut, risk_levels_horizontal, score_histogram_bars
from app.components.ui import (
    empty_state,
    fmt_int,
    kpi_row,
    show_api_error,
    success_banner,
    warn_banner,
)

EXT_COMPAT_LABELS = {
    "COMPATIBLE": ("Compatible", "badge-compat"),
    "COMPATIBLE_WITH_INVALID_ROWS": ("Compatible (lignes invalides)", "badge-partial"),
    "INCOMPATIBLE": ("Incompatible", "badge-incompat"),
    "EMPTY": ("Vide", "badge-incompat"),
}
EXT_BATCH_LABELS = {
    "not_started": ("Non lancé", "badge-notreq"),
    "running": ("En cours", "badge-warn-status"),
    "completed": ("Terminé", "badge-compat"),
    "failed": ("Échoué", "badge-block"),
}
REVIEW_STATUS_FR = {
    "PENDING_REVIEW": "En attente",
    "CONFIRMED_FRAUD": "Fraude confirmée",
    "FALSE_POSITIVE": "Faux positif",
}
STEPS = (
    (1, "Import"),
    (2, "Détection"),
    (3, "Validation humaine"),
)


def _badge(text: str, css: str) -> str:
    return f'<span class="badge {css}">{text}</span>'


def _status_badge(status: str, mapping: dict[str, tuple[str, str]]) -> str:
    label, css = mapping.get(str(status), (str(status or "—"), "badge-notreq"))
    return _badge(label, css)


def _fmt_bytes(n: Any) -> str:
    try:
        value = float(n)
    except (TypeError, ValueError):
        return "—"
    units = ["o", "Ko", "Mo", "Go"]
    idx = 0
    while value >= 1024 and idx < len(units) - 1:
        value /= 1024
        idx += 1
    if idx == 0:
        return f"{int(value)} {units[idx]}"
    return f"{value:.1f} {units[idx]}"


def _fmt_dt(value: Any) -> str:
    if not value:
        return "—"
    text = str(value).replace("T", " ").replace("+00:00", " UTC")
    return text[:19] if len(text) >= 19 else text


def _load_datasets(client: ApiClient) -> list[dict[str, Any]]:
    items = list((client.list_datasets() or {}).get("items") or [])
    return sorted(
        items,
        key=lambda d: str(d.get("imported_at") or ""),
        reverse=True,
    )


def _load_limits(client: ApiClient) -> dict[str, Any]:
    try:
        return client.get_dataset_limits() or {}
    except ApiError:
        return {}


def _detection_status_fr(batch_status: str | None) -> str:
    status = str(batch_status or "not_started")
    if status == "completed":
        return "Terminée"
    if status == "running":
        return "En cours"
    if status == "failed":
        return "Échouée"
    return "Non exécutée"


def _clear_dataset_query_param() -> None:
    if "dataset_id" in st.query_params:
        del st.query_params["dataset_id"]


def _persist_active_dataset(dataset_id: str | None) -> None:
    """Session-only active dataset. Never auto-restored from URL after F5."""
    if dataset_id:
        st.session_state["analyzer_selected_id"] = dataset_id
    else:
        st.session_state.pop("analyzer_selected_id", None)
    _clear_dataset_query_param()


def _active_dataset_id(datasets: list[dict[str, Any]]) -> str | None:
    ids = {str(d.get("dataset_id")) for d in datasets if d.get("dataset_id")}
    current = st.session_state.get("analyzer_selected_id")
    if current and str(current) in ids:
        return str(current)
    if current:
        st.session_state.pop("analyzer_selected_id", None)
    return None


def _bootstrap_after_refresh() -> None:
    """On a cold Streamlit load (F5): Import, no active dataset, clear URL dataset_id."""
    if st.session_state.get("analyzer_bootstrapped"):
        return
    st.session_state["analyzer_bootstrapped"] = True
    st.session_state["analyzer_step"] = 1
    st.session_state.pop("analyzer_selected_id", None)
    st.session_state.pop("analyzer_last_upload_key", None)
    _clear_dataset_query_param()


def _render_stepper(current: int, *, has_dataset: bool, detection_done: bool) -> None:
    """Horizontal stepper — sole Analyzer step navigation (no sidebar duplicates)."""
    cols = st.columns(len(STEPS))
    for (num, label), col in zip(STEPS, cols):
        with col:
            if num == 1:
                enabled = True
            elif num == 2:
                enabled = has_dataset
            else:
                enabled = has_dataset and detection_done
            clicked = st.button(
                f"{num}. {label}",
                key=f"analyzer_stepper_{num}",
                use_container_width=True,
                type="primary" if num == current else "secondary",
                disabled=not enabled,
                help=None
                if enabled
                else (
                    "Importez ou sélectionnez un dataset d'abord."
                    if num == 2
                    else "Terminez une détection avant la validation humaine."
                ),
            )
            if clicked and num != current:
                _set_step(num)
                st.rerun()


def _set_step(step: int) -> None:
    st.session_state["analyzer_step"] = int(step)


def _nav_buttons(*, back: int | None = None, next_step: int | None = None, next_label: str = "Continuer") -> None:
    left, right = st.columns(2)
    with left:
        if back is not None and st.button("← Étape précédente", use_container_width=True):
            _set_step(back)
            st.rerun()
    with right:
        if next_step is not None and st.button(next_label, type="primary", use_container_width=True):
            _set_step(next_step)
            st.rerun()


def _fetch_dataset_status(client: ApiClient, dataset_id: str) -> dict[str, Any]:
    try:
        return client.get_dataset_external_predictions(dataset_id) or {}
    except ApiError:
        return {"compatibility": {}, "batch": {"status": "not_started"}}


def _render_import(client: ApiClient, datasets: list[dict[str, Any]], limits: dict[str, Any]) -> list[dict[str, Any]]:
    st.markdown('<div class="section-title">1. Import du dataset</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="analyzer-note">'
        "Importez un CSV compatible avec le <strong>contrat External</strong> (13 champs métier). "
        "La validation ULB (V1–V28) n'est pas utilisée ici. "
        "Aucun scoring n'est lancé automatiquement après l'import."
        "</div>",
        unsafe_allow_html=True,
    )

    max_bytes = limits.get("max_upload_bytes")
    max_mib = limits.get("max_upload_mib")
    help_txt = "UTF-8 ou UTF-8-SIG."
    if max_mib is not None:
        help_txt = f"UTF-8 / UTF-8-SIG · limite API {max_mib:g} MiB."

    uploaded = st.file_uploader(
        "Fichier CSV",
        type=["csv"],
        accept_multiple_files=False,
        help=help_txt,
        key="analyzer_uploader",
    )

    if uploaded is not None:
        content = uploaded.getvalue()
        st.markdown(
            f"**Fichier :** `{uploaded.name}` · **Taille :** {_fmt_bytes(len(content))}"
        )
        if max_bytes is not None and len(content) > int(max_bytes):
            warn_banner(
                f"Fichier trop volumineux ({_fmt_bytes(len(content))}). "
                f"Limite : {max_mib:g} MiB."
            )
        else:
            digest = hashlib.sha256(content).hexdigest()
            file_key = f"{uploaded.name}:{uploaded.size}:{digest}"
            existing = next((d for d in datasets if d.get("sha256") == digest), None)
            if existing:
                warn_banner(
                    f"Déjà importé ({existing.get('filename')} — "
                    f"{str(existing.get('dataset_id'))[:8]}…)."
                )
                _persist_active_dataset(str(existing.get("dataset_id")))
            elif st.session_state.get("analyzer_last_upload_key") != file_key:
                if st.button("Importer et analyser", type="primary", use_container_width=True):
                    with st.spinner("Import en cours…"):
                        try:
                            meta = client.upload_dataset(
                                uploaded.name or "upload.csv",
                                content,
                                uploaded.type or "text/csv",
                            )
                        except ApiError as exc:
                            if exc.is_conflict or exc.code == "duplicate_dataset":
                                warn_banner("Dataset déjà présent (SHA-256 identique).")
                                try:
                                    datasets = _load_datasets(client)
                                except ApiError as reload_exc:
                                    show_api_error(reload_exc)
                                return datasets
                            show_api_error(exc)
                            return datasets
                    st.session_state["analyzer_last_upload_key"] = file_key
                    _persist_active_dataset(str(meta.get("dataset_id")))
                    success_banner(
                        f"Import réussi : {meta.get('filename')} — "
                        f"{fmt_int(meta.get('row_count'))} lignes, "
                        f"{fmt_int(meta.get('column_count'))} colonnes."
                    )
                    try:
                        datasets = _load_datasets(client)
                    except ApiError as exc:
                        show_api_error(exc)
                        return datasets

    st.markdown('<div class="section-title">Historique des datasets récents</div>', unsafe_allow_html=True)
    st.caption(
        "Liste issue de l'API (imports persistés). "
        "Aucun dataset n'est actif tant que vous n'avez pas cliqué sur **Ouvrir**. "
        "F5 réinitialise l'étape Import sans sélection automatique."
    )

    if not datasets:
        empty_state("Aucun dataset", "Importez un CSV pour démarrer.")
        return datasets

    history_rows: list[dict[str, Any]] = []
    status_by_id: dict[str, dict[str, Any]] = {}
    for item in datasets[:20]:
        ds_id = str(item.get("dataset_id"))
        status_payload = _fetch_dataset_status(client, ds_id)
        status_by_id[ds_id] = status_payload
        compat = status_payload.get("compatibility") or {}
        batch = status_payload.get("batch") or {}
        history_rows.append(
            {
                "Nom": item.get("filename"),
                "Importé le": _fmt_dt(item.get("imported_at")),
                "Lignes": item.get("row_count"),
                "Colonnes": item.get("column_count"),
                "Taille": _fmt_bytes(item.get("file_size")),
                "Compatibilité External": compat.get("status") or "—",
                "Détection": _detection_status_fr(batch.get("status")),
                "dataset_id": ds_id,
            }
        )

    st.dataframe(
        pd.DataFrame([{k: v for k, v in row.items() if k != "dataset_id"} for row in history_rows]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Ouvrir un dataset de l'historique**")
    for row in history_rows:
        ds_id = row["dataset_id"]
        left, right = st.columns([5, 1])
        with left:
            st.markdown(
                f"`{row['Nom']}` · {row['Importé le']} · {fmt_int(row['Lignes'])} lignes · "
                f"{row['Compatibilité External']} · {row['Détection']}"
            )
        with right:
            if st.button("Ouvrir", key=f"open_hist_{ds_id}", use_container_width=True):
                _persist_active_dataset(ds_id)
                success_banner(f"Dataset ouvert : {row['Nom']}")
                st.rerun()

    dataset_id = _active_dataset_id(datasets)
    if not dataset_id:
        empty_state(
            "Aucun dataset actif",
            "Importez un nouveau CSV ou cliquez sur Ouvrir dans l'historique.",
        )
        return datasets

    meta = next((d for d in datasets if d.get("dataset_id") == dataset_id), {}) or {}
    status_payload = status_by_id.get(dataset_id) or _fetch_dataset_status(client, dataset_id)
    compat = status_payload.get("compatibility") or {}
    batch = status_payload.get("batch") or {}
    batch_status = str(batch.get("status") or "not_started")

    st.markdown('<div class="section-title">Dataset actif</div>', unsafe_allow_html=True)
    kpi_row(
        [
            {"label": "Lignes", "value": fmt_int(meta.get("row_count")), "hint": "CSV", "tone": "kpi-total"},
            {"label": "Colonnes", "value": fmt_int(meta.get("column_count")), "hint": "En-tête", "tone": "kpi-info"},
            {"label": "Taille", "value": _fmt_bytes(meta.get("file_size")), "hint": "Fichier"},
            {
                "label": "Compatibilité External",
                "value": str(compat.get("status") or "—"),
                "hint": "Contrat 13 champs",
                "tone": "kpi-ok" if compat.get("scoring_allowed") else "kpi-warn",
            },
        ]
    )
    st.markdown(
        f"{_status_badge(compat.get('status', ''), EXT_COMPAT_LABELS)} "
        f"{_status_badge(batch_status, EXT_BATCH_LABELS)} "
        f"{compat.get('summary') or ''}",
        unsafe_allow_html=True,
    )
    if st.button("Réinitialiser la sélection", key="clear_active_dataset"):
        _persist_active_dataset(None)
        st.rerun()

    if not compat.get("scoring_allowed"):
        missing = compat.get("missing_columns") or []
        if missing:
            warn_banner("Colonnes manquantes : " + ", ".join(missing))
        st.caption("Corrigez le CSV puis réimportez. La détection reste bloquée tant que le contrat n'est pas rempli.")
    else:
        st.caption(
            f"Scan : {compat.get('valid_rows', '—')} valides / "
            f"{compat.get('invalid_rows', '—')} invalides sur {compat.get('total_rows', '—')} lignes. "
            f"Détection : {_detection_status_fr(batch_status)}."
        )
        if batch_status == "completed":
            c_det, c_val = st.columns(2)
            with c_det:
                if st.button("Voir la détection existante →", use_container_width=True):
                    _set_step(2)
                    st.rerun()
            with c_val:
                if st.button("Passer à la validation humaine →", type="primary", use_container_width=True):
                    _set_step(3)
                    st.rerun()
        else:
            _nav_buttons(next_step=2, next_label="Passer à la détection →")
    return datasets


def _render_detection(client: ApiClient, dataset_id: str) -> None:
    st.markdown('<div class="section-title">2. Détection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="analyzer-note">'
        "Les libellés <em>FRAUD</em> / <em>NON_FRAUD</em> sont des <strong>prédictions du modèle</strong>, "
        "pas des fraudes confirmées. Lancez la détection manuellement."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        status_payload = client.get_dataset_external_predictions(dataset_id)
    except ApiError as exc:
        show_api_error(exc)
        _nav_buttons(back=1)
        return

    compat = status_payload.get("compatibility") or {}
    batch = status_payload.get("batch") or {}
    scoring_ok = bool(compat.get("scoring_allowed"))
    batch_status = str(batch.get("status") or "not_started")

    st.markdown(
        f"{_status_badge(compat.get('status', ''), EXT_COMPAT_LABELS)} "
        f"{_status_badge(batch_status, EXT_BATCH_LABELS)}",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([2, 1])
    with c2:
        force_rerun = st.checkbox(
            "Forcer un nouveau scoring",
            help="Archive le batch précédent s'il est déjà terminé.",
            disabled=not scoring_ok,
            key=f"force_{dataset_id}",
        )
    can_launch = scoring_ok and batch_status != "running"
    if batch_status == "completed" and not force_rerun:
        can_launch = False
    with c1:
        launch = st.button(
            "Lancer la détection",
            type="primary",
            disabled=not can_launch,
            use_container_width=True,
        )

    if launch:
        with st.spinner("Détection en cours…"):
            try:
                client.create_dataset_external_predictions(dataset_id, force=force_rerun)
                success_banner("Détection terminée.")
                st.rerun()
            except ApiError as exc:
                show_api_error(exc)

    if batch_status == "failed":
        warn_banner(batch.get("error_message") or "La détection a échoué.")
    elif batch_status == "running":
        st.info("Une détection est déjà en cours sur ce dataset.")
    elif batch_status != "completed":
        empty_state("Pas encore de résultats", "Cliquez sur « Lancer la détection ».")
        _nav_buttons(back=1)
        return

    fraud = int(batch.get("fraud_predictions") or 0)
    non_fraud = int(batch.get("non_fraud_predictions") or 0)
    scored = int(batch.get("processed_rows") or 0)
    total = int(batch.get("total_rows") or 0)
    skipped = int(batch.get("rows_skipped_invalid") or 0)
    pct = batch.get("fraud_percentage")
    if pct is None and scored:
        pct = round((fraud / scored) * 100.0, 2)

    kpi_row(
        [
            {"label": "Transactions (total)", "value": fmt_int(total), "hint": "Fichier", "tone": "kpi-total"},
            {"label": "Analysées", "value": fmt_int(scored), "hint": "Scorées", "tone": "kpi-info"},
            {"label": "Ignorées", "value": fmt_int(skipped), "hint": "Invalides", "tone": "kpi-warn"},
            {
                "label": "Taux FRAUD (modèle)",
                "value": f"{pct} %" if pct is not None else "—",
                "hint": "Prédiction, pas confirmation",
                "tone": "kpi-warn",
            },
        ]
    )
    kpi_row(
        [
            {"label": "FRAUD prédites", "value": fmt_int(fraud), "hint": "Modèle", "tone": "kpi-danger"},
            {"label": "NON_FRAUD prédites", "value": fmt_int(non_fraud), "hint": "Modèle", "tone": "kpi-ok"},
        ]
    )

    levels = batch.get("risk_level_distribution") or {}
    prefix = f"det_{dataset_id}"
    f1, f2 = st.columns(2)
    with f1:
        pred_filter = st.selectbox("Filtre prédiction", ["ALL", "FRAUD", "NON_FRAUD"], key=f"{prefix}_pred")
    with f2:
        level_filter = st.selectbox(
            "Filtre niveau de risque",
            ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
            key=f"{prefix}_level",
        )

    params: dict[str, Any] = {}
    if pred_filter != "ALL":
        params["prediction"] = pred_filter
    if level_filter != "ALL":
        params["risk_level"] = level_filter

    try:
        report = client.get_dataset_external_analytics(dataset_id, params)
    except ApiError as exc:
        show_api_error(exc)
        report = {}

    g1, g2 = st.columns(2)
    with g1:
        dist = report.get("prediction_distribution") or {"FRAUD": fraud, "NON_FRAUD": non_fraud}
        st.plotly_chart(
            prediction_donut(int(dist.get("FRAUD") or 0), int(dist.get("NON_FRAUD") or 0)),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with g2:
        st.plotly_chart(
            risk_levels_horizontal(report.get("risk_level_distribution") or levels),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    hist = report.get("score_histogram") or []
    if hist:
        st.plotly_chart(
            score_histogram_bars(hist),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.markdown("**Transactions scorées**")
    page_size = 50
    page = st.number_input("Page", min_value=1, value=1, step=1, key=f"{prefix}_page")
    offset = (int(page) - 1) * page_size
    row_params = {**params, "offset": offset, "limit": page_size}
    try:
        rows_payload = client.get_dataset_external_analytics_rows(dataset_id, row_params)
    except ApiError as exc:
        show_api_error(exc)
        rows_payload = {"items": [], "total": 0, "returned": 0}

    items = rows_payload.get("items") or []
    if items:
        table = pd.DataFrame(
            [
                {
                    "Ligne": r.get("row_index"),
                    "Date": r.get("trans_date") or "—",
                    "Merchant": r.get("merchant") or "—",
                    "Montant": r.get("amt"),
                    "Prédiction": r.get("prediction"),
                    "Risk Score": r.get("risk_score"),
                    "Risk Level": r.get("risk_level"),
                }
                for r in items
            ]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption(f"{rows_payload.get('returned', 0)} / {rows_payload.get('total', 0)} lignes filtrées.")
    else:
        st.caption("Aucune ligne pour ces filtres.")

    try:
        csv_bytes, _ctype, count = client.get_dataset_external_analytics_export(
            dataset_id, "csv", params
        )
        st.download_button(
            f"Exporter CSV ({count or '—'} lignes)",
            data=csv_bytes,
            file_name=f"{dataset_id[:8]}_external_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except ApiError as exc:
        show_api_error(exc)

    _nav_buttons(back=1, next_step=3, next_label="Passer à la validation humaine →")


def _render_human_validation(client: ApiClient, dataset_id: str) -> None:
    st.markdown('<div class="section-title">3. Validation humaine</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="analyzer-note">'
        "Décisions d'analyste sur les prédictions External "
        "(FRAUD ou risque HIGH/CRITICAL). "
        "Stockage <strong>dans le dossier du dataset</strong> — "
        "<em>pas</em> MongoDB, <em>pas</em> la page Review ULB, "
        "<em>pas</em> l'évaluation Ground Truth (labels 0/1)."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        status_payload = client.get_dataset_external_predictions(dataset_id)
    except ApiError as exc:
        show_api_error(exc)
        _nav_buttons(back=2)
        return
    if str((status_payload.get("batch") or {}).get("status")) != "completed":
        empty_state("Détection requise", "Terminez l'étape Détection avant la validation humaine.")
        _nav_buttons(back=2)
        return

    filter_status = st.selectbox(
        "Filtrer la file",
        ["PENDING_REVIEW", "ALL", "CONFIRMED_FRAUD", "FALSE_POSITIVE"],
        format_func=lambda s: {
            "PENDING_REVIEW": "En attente",
            "ALL": "Toutes",
            "CONFIRMED_FRAUD": "Fraudes confirmées",
            "FALSE_POSITIVE": "Faux positifs",
        }.get(s, s),
        key=f"rev_filter_{dataset_id}",
    )
    try:
        payload = client.get_dataset_external_human_reviews(
            dataset_id,
            {"status": filter_status, "offset": 0, "limit": 100},
        )
    except ApiError as exc:
        show_api_error(exc)
        _nav_buttons(back=2)
        return

    summary = payload.get("summary") or {}
    kpi_row(
        [
            {
                "label": "En attente",
                "value": fmt_int(summary.get("pending_review")),
                "hint": "À traiter",
                "tone": "kpi-warn",
            },
            {
                "label": "Fraudes confirmées",
                "value": fmt_int(summary.get("confirmed_fraud")),
                "hint": "Analyste",
                "tone": "kpi-danger",
            },
            {
                "label": "Faux positifs",
                "value": fmt_int(summary.get("false_positive")),
                "hint": "Légitimes",
                "tone": "kpi-ok",
            },
            {
                "label": "File totale",
                "value": fmt_int(summary.get("queue_total")),
                "hint": "FRAUD ou HIGH/CRITICAL",
                "tone": "kpi-total",
            },
        ]
    )
    st.caption(payload.get("note") or "")

    items = payload.get("items") or []
    if not items:
        empty_state("File vide", "Aucune transaction à afficher pour ce filtre.")
        _nav_buttons(back=2)
        return

    options = {
        f"#{it.get('row_index')} · {it.get('merchant') or '—'} · "
        f"{it.get('prediction')} · {it.get('risk_level')} · "
        f"{REVIEW_STATUS_FR.get(str(it.get('review_status')), it.get('review_status'))}": it
        for it in items
    }
    pick = st.selectbox("Transaction", list(options.keys()), key=f"rev_pick_{dataset_id}")
    current = options[pick]

    st.markdown("**Détail**")
    detail = pd.DataFrame(
        [
            {"Champ": "Ligne", "Valeur": current.get("row_index")},
            {"Champ": "Date", "Valeur": current.get("trans_date") or "—"},
            {"Champ": "Merchant", "Valeur": current.get("merchant") or "—"},
            {"Champ": "Category", "Valeur": current.get("category") or "—"},
            {"Champ": "Amount", "Valeur": current.get("amt")},
            {"Champ": "Prédiction modèle", "Valeur": current.get("prediction")},
            {"Champ": "Risk Score", "Valeur": current.get("risk_score")},
            {"Champ": "Risk Level", "Valeur": current.get("risk_level")},
            {
                "Champ": "Décision actuelle",
                "Valeur": REVIEW_STATUS_FR.get(
                    str(current.get("review_status")), current.get("review_status")
                ),
            },
        ]
    )
    st.dataframe(detail, use_container_width=True, hide_index=True)

    reviewer = st.text_input("Réviseur", value="demo-analyst", key=f"rev_analyst_{dataset_id}")
    new_status = st.radio(
        "Décision",
        ["CONFIRMED_FRAUD", "FALSE_POSITIVE", "PENDING_REVIEW"],
        format_func=lambda s: REVIEW_STATUS_FR.get(s, s),
        horizontal=True,
        key=f"rev_status_{dataset_id}_{current.get('row_index')}",
    )
    comment = st.text_area(
        "Commentaire (obligatoire pour une décision finale)",
        value=current.get("comment") or "",
        key=f"rev_comment_{dataset_id}_{current.get('row_index')}",
    )

    if st.button("Enregistrer la décision", type="primary", use_container_width=True):
        with st.spinner("Enregistrement…"):
            try:
                client.create_dataset_external_human_review(
                    dataset_id,
                    row_index=int(current["row_index"]),
                    status=new_status,
                    comment=comment,
                    reviewer_id=reviewer,
                    expected_version=int(current.get("version") or 0),
                )
                success_banner("Décision enregistrée (dossier dataset).")
                st.rerun()
            except ApiError as exc:
                show_api_error(exc)

    history = [it for it in items if it.get("review_status") in {"CONFIRMED_FRAUD", "FALSE_POSITIVE"}]
    if filter_status == "PENDING_REVIEW":
        try:
            hist_payload = client.get_dataset_external_human_reviews(
                dataset_id, {"status": "ALL", "offset": 0, "limit": 100}
            )
            history = [
                it
                for it in (hist_payload.get("items") or [])
                if it.get("review_status") in {"CONFIRMED_FRAUD", "FALSE_POSITIVE"}
            ]
        except ApiError:
            history = []

    st.markdown("**Historique des décisions**")
    if history:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Ligne": h.get("row_index"),
                        "Décision": REVIEW_STATUS_FR.get(
                            str(h.get("review_status")), h.get("review_status")
                        ),
                        "Commentaire": h.get("comment") or "",
                        "Réviseur": h.get("reviewer_id") or "",
                        "Date": _fmt_dt(h.get("decided_at_utc")),
                    }
                    for h in history
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("Aucune décision finale pour l'instant.")

    _nav_buttons(back=2)


def render_dataset_analyzer() -> None:
    """Point d'entrée — navigation à 3 étapes (stepper horizontal uniquement)."""
    client = get_client()
    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Dataset Analyzer</strong> — workflow External isolé : "
        "Import → Détection → Validation humaine. "
        "Indépendant du Dashboard / Review / Historique ULB. "
        "Après actualisation (F5) : étape Import, aucun dataset actif ; "
        "l'historique reste listé, à ouvrir explicitement."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        datasets = _load_datasets(client)
        limits = _load_limits(client)
    except ApiError as exc:
        show_api_error(exc)
        return

    _bootstrap_after_refresh()
    active_id = _active_dataset_id(datasets)

    detection_done = False
    if active_id:
        batch_status = str(
            ((_fetch_dataset_status(client, active_id).get("batch") or {}).get("status") or "not_started")
        )
        detection_done = batch_status == "completed"

    step = int(st.session_state.get("analyzer_step") or 1)
    if step not in {1, 2, 3}:
        step = 1
        _set_step(1)
    if step >= 2 and not active_id:
        warn_banner("Importez un CSV ou cliquez sur Ouvrir dans l'historique.")
        _set_step(1)
        st.rerun()
        return
    if step == 3 and active_id and not detection_done:
        warn_banner("Aucune détection terminée pour ce dataset. Passez d'abord par Détection.")
        _set_step(2)
        st.rerun()
        return

    _render_stepper(step, has_dataset=bool(active_id), detection_done=detection_done)

    if step == 1:
        _render_import(client, datasets, limits)
        return

    dataset_id = str(active_id)
    if step == 2:
        _render_detection(client, dataset_id)
        return

    _render_human_validation(client, dataset_id)
