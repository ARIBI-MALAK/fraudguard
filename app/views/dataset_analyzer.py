"""Page « Analyser un fichier » (Dataset Analyzer) — 3 étapes.

1. Import → 2. Détection (batch External manuel) → 3. Validation humaine (fichier dataset).

Sans MongoDB, sans pages ULB Dashboard/Review/Historique, sans onglets techniques.
"""

from __future__ import annotations

import hashlib
import html
from typing import Any

import pandas as pd
import streamlit as st

from app.client.api_client import ApiClient, ApiError, get_client
from app.components.charts import prediction_split, risk_levels_horizontal, score_histogram_bars
from app.components.ui import (
    empty_state,
    fmt_int,
    fmt_money,
    kpi_row,
    page_head,
    section,
    show_api_error,
    success_banner,
    warn_banner,
)

EXT_COMPAT_LABELS = {
    "COMPATIBLE": ("Fichier accepté", "cool"),
    "COMPATIBLE_WITH_INVALID_ROWS": ("Fichier accepté, lignes ignorées", "hot"),
    "INCOMPATIBLE": ("Fichier refusé", "hot"),
    "EMPTY": ("Vide", "hot"),
}
EXT_BATCH_LABELS = {
    "not_started": ("Pas encore analysé", ""),
    "running": ("En cours", "hot"),
    "completed": ("Analyse terminée", "cool"),
    "failed": ("Échoué", "hot"),
}
REVIEW_STATUS_FR = {
    "PENDING_REVIEW": "En attente",
    "CONFIRMED_FRAUD": "Fraude confirmée",
    "FALSE_POSITIVE": "Fausse alerte",
}
PREDICTION_FR = {"FRAUD": "Fraude probable", "NON_FRAUD": "Rien de suspect"}
LEVEL_FR = {"LOW": "Faible", "MEDIUM": "Moyen", "HIGH": "Élevé", "CRITICAL": "Critique"}
NOTE_COLUMN = st.column_config.ProgressColumn("Note de risque", min_value=0, max_value=100, format="%d", color="#c4b5ff")
STEPS = (
    (1, "Choisir un fichier"),
    (2, "Lancer l'analyse"),
    (3, "Vérifier les alertes"),
)


def _badge(text: str, css: str) -> str:
    return f'<span class="badge {css}">{text}</span>'


def _merchant(name: Any) -> str:
    """Le jeu de données préfixe TOUS les commerçants par « fraud_ » : on le retire à l'affichage."""
    return str(name or "—").removeprefix("fraud_")


def _status_badge(status: str, mapping: dict[str, tuple[str, str]]) -> str:
    label, css = mapping.get(str(status), (str(status or "—"), ""))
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
    return "À faire"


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
                width="stretch",
                type="primary" if num == current else "secondary",
                disabled=not enabled,
                help=None
                if enabled
                else (
                    "Choisissez d'abord un fichier."
                    if num == 2
                    else "Lancez d'abord l'analyse."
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
        if back is not None and st.button("Étape précédente", width="stretch"):
            _set_step(back)
            st.rerun()
    with right:
        if next_step is not None and st.button(next_label, type="primary", width="stretch"):
            _set_step(next_step)
            st.rerun()


def _fetch_dataset_status(client: ApiClient, dataset_id: str) -> dict[str, Any]:
    try:
        return client.get_dataset_external_predictions(dataset_id) or {}
    except ApiError:
        return {"compatibility": {}, "batch": {"status": "not_started"}}


def _render_import(client: ApiClient, datasets: list[dict[str, Any]], limits: dict[str, Any]) -> list[dict[str, Any]]:
    section(
        "Choisir un fichier de paiements",
        "Un fichier CSV avec 13 colonnes : date, commerçant, catégorie, montant, lieu, etc. "
        "Rien n'est analysé avant votre accord à l'étape 2.",
    )

    max_bytes = limits.get("max_upload_bytes")
    max_mib = limits.get("max_upload_mib")
    help_txt = "Encodage UTF-8."
    if max_mib is not None:
        help_txt = f"Encodage UTF-8, {max_mib:g} Mio au maximum."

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
            f"Fichier choisi : **{uploaded.name}** ({_fmt_bytes(len(content))})"
        )
        if max_bytes is not None and len(content) > int(max_bytes):
            warn_banner(
                f"Fichier trop volumineux ({_fmt_bytes(len(content))}). "
                f"Limite : {max_mib:g} Mio."
            )
        else:
            digest = hashlib.sha256(content).hexdigest()
            file_key = f"{uploaded.name}:{uploaded.size}:{digest}"
            existing = next((d for d in datasets if d.get("sha256") == digest), None)
            if existing:
                warn_banner(
                    f"Ce fichier est déjà importé ({html.escape(str(existing.get('filename')))}). Il est ouvert ci-dessous."
                )
                _persist_active_dataset(str(existing.get("dataset_id")))
            elif st.session_state.get("analyzer_last_upload_key") != file_key:
                if st.button("Importer ce fichier", type="primary", width="stretch"):
                    with st.spinner("Import en cours…"):
                        try:
                            meta = client.upload_dataset(
                                uploaded.name or "upload.csv",
                                content,
                                uploaded.type or "text/csv",
                            )
                        except ApiError as exc:
                            if exc.is_conflict or exc.code == "duplicate_dataset":
                                warn_banner("Ce fichier est déjà importé.")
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
                        f"Fichier importé : {html.escape(str(meta.get('filename')))}, "
                        f"{fmt_int(meta.get('row_count'))} lignes, "
                        f"{fmt_int(meta.get('column_count'))} colonnes."
                    )
                    try:
                        datasets = _load_datasets(client)
                    except ApiError as exc:
                        show_api_error(exc)
                        return datasets

    section("Fichiers déjà importés", "Cliquez sur « Ouvrir » pour reprendre un fichier.")

    if not datasets:
        empty_state("Aucun fichier importé", "Choisissez un fichier CSV pour commencer.")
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

    for row in history_rows:
        ds_id = row["dataset_id"]
        left, right = st.columns([5, 1])
        with left:
            st.markdown(
                f"**{row['Nom']}**, {fmt_int(row['Lignes'])} lignes, importé le {row['Importé le']}. "
                f"Analyse : {row['Détection'].lower()}."
            )
        with right:
            if st.button("Ouvrir", key=f"open_hist_{ds_id}", width="stretch"):
                _persist_active_dataset(ds_id)
                success_banner(f"Fichier ouvert : {html.escape(str(row['Nom']))}")
                st.rerun()

    dataset_id = _active_dataset_id(datasets)
    if not dataset_id:
        empty_state(
            "Aucun fichier ouvert",
            "Importez un fichier ou cliquez sur « Ouvrir ».",
        )
        return datasets

    meta = next((d for d in datasets if d.get("dataset_id") == dataset_id), {}) or {}
    status_payload = status_by_id.get(dataset_id) or _fetch_dataset_status(client, dataset_id)
    compat = status_payload.get("compatibility") or {}
    batch = status_payload.get("batch") or {}
    batch_status = str(batch.get("status") or "not_started")

    section("Fichier ouvert")
    kpi_row(
        [
            {"label": "paiements", "value": fmt_int(meta.get("row_count")), "hint": f"{fmt_int(meta.get('column_count'))} colonnes, {_fmt_bytes(meta.get('file_size'))}"},
            {"label": "lignes lisibles", "value": fmt_int(compat.get("valid_rows")), "hint": "Prêtes à être analysées", "tone": "cool"},
            {"label": "lignes ignorées", "value": fmt_int(compat.get("invalid_rows")), "hint": "Incomplètes ou incorrectes"},
        ]
    )
    st.markdown(
        f"{_status_badge(compat.get('status', ''), EXT_COMPAT_LABELS)} {_status_badge(batch_status, EXT_BATCH_LABELS)}",
        unsafe_allow_html=True,
    )
    if st.button("Fermer ce fichier", key="clear_active_dataset"):
        _persist_active_dataset(None)
        st.rerun()

    if not compat.get("scoring_allowed"):
        missing = compat.get("missing_columns") or []
        if missing:
            warn_banner("Colonnes manquantes : " + ", ".join(missing))
        st.caption("Ajoutez les colonnes manquantes au fichier, puis importez-le de nouveau.")
    else:
        if batch_status == "completed":
            c_det, c_val = st.columns(2)
            with c_det:
                if st.button("Revoir les résultats", width="stretch"):
                    _set_step(2)
                    st.rerun()
            with c_val:
                if st.button("Vérifier les alertes", type="primary", width="stretch"):
                    _set_step(3)
                    st.rerun()
        else:
            _nav_buttons(next_step=2, next_label="Continuer vers l'analyse")
    return datasets


def _render_detection(client: ApiClient, dataset_id: str) -> None:
    section(
        "Lancer l'analyse",
        "Le modèle lit chaque ligne et lui donne une note de 0 à 100. Une « fraude probable » reste un avis du modèle, "
        "pas une preuve.",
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
            "Refaire l'analyse",
            help="L'analyse précédente est archivée.",
            disabled=not scoring_ok,
            key=f"force_{dataset_id}",
        )
    can_launch = scoring_ok and batch_status != "running"
    if batch_status == "completed" and not force_rerun:
        can_launch = False
    with c1:
        launch = st.button(
            "Lancer l'analyse",
            type="primary",
            disabled=not can_launch,
            width="stretch",
        )

    if launch:
        with st.spinner("Analyse en cours…"):
            try:
                client.create_dataset_external_predictions(dataset_id, force=force_rerun)
                success_banner("Analyse terminée.")
                st.rerun()
            except ApiError as exc:
                show_api_error(exc)

    if batch_status == "failed":
        warn_banner(batch.get("error_message") or "L'analyse a échoué.")
    elif batch_status == "running":
        st.info("Une analyse est déjà en cours sur ce fichier.")
    elif batch_status != "completed":
        empty_state("Pas encore de résultats", "Cliquez sur « Lancer l'analyse ».")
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
            {"label": "paiements analysés", "value": fmt_int(scored), "hint": f"Sur {fmt_int(total)} lignes, {fmt_int(skipped)} ignorées"},
            {"label": "sans rien de suspect", "value": fmt_int(non_fraud), "hint": "Avis du modèle", "tone": "cool"},
            {"label": "fraudes probables", "value": fmt_int(fraud), "hint": f"{float(pct or 0):.1f} % du fichier".replace(".", ","), "tone": "hot"},
        ]
    )

    levels = batch.get("risk_level_distribution") or {}
    prefix = f"det_{dataset_id}"
    f1, f2 = st.columns(2)
    with f1:
        pred_filter = st.selectbox(
            "Avis du modèle", ["ALL", *PREDICTION_FR], format_func=lambda x: PREDICTION_FR.get(x, "Tous"), key=f"{prefix}_pred"
        )
    with f2:
        level_filter = st.selectbox(
            "Niveau de risque", ["ALL", *LEVEL_FR], format_func=lambda x: LEVEL_FR.get(x, "Tous"), key=f"{prefix}_level"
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
        section("Avis du modèle")
        dist = report.get("prediction_distribution") or {"FRAUD": fraud, "NON_FRAUD": non_fraud}
        st.plotly_chart(
            prediction_split(int(dist.get("FRAUD") or 0), int(dist.get("NON_FRAUD") or 0)),
            width="stretch",
            config={"displayModeBar": False},
        )
    with g2:
        section("Niveaux de risque")
        st.plotly_chart(
            risk_levels_horizontal(report.get("risk_level_distribution") or levels),
            width="stretch",
            config={"displayModeBar": False},
        )
    hist = report.get("score_histogram") or []
    if hist:
        section("Répartition des notes")
        st.plotly_chart(
            score_histogram_bars(hist),
            width="stretch",
            config={"displayModeBar": False},
        )

    section("Paiements analysés")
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
                    "Commerçant": _merchant(r.get("merchant")),
                    "Montant": r.get("amt"),
                    "Note de risque": r.get("risk_score"),
                    "Avis du modèle": PREDICTION_FR.get(str(r.get("prediction")), "—"),
                    "Niveau": LEVEL_FR.get(str(r.get("risk_level")), "—"),
                }
                for r in items
            ]
        )
        st.dataframe(table, width="stretch", hide_index=True, column_config={"Note de risque": NOTE_COLUMN})
        st.caption(f"{rows_payload.get('returned', 0)} lignes affichées sur {rows_payload.get('total', 0)}.")
    else:
        st.caption("Aucune ligne pour ces filtres.")

    try:
        csv_bytes, _ctype, count = client.get_dataset_external_analytics_export(
            dataset_id, "csv", params
        )
        st.download_button(
            f"Télécharger les résultats ({count or '—'} lignes)",
            data=csv_bytes,
            file_name=f"{dataset_id[:8]}_external_results.csv",
            mime="text/csv",
            width="stretch",
        )
    except ApiError as exc:
        show_api_error(exc)

    _nav_buttons(back=1, next_step=3, next_label="Vérifier les alertes")


def _alert_card(row: dict[str, Any]) -> None:
    score = float(row.get("risk_score") or 0)
    if row.get("prediction") == "FRAUD":
        title = "Fraude probable selon le modèle"
        text = "La note dépasse la limite très stricte de ce modèle (environ 91 sur 100)."
    else:
        title = "Risque élevé, mais le modèle n'a pas conclu à une fraude"
        text = "La note est haute sans atteindre la limite de ce modèle (environ 91 sur 100). Votre avis est donc essentiel."
    facts = [
        ("Montant", fmt_money(row.get("amt"))),
        ("Commerçant", _merchant(row.get("merchant"))),
        ("Catégorie", str(row.get("category") or "—").replace("_", " ")),
        ("Date", str(row.get("trans_date") or "—")),
        ("Note de risque", f"{score:.0f} sur 100"),
        ("Niveau", LEVEL_FR.get(str(row.get("risk_level")), "—")),
    ]
    dl = "".join(f"<div><dt>{k}</dt><dd>{html.escape(str(v))}</dd></div>" for k, v in facts)
    st.markdown(
        f'<div class="verdict hot"><h3>{title}</h3><p>{text}</p><dl>{dl}</dl></div>', unsafe_allow_html=True
    )


def _render_human_validation(client: ApiClient, dataset_id: str) -> None:
    # Décisions stockées dans le dossier du dataset : ni MongoDB, ni page Review ULB, ni évaluation Ground Truth.
    section(
        "Vérifier les alertes",
        "La liste contient les fraudes probables et les paiements à risque élevé ou critique, "
        "même quand le modèle n'a pas conclu à une fraude.",
    )

    try:
        status_payload = client.get_dataset_external_predictions(dataset_id)
    except ApiError as exc:
        show_api_error(exc)
        _nav_buttons(back=2)
        return
    if str((status_payload.get("batch") or {}).get("status")) != "completed":
        empty_state("Analyse à faire", "Lancez d'abord l'analyse à l'étape 2.")
        _nav_buttons(back=2)
        return

    filter_status = st.selectbox(
        "Alertes à afficher",
        ["PENDING_REVIEW", "ALL", "CONFIRMED_FRAUD", "FALSE_POSITIVE"],
        format_func=lambda s: {
            "PENDING_REVIEW": "En attente",
            "ALL": "Toutes",
            "CONFIRMED_FRAUD": "Fraudes confirmées",
            "FALSE_POSITIVE": "Fausses alertes",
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
            {"label": "à vérifier", "value": fmt_int(summary.get("pending_review")), "hint": f"Sur {fmt_int(summary.get('queue_total'))} alertes", "tone": "hot"},
            {"label": "fraudes confirmées", "value": fmt_int(summary.get("confirmed_fraud")), "hint": "Par une personne"},
            {"label": "fausses alertes", "value": fmt_int(summary.get("false_positive")), "hint": "Signalées à tort"},
        ]
    )

    items = payload.get("items") or []
    if not items:
        empty_state("Aucune alerte ici", "Changez le filtre pour voir les autres alertes.")
        _nav_buttons(back=2)
        return

    options = {
        f"Ligne {it.get('row_index')}, {_merchant(it.get('merchant'))}, note {it.get('risk_score')} sur 100 "
        f"({REVIEW_STATUS_FR.get(str(it.get('review_status')), it.get('review_status')).lower()})": it
        for it in items
    }
    pick = st.selectbox("Alerte à traiter", list(options.keys()), key=f"rev_pick_{dataset_id}")
    current = options[pick]

    _alert_card(current)

    reviewer = st.text_input("Votre nom", value="demo-analyst", key=f"rev_analyst_{dataset_id}")
    new_status = st.radio(
        "Votre décision",
        ["CONFIRMED_FRAUD", "FALSE_POSITIVE", "PENDING_REVIEW"],
        format_func=lambda s: REVIEW_STATUS_FR.get(s, s),
        horizontal=True,
        key=f"rev_status_{dataset_id}_{current.get('row_index')}",
    )
    comment = st.text_area(
        "Raison de votre décision (obligatoire)",
        value=current.get("comment") or "",
        key=f"rev_comment_{dataset_id}_{current.get('row_index')}",
    )

    if st.button("Enregistrer la décision", type="primary", width="stretch"):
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
                success_banner("Décision enregistrée.")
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

    section("Décisions déjà prises")
    if history:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Ligne": h.get("row_index"),
                        "Décision": REVIEW_STATUS_FR.get(
                            str(h.get("review_status")), h.get("review_status")
                        ),
                        "Raison": h.get("comment") or "",
                        "Vérifié par": h.get("reviewer_id") or "",
                        "Date": _fmt_dt(h.get("decided_at_utc")),
                    }
                    for h in history
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("Aucune décision finale pour l'instant.")

    _nav_buttons(back=2)


def render_dataset_analyzer() -> None:
    """Point d'entrée — navigation à 3 étapes (stepper horizontal uniquement)."""
    client = get_client()
    page_head("Analyser un fichier", "Faites lire au modèle tout un fichier de paiements, puis vérifiez ce qu'il signale.")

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
        warn_banner("Choisissez d'abord un fichier.")
        _set_step(1)
        st.rerun()
        return
    if step == 3 and active_id and not detection_done:
        warn_banner("Lancez d'abord l'analyse.")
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
