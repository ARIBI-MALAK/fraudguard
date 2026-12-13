"""Page Dataset Analyzer — import / profilage / validation via FastAPI uniquement."""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from app.client.api_client import ApiError, ApiClient, get_client
from app.components.charts import (
    amount_by_risk_bars,
    label_distribution_bar,
    missing_values_bar,
    prediction_donut,
    risk_levels_horizontal,
    score_histogram_bars,
)
from app.components.ui import (
    empty_state,
    fmt_int,
    kpi_row,
    show_api_error,
    success_banner,
    warn_banner,
)

COMPAT_LABELS = {
    "COMPATIBLE": ("Compatible", "badge-compat"),
    "PARTIALLY_COMPATIBLE": ("Partiellement compatible", "badge-partial"),
    "NOT_COMPATIBLE": ("Non compatible", "badge-incompat"),
}
QUALITY_LABELS = {
    "PASS": ("Conforme", "badge-pass"),
    "WARNINGS": ("Avertissements", "badge-warn-status"),
    "BLOCKING": ("Bloquant", "badge-block"),
}
BUSINESS_LABELS = {
    "LIKELY_CARD_TRANSACTIONS": ("Transactions carte probables", "badge-compat"),
    "POSSIBLY_RELATED": ("Possiblement lié", "badge-partial"),
    "UNRELATED": ("Non transactionnel", "badge-incompat"),
}
LABELS_STATUS = {
    "ABSENT": ("Absents", "badge-notreq"),
    "PRESENT_CLEAR": ("Présents (discrets)", "badge-info"),
    "PRESENT_AMBIGUOUS": ("Présents (ambigus)", "badge-warn-status"),
    "NOT_TRAINING_READY": ("Non prêts pour l'entraînement", "badge-incompat"),
}
REC_KIND_FR = {
    "observed_fact": "Observation",
    "automatic": "Recommandation",
}
REC_CAT_FR = {
    "business_observation": "Métier",
    "cleaning": "Nettoyage",
    "preparation": "Préparation",
    "ml_usage": "Usage ML",
    "separate_training": "Entraînement séparé",
    "conditions_before_ml": "Conditions préalables",
}
EXT_COMPAT_LABELS = {
    "COMPATIBLE": ("Compatible moteur externe", "badge-compat"),
    "COMPATIBLE_WITH_INVALID_ROWS": ("Compatible (lignes invalides ignorées)", "badge-partial"),
    "INCOMPATIBLE": ("Incompatible moteur externe", "badge-incompat"),
    "EMPTY": ("Vide", "badge-incompat"),
}
EXT_BATCH_LABELS = {
    "not_started": ("Non lancé", "badge-notreq"),
    "running": ("En cours", "badge-warn-status"),
    "completed": ("Terminé", "badge-compat"),
    "failed": ("Échoué", "badge-block"),
}


def _badge(text: str, css: str) -> str:
    return f'<span class="badge {css}">{text}</span>'


def _status_badge(status: str, mapping: dict[str, tuple[str, str]]) -> str:
    label, css = mapping.get(status, (status, "badge-notreq"))
    return _badge(label, css)


def _fmt_bytes(n: Any) -> str:
    try:
        value = int(n)
    except (TypeError, ValueError):
        return "—"
    if value < 1024:
        return f"{value} o"
    if value < 1024**2:
        return f"{value / 1024:.1f} Ko"
    return f"{value / (1024**2):.2f} Mo"


def _fmt_dt(value: Any) -> str:
    if not value:
        return "—"
    text = str(value).replace("T", " ").replace("+00:00", " UTC")
    return text[:19] + (" UTC" if "UTC" not in text else "")


def _safe_get(mapping: dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    cur: Any = mapping or {}
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key, default)
    return cur


def _load_datasets(client: ApiClient) -> list[dict[str, Any]]:
    listed = client.list_datasets()
    return list(listed.get("items") or [])


def _load_limits(client: ApiClient) -> dict[str, Any]:
    try:
        return client.get_dataset_limits()
    except ApiError:
        return {}


def _render_import(
    client: ApiClient,
    datasets: list[dict[str, Any]],
    limits: dict[str, Any],
) -> list[dict[str, Any]]:
    st.markdown('<div class="section-title">Import de dataset</div>', unsafe_allow_html=True)
    max_bytes = limits.get("max_upload_bytes")
    max_mib = limits.get("max_upload_mib")
    if max_bytes is not None:
        limit_txt = f"Limite API : <strong>{max_mib:g} MiB</strong> ({int(max_bytes):,} octets)."
    else:
        limit_txt = "Limite API indisponible pour le moment."
    st.markdown(
        f'<div class="analyzer-note">'
        f"Importez un CSV UTF-8 / UTF-8-SIG. {limit_txt} "
        "L'analyse repose uniquement sur l'API FraudGuard "
        "(aucun accès MongoDB, aucun entraînement). "
        "Le scoring External n'est jamais lancé automatiquement après l'import."
        "</div>",
        unsafe_allow_html=True,
    )
    help_txt = "UTF-8 ou UTF-8-SIG uniquement."
    if max_mib is not None:
        help_txt = f"UTF-8 ou UTF-8-SIG. Taille max. configurée par l'API : {max_mib:g} MiB."
    uploaded = st.file_uploader(
        "Fichier CSV",
        type=["csv"],
        accept_multiple_files=False,
        help=help_txt,
        key="analyzer_uploader",
    )
    if uploaded is None:
        return datasets

    content = uploaded.getvalue()
    if max_bytes is not None and len(content) > int(max_bytes):
        warn_banner(
            f"Fichier trop volumineux ({_fmt_bytes(len(content))}). "
            f"Limite autorisée par l'API : {max_mib:g} MiB ({int(max_bytes)} octets)."
        )
        return datasets

    digest = hashlib.sha256(content).hexdigest()
    file_key = f"{uploaded.name}:{uploaded.size}:{digest}"
    existing = next((d for d in datasets if d.get("sha256") == digest), None)
    if existing:
        warn_banner(
            f"Ce fichier a déjà été importé ({existing.get('filename')} — "
            f"id {existing.get('dataset_id')[:8]}…). Aucun nouvel upload."
        )
        st.session_state["analyzer_selected_id"] = existing.get("dataset_id")
        return datasets

    if st.session_state.get("analyzer_last_upload_key") == file_key:
        return datasets

    with st.spinner("Import en cours…"):
        try:
            meta = client.upload_dataset(uploaded.name or "upload.csv", content, uploaded.type or "text/csv")
        except ApiError as exc:
            if exc.is_conflict or exc.code == "duplicate_dataset":
                warn_banner("Dataset déjà présent (SHA-256 identique). Liste actualisée.")
                try:
                    datasets = _load_datasets(client)
                except ApiError as reload_exc:
                    show_api_error(reload_exc)
                return datasets
            show_api_error(exc)
            return datasets

    st.session_state["analyzer_last_upload_key"] = file_key
    success_banner(
        f"Import réussi : {meta.get('filename')} — {fmt_int(meta.get('row_count'))} lignes, "
        f"{fmt_int(meta.get('column_count'))} colonnes, {_fmt_bytes(meta.get('file_size'))}."
    )
    st.session_state["analyzer_selected_id"] = meta.get("dataset_id")
    try:
        return _load_datasets(client)
    except ApiError as exc:
        show_api_error(exc)
        return datasets


def _render_dataset_list(datasets: list[dict[str, Any]]) -> str | None:
    st.markdown('<div class="section-title">Datasets importés</div>', unsafe_allow_html=True)
    if not datasets:
        empty_state(
            "Aucun dataset importé",
            "Importez un fichier CSV pour démarrer l'analyse.",
        )
        return None

    rows = []
    for item in datasets:
        rows.append(
            {
                "Nom": item.get("filename"),
                "Importé le": _fmt_dt(item.get("imported_at")),
                "Lignes": item.get("row_count"),
                "Colonnes": item.get("column_count"),
                "Taille": _fmt_bytes(item.get("file_size")),
                "Statut": item.get("status"),
                "ID": item.get("dataset_id"),
            }
        )
    st.dataframe(pd.DataFrame(rows).drop(columns=["ID"]), use_container_width=True, hide_index=True)

    options = {f"{d.get('filename')} ({d.get('dataset_id', '')[:8]}…)": d.get("dataset_id") for d in datasets}
    selected_id = st.session_state.get("analyzer_selected_id")
    labels = list(options.keys())
    default_idx = 0
    if selected_id:
        for i, (_label, did) in enumerate(options.items()):
            if did == selected_id:
                default_idx = i
                break
    choice = st.selectbox("Dataset à analyser", labels, index=default_idx)
    dataset_id = options.get(choice)
    st.session_state["analyzer_selected_id"] = dataset_id
    return dataset_id


def _ensure_profile(client: ApiClient, dataset_id: str) -> dict[str, Any] | None:
    try:
        return client.get_dataset_profile(dataset_id)
    except ApiError as exc:
        if not exc.is_not_found:
            show_api_error(exc)
            return None
    with st.spinner("Génération du profilage…"):
        try:
            return client.create_dataset_profile(dataset_id, force=True)
        except ApiError as exc:
            show_api_error(exc)
            return None


def _ensure_validation(client: ApiClient, dataset_id: str) -> dict[str, Any] | None:
    try:
        return client.get_dataset_validation(dataset_id)
    except ApiError as exc:
        if not exc.is_not_found:
            show_api_error(exc)
            return None
    with st.spinner("Génération de la validation…"):
        try:
            return client.create_dataset_validation(dataset_id, force=True)
        except ApiError as exc:
            show_api_error(exc)
            return None


def _render_overview(meta: dict[str, Any], profile: dict[str, Any]) -> None:
    structure = profile.get("structure") or {}
    quality = profile.get("quality") or {}
    kpi_row(
        [
            {
                "label": "Lignes",
                "value": fmt_int(structure.get("row_count", meta.get("row_count"))),
                "hint": "Observations",
                "tone": "kpi-total",
            },
            {
                "label": "Colonnes",
                "value": fmt_int(structure.get("column_count", meta.get("column_count"))),
                "hint": "Variables",
                "tone": "kpi-info",
            },
            {
                "label": "Manquantes",
                "value": fmt_int(quality.get("missing_values_total")),
                "hint": "Valeurs nulles",
                "tone": "kpi-warn",
            },
            {
                "label": "Doublons",
                "value": fmt_int(quality.get("duplicate_rows")),
                "hint": "Lignes dupliquées",
                "tone": "kpi-warn",
            },
        ]
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("**Aperçu des données**")
        preview = structure.get("preview") or []
        if preview:
            st.dataframe(pd.DataFrame(preview), use_container_width=True, hide_index=True)
        else:
            empty_state("Aperçu indisponible", "Le rapport de profilage ne contient pas d'extrait.")
    with c2:
        st.markdown("**Types détectés**")
        kinds = structure.get("detected_types") or {}
        if kinds:
            st.dataframe(
                pd.DataFrame(
                    [{"Colonne": k, "Type détecté": v, "dtype pandas": (structure.get("dtypes") or {}).get(k)} for k, v in kinds.items()]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            empty_state("Types indisponibles", "")

    st.markdown("**Statistiques descriptives**")
    stats = profile.get("descriptive_stats") or {}
    numeric = stats.get("numeric") or {}
    categorical = stats.get("categorical") or {}
    if numeric:
        st.caption("Colonnes numériques")
        num_rows = []
        for col, s in numeric.items():
            num_rows.append(
                {
                    "Colonne": col,
                    "min": s.get("min"),
                    "max": s.get("max"),
                    "moyenne": s.get("mean"),
                    "médiane": s.get("median"),
                    "écart-type": s.get("std"),
                    "q25": s.get("q25"),
                    "q75": s.get("q75"),
                }
            )
        st.dataframe(pd.DataFrame(num_rows), use_container_width=True, hide_index=True)
    if categorical:
        st.caption("Colonnes catégorielles (extrait)")
        cat_rows = []
        for col, s in list(categorical.items())[:40]:
            top = s.get("top_values") or []
            top_txt = ", ".join(f"{t.get('value')} ({t.get('count')})" for t in top[:5])
            cat_rows.append({"Colonne": col, "Valeurs uniques": s.get("unique_count"), "Plus fréquentes": top_txt})
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)
    if not numeric and not categorical:
        empty_state("Pas de statistiques", "Aucune colonne exploitable dans le rapport.")


def _render_quality(profile: dict[str, Any]) -> None:
    quality = profile.get("quality") or {}
    missing = quality.get("missing_values_by_column") or {}
    st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
    st.plotly_chart(missing_values_bar(missing), use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

    blocks = [
        ("Lignes dupliquées", fmt_int(quality.get("duplicate_rows"))),
        ("Colonnes constantes", ", ".join(quality.get("constant_columns") or []) or "—"),
        ("Colonnes vides", ", ".join(quality.get("empty_columns") or []) or "—"),
        (
            "Valeurs infinies",
            ", ".join(f"{k} ({v})" for k, v in (quality.get("infinite_values_by_column") or {}).items()) or "—",
        ),
        (
            "Numériques invalides",
            ", ".join(f"{k} ({v})" for k, v in (quality.get("invalid_numeric_values_by_column") or {}).items()) or "—",
        ),
    ]
    st.dataframe(pd.DataFrame(blocks, columns=["Contrôle", "Résultat"]), use_container_width=True, hide_index=True)

    high = quality.get("high_cardinality_columns") or []
    if high:
        st.markdown("**Haute cardinalité**")
        st.dataframe(pd.DataFrame(high), use_container_width=True, hide_index=True)

    issues = quality.get("issues") or []
    if issues:
        st.markdown("**Problèmes signalés**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Code": i.get("code"),
                        "Sévérité": i.get("severity"),
                        "Colonne": i.get("column") or "—",
                        "Message": i.get("message"),
                    }
                    for i in issues
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def _render_labels(profile: dict[str, Any]) -> None:
    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Important :</strong> les labels du CSV sont des annotations source. "
        "Ils ne sont <em>pas</em> des décisions Human Review FraudGuard "
        "(En attente / Fraude confirmée / Faux positif). "
        "Aucune correspondance automatique du type « 1 = fraude » n'est appliquée."
        "</div>",
        unsafe_allow_html=True,
    )
    candidates = profile.get("label_candidates") or []
    if not candidates:
        empty_state("Aucun label candidat", "Aucune colonne Class / is_fraud / fraud / label détectée.")
        return

    for cand in candidates:
        col = cand.get("column")
        st.markdown(f"**Colonne candidate : `{col}`**")
        st.caption(cand.get("note") or "")
        counts = cand.get("value_counts") or {}
        st.markdown('<div class="chart-panel">', unsafe_allow_html=True)
        st.plotly_chart(
            label_distribution_bar(counts, title=f"Distribution observée — {col}"),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame([{"Valeur observée": k, "Occurrences": v} for k, v in counts.items()]),
            use_container_width=True,
            hide_index=True,
        )


def _render_validation(validation: dict[str, Any]) -> None:
    compat = validation.get("compatibility") or {}
    quality = validation.get("quality") or {}
    business = validation.get("business") or {}
    labels = validation.get("labels") or {}

    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Rapport D3 — contrat ULB uniquement</strong> "
        "(colonnes <code>Time</code>, <code>V1</code>…<code>V28</code>, <code>Amount</code>). "
        "Ce statut <em>n'autorise pas</em> et <em>ne bloque pas</em> le scoring du moteur External "
        "(onglet Prédiction externe, 13 champs métier)."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"{_status_badge(validation.get('compatibility_status', ''), COMPAT_LABELS)} "
        f"{_status_badge(validation.get('quality_status', ''), QUALITY_LABELS)} "
        f"{_status_badge(validation.get('business_status', ''), BUSINESS_LABELS)} "
        f"{_status_badge(validation.get('labels_status', ''), LABELS_STATUS)}",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="analyzer-note">{compat.get("summary") or business.get("summary") or ""}</div>',
        unsafe_allow_html=True,
    )

    scoring = compat.get("scoring_allowed")
    st.markdown(
        f"**Compatibilité ULB (référence D3) :** `{scoring}` — "
        "n'est **pas** le bouton de prédiction External. Aucun scoring ULB n'est lancé ici.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Colonnes manquantes (contrat modèle)**")
        missing = compat.get("missing_columns") or []
        if missing:
            st.code(", ".join(missing[:40]) + ("…" if len(missing) > 40 else ""))
        else:
            st.caption("Aucune.")
        near = compat.get("case_near_misses") or []
        if near:
            st.markdown("**Proches (casse différente — non renommés)**")
            st.dataframe(pd.DataFrame(near), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Colonnes inattendues**")
        unexpected = compat.get("unexpected_columns") or []
        if unexpected:
            st.code(", ".join(unexpected[:40]) + ("…" if len(unexpected) > 40 else ""))
        else:
            st.caption("Aucune.")
        mismatches = compat.get("type_mismatches") or []
        if mismatches:
            st.markdown("**Écarts de type**")
            st.dataframe(pd.DataFrame(mismatches), use_container_width=True, hide_index=True)

    issues = quality.get("issues") or []
    blocking = [i for i in issues if i.get("severity") == "blocking"]
    warnings = [i for i in issues if i.get("severity") == "warning"]
    st.markdown(f"**Problèmes bloquants :** {len(blocking)} — **Avertissements :** {len(warnings)}")
    if issues:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Sévérité": i.get("severity"),
                        "Code": i.get("code"),
                        "Colonne": i.get("column") or "—",
                        "Message": i.get("message"),
                    }
                    for i in issues
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    train = labels.get("training_readiness") or {}
    st.markdown("**Labels (préparation éventuelle)**")
    st.caption(train.get("justification") or labels.get("note") or "")
    for lim in train.get("limits") or []:
        st.markdown(f"- {lim}")

    st.caption(validation.get("disclaimer") or "")


def _render_external_batch(client: ApiClient, dataset_id: str) -> None:
    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Moteur External uniquement</strong> (contrat 13 champs, indépendant de la validation ULB D3). "
        "Les libellés <em>FRAUD</em> / <em>NON_FRAUD</em> sont des <strong>prédictions du modèle</strong>, "
        "pas des décisions humaines confirmées. Aucun entraînement. "
        "Un échec D3 ne bloque pas ce scoring ; un succès D3 ne l'autorise jamais à lui seul."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        status_payload = client.get_dataset_external_predictions(dataset_id)
    except ApiError as exc:
        show_api_error(exc)
        return

    compat = status_payload.get("compatibility") or {}
    batch = status_payload.get("batch") or {}

    st.markdown(
        f"{_status_badge(compat.get('status', ''), EXT_COMPAT_LABELS)} "
        f"{_status_badge(batch.get('status', 'not_started'), EXT_BATCH_LABELS)}",
        unsafe_allow_html=True,
    )
    st.caption(compat.get("summary") or "")

    scoring_ok = bool(compat.get("scoring_allowed"))
    batch_status = str(batch.get("status") or "not_started")

    col_a, col_b, col_c = st.columns(3)
    with col_b:
        force_rerun = st.checkbox(
            "Forcer un nouveau scoring",
            help="Archive le rapport précédent si le batch est déjà terminé.",
            disabled=not scoring_ok,
        )
    with col_c:
        refresh_compat = st.button("Rafraîchir compatibilité", use_container_width=True)

    can_launch = scoring_ok and batch_status not in {"running"}
    if batch_status == "completed" and not force_rerun:
        can_launch = False

    with col_a:
        launch = st.button(
            "Lancer la prédiction",
            type="primary",
            disabled=not can_launch,
            use_container_width=True,
        )

    if refresh_compat:
        with st.spinner("Analyse de compatibilité…"):
            try:
                client.get_dataset_external_compatibility(dataset_id, refresh=True)
                st.rerun()
            except ApiError as exc:
                show_api_error(exc)

    if launch:
        with st.spinner("Scoring par lots en cours…"):
            try:
                client.create_dataset_external_predictions(
                    dataset_id,
                    force=force_rerun,
                )
                success_banner("Batch de prédiction terminé.")
                st.rerun()
            except ApiError as exc:
                show_api_error(exc)

    st.caption(
        f"Scan complet : {compat.get('valid_rows', '—')} valides / "
        f"{compat.get('invalid_rows', '—')} invalides sur {compat.get('total_rows', '—')} lignes. "
        f"L'échantillon de {compat.get('sample_preview_limit', 400)} lignes n'est qu'un aperçu."
    )
    reasons = compat.get("skip_reason_counts") or {}
    if reasons:
        st.markdown("**Motifs de rejet (fichier entier, sans données personnelles)**")
        st.dataframe(
            pd.DataFrame([{"Motif": k, "Nombre": v} for k, v in reasons.items()]),
            use_container_width=True,
            hide_index=True,
        )

    if not scoring_ok:
        missing = compat.get("missing_columns") or []
        if missing:
            st.markdown("**Colonnes manquantes (contrat 13 champs External)**")
            st.code(", ".join(missing))
        sample_issues = compat.get("sample_issues") or []
        if sample_issues:
            st.markdown("**Aperçu d'erreurs (échantillon, codes de motif uniquement)**")
            st.dataframe(pd.DataFrame(sample_issues), use_container_width=True, hide_index=True)

    if batch_status == "completed":
        fraud = int(batch.get("fraud_predictions") or batch.get("predictions_fraud") or 0)
        non_fraud = int(batch.get("non_fraud_predictions") or batch.get("predictions_non_fraud") or 0)
        scored = int(batch.get("processed_rows") or batch.get("rows_scored") or 0)
        total = int(batch.get("total_rows") or batch.get("total_rows_read") or 0)
        skipped = int(batch.get("rows_skipped_invalid") or 0)
        pct = batch.get("fraud_percentage")
        coverage = batch.get("coverage") or "valid_rows_only"
        if skipped:
            st.warning(
                f"Traitement **partiel des lignes valides** ({scored} scorées, {skipped} ignorées "
                f"sur {total}) — ce n'est pas un scoring intégral du fichier."
            )
        kpi_row(
            [
                {"label": "Lignes (total)", "value": fmt_int(total), "hint": "Fichier", "tone": "kpi-total"},
                {"label": "Scorées (valides)", "value": fmt_int(scored), "hint": "Modèle", "tone": "kpi-info"},
                {"label": "Ignorées (invalides)", "value": fmt_int(skipped), "hint": "Non scorées", "tone": "kpi-warn"},
                {
                    "label": "% FRAUD (modèle)",
                    "value": f"{pct} %" if pct is not None else "—",
                    "hint": "Prédiction, pas décision",
                    "tone": "kpi-warn",
                },
            ]
        )
        kpi_row(
            [
                {"label": "Prédites FRAUD", "value": fmt_int(fraud), "hint": "Modèle", "tone": "kpi-danger"},
                {"label": "Prédites NON_FRAUD", "value": fmt_int(non_fraud), "hint": "Modèle", "tone": "kpi-ok"},
                {"label": "Couverture", "value": str(coverage), "hint": "Pas un scoring intégral si lignes ignorées"},
            ]
        )
        skip_batch = batch.get("skip_reason_counts") or {}
        if skip_batch:
            st.markdown("**Motifs des lignes ignorées au scoring**")
            st.dataframe(
                pd.DataFrame([{"Motif": k, "Nombre": v} for k, v in skip_batch.items()]),
                use_container_width=True,
                hide_index=True,
            )
        levels = batch.get("risk_level_distribution") or batch.get("risk_level_counts") or {}
        if levels:
            st.markdown("**Distribution des niveaux de risque**")
            st.dataframe(
                pd.DataFrame([{"Niveau": k, "Nombre": v} for k, v in levels.items()]),
                use_container_width=True,
                hide_index=True,
            )

        page_size = 50
        page = st.number_input("Page (résultats)", min_value=1, value=1, step=1)
        offset = (int(page) - 1) * page_size
        try:
            page_data = client.get_dataset_external_prediction_results(
                dataset_id, offset=offset, limit=page_size
            )
        except ApiError as exc:
            show_api_error(exc)
            return
        st.caption(
            f"{page_data.get('returned', 0)} ligne(s) affichée(s) · "
            f"total {page_data.get('total', 0)} · {page_data.get('note', '')}"
        )
        items = page_data.get("items") or []
        if items:
            st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
        st.link_button(
            "Exporter le CSV des prédictions",
            client.export_dataset_external_predictions_url(dataset_id),
            use_container_width=True,
        )

    elif batch_status == "failed":
        warn_banner(batch.get("error_message") or "Le batch a échoué.")
    elif batch_status == "running":
        st.info("Un batch est en cours sur ce dataset.")


def _analytics_query(dataset_id: str) -> dict[str, Any]:
    prefix = f"an_{dataset_id}"
    pred = st.session_state.get(f"{prefix}_pred", "ALL")
    level = st.session_state.get(f"{prefix}_level", "ALL")
    category = st.session_state.get(f"{prefix}_cat", "ALL")
    merchant = st.session_state.get(f"{prefix}_merch", "ALL")
    amt_min = st.session_state.get(f"{prefix}_amt_min")
    amt_max = st.session_state.get(f"{prefix}_amt_max")
    score_min = st.session_state.get(f"{prefix}_score_min", 0)
    score_max = st.session_state.get(f"{prefix}_score_max", 100)
    min_vol = st.session_state.get(f"{prefix}_min_vol", 3)
    params: dict[str, Any] = {"merchant_min_volume": int(min_vol)}
    if pred and pred != "ALL":
        params["prediction"] = pred
    if level and level != "ALL":
        params["risk_level"] = level
    if category and category != "ALL":
        params["category"] = category
    if merchant and merchant != "ALL":
        params["merchant"] = merchant
    if st.session_state.get(f"{prefix}_amt_on") and amt_min not in (None, ""):
        params["amt_min"] = amt_min
    if st.session_state.get(f"{prefix}_amt_on") and amt_max not in (None, ""):
        params["amt_max"] = amt_max
    if score_min not in (None, ""):
        params["score_min"] = int(score_min)
    if score_max not in (None, ""):
        params["score_max"] = int(score_max)
    return params


def _render_external_analytics(client: ApiClient, dataset_id: str, batch: dict[str, Any] | None = None) -> None:
    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Analyse des résultats existants</strong> — aucune nouvelle prédiction, "
        "aucun entraînement. Les libellés FRAUD / NON_FRAUD sont des <em>prédictions du modèle</em>, "
        "pas des fraudes confirmées. Le taux affiché est un <em>taux de prédiction</em>."
        "</div>",
        unsafe_allow_html=True,
    )
    if batch is None:
        try:
            status_payload = client.get_dataset_external_predictions(dataset_id)
        except ApiError as exc:
            show_api_error(exc)
            return
        batch = status_payload.get("batch") or {}
    status = str(batch.get("status") or "not_started")
    if status != "completed":
        empty_state(
            "Analytics indisponibles",
            "Lancez un batch External terminé dans l'onglet Prédiction externe avant d'analyser les résultats.",
        )
        return

    prefix = f"an_{dataset_id}"
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.selectbox("Prédiction", ["ALL", "FRAUD", "NON_FRAUD"], key=f"{prefix}_pred")
    with f2:
        st.selectbox("Niveau de risque", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"], key=f"{prefix}_level")
    with f3:
        st.number_input("Score min", min_value=0, max_value=100, value=0, step=1, key=f"{prefix}_score_min")
    with f4:
        st.number_input("Score max", min_value=0, max_value=100, value=100, step=1, key=f"{prefix}_score_max")

    params = _analytics_query(dataset_id)
    try:
        report = client.get_dataset_external_analytics(dataset_id, params)
    except ApiError as exc:
        show_api_error(exc)
        return

    dims = report.get("available_dimensions") or {}
    options = report.get("filter_options") or {}
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        cats = ["ALL", *(options.get("categories") or [])]
        st.selectbox("Catégorie", cats, key=f"{prefix}_cat", disabled=not dims.get("category"))
    with a2:
        merchs = ["ALL", *(options.get("merchants") or [])]
        st.selectbox("Merchant", merchs, key=f"{prefix}_merch", disabled=not dims.get("merchant"))
    with a3:
        st.checkbox("Filtrer par montant", key=f"{prefix}_amt_on", disabled=not dims.get("amt"))
        st.number_input(
            "Montant min",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key=f"{prefix}_amt_min",
            disabled=not dims.get("amt") or not st.session_state.get(f"{prefix}_amt_on"),
        )
    with a4:
        st.number_input(
            "Montant max",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key=f"{prefix}_amt_max",
            disabled=not dims.get("amt") or not st.session_state.get(f"{prefix}_amt_on"),
        )
    st.number_input(
        "Volume min. merchant (agrégats)",
        min_value=1,
        value=3,
        step=1,
        key=f"{prefix}_min_vol",
        help="Les marchands sous ce volume sont exclus des tableaux d'agrégats pour éviter la surinterprétation.",
    )

    params = _analytics_query(dataset_id)
    if not dims.get("amt") or not st.session_state.get(f"{prefix}_amt_on"):
        params.pop("amt_min", None)
        params.pop("amt_max", None)
    try:
        report = client.get_dataset_external_analytics(dataset_id, params)
    except ApiError as exc:
        show_api_error(exc)
        return

    kpis = report.get("kpis") or {}
    batch_meta = report.get("batch") or {}
    coverage = str(kpis.get("coverage") or "VALID_ROWS_ONLY")
    st.caption(report.get("note") or "")
    if coverage == "VALID_ROWS_ONLY":
        st.warning(
            "Couverture VALID_ROWS_ONLY : les statistiques portent uniquement sur les lignes "
            f"scorées ({batch_meta.get('processed_rows')} / {batch_meta.get('total_rows')}), "
            "pas sur le fichier entier."
        )

    kpi_row(
        [
            {
                "label": "Total dataset",
                "value": fmt_int(kpis.get("dataset_total_rows")),
                "hint": "Lignes du CSV",
                "tone": "kpi-total",
            },
            {
                "label": "Traitées (filtre)",
                "value": fmt_int(kpis.get("processed_rows")),
                "hint": "Lignes scorées filtrées",
                "tone": "kpi-info",
            },
            {
                "label": "Ignorées (batch)",
                "value": fmt_int(kpis.get("rows_skipped_invalid")),
                "hint": "Non scorées",
                "tone": "kpi-warn",
            },
            {
                "label": "Couverture",
                "value": coverage,
                "hint": "FULL ou VALID_ROWS_ONLY",
            },
        ]
    )
    kpi_row(
        [
            {
                "label": "Prédites FRAUD",
                "value": fmt_int(kpis.get("fraud_predictions")),
                "hint": "Modèle, pas confirmé",
                "tone": "kpi-danger",
            },
            {
                "label": "Prédites NON_FRAUD",
                "value": fmt_int(kpis.get("non_fraud_predictions")),
                "hint": "Modèle",
                "tone": "kpi-ok",
            },
            {
                "label": "Taux de prédiction FRAUD",
                "value": f"{kpis.get('fraud_prediction_rate')} %",
                "hint": "Pas un taux de fraude réel",
                "tone": "kpi-warn",
            },
            {
                "label": "HIGH / CRITICAL",
                "value": fmt_int(kpis.get("high_critical_count")),
                "hint": "Prédictions à risque élevé",
                "tone": "kpi-warn",
            },
        ]
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            prediction_donut(
                int((report.get("prediction_distribution") or {}).get("FRAUD") or 0),
                int((report.get("prediction_distribution") or {}).get("NON_FRAUD") or 0),
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            risk_levels_horizontal(report.get("risk_level_distribution") or {}),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    st.plotly_chart(
        score_histogram_bars(report.get("score_histogram") or []),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    if dims.get("category"):
        st.markdown("**Analyse par catégorie** (taux de *prédiction*, pas de fraude réelle)")
        cats = report.get("categories") or []
        if cats:
            st.dataframe(pd.DataFrame(cats), use_container_width=True, hide_index=True)
        else:
            st.caption("Aucune catégorie après filtres.")
    else:
        st.caption("Colonne `category` absente du CSV original — agrégats catégorie non disponibles.")

    if dims.get("merchant"):
        st.markdown(
            "**Analyse par merchant** — un merchant n'est pas « frauduleux » : "
            "seules certaines transactions ont reçu une prédiction FRAUD."
        )
        merchs = report.get("merchants") or []
        if merchs:
            st.dataframe(pd.DataFrame(merchs), use_container_width=True, hide_index=True)
        else:
            st.caption("Aucun merchant au-dessus du volume minimum après filtres.")
    else:
        st.caption("Colonne `merchant` absente du CSV original — agrégats merchant non disponibles.")

    if dims.get("amt"):
        amounts = report.get("amounts") or {}
        st.markdown("**Analyse des montants** (lignes scorées uniquement)")
        kpi_row(
            [
                {
                    "label": "Montant total traité",
                    "value": fmt_int(amounts.get("processed_amount_sum")),
                    "hint": "Somme amt scorée",
                },
                {
                    "label": "Montant prédit FRAUD",
                    "value": fmt_int(amounts.get("fraud_amount_sum")),
                    "hint": "Prédiction modèle",
                    "tone": "kpi-danger",
                },
                {
                    "label": "amt moyen",
                    "value": str(amounts.get("mean_amount") if amounts.get("mean_amount") is not None else "—"),
                },
                {
                    "label": "amt moyen FRAUD / NON_FRAUD",
                    "value": (
                        f"{amounts.get('mean_amount_fraud')} / {amounts.get('mean_amount_non_fraud')}"
                    ),
                },
            ]
        )
        st.plotly_chart(
            amount_by_risk_bars(amounts.get("by_risk_level") or []),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.caption("Colonne `amt` absente — analyse des montants non disponible.")

    st.markdown("**Transactions scorées (sans PII)**")
    page = st.number_input("Page", min_value=1, value=1, step=1, key=f"{prefix}_page")
    page_size = 50
    row_params = {k: v for k, v in params.items() if k != "merchant_min_volume"}
    row_params.update({"offset": (int(page) - 1) * page_size, "limit": page_size})
    try:
        page_data = client.get_dataset_external_analytics_rows(dataset_id, row_params)
    except ApiError as exc:
        show_api_error(exc)
        return
    st.caption(
        f"{page_data.get('returned', 0)} ligne(s) · total filtré {page_data.get('total', 0)} · "
        f"{page_data.get('note', '')}"
    )
    items = page_data.get("items") or []
    if items:
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)

    st.markdown("**Exports filtrés (sans PII)**")
    e1, e2, e3 = st.columns(3)
    export_params = {k: v for k, v in params.items() if k != "merchant_min_volume" or True}
    with e1:
        if st.button("Préparer CSV filtré", key=f"{prefix}_csv"):
            try:
                content, _, n = client.get_dataset_external_analytics_export(dataset_id, "csv", export_params)
                st.session_state[f"{prefix}_csv_bytes"] = content
                st.session_state[f"{prefix}_csv_n"] = n
            except ApiError as exc:
                show_api_error(exc)
        data = st.session_state.get(f"{prefix}_csv_bytes")
        if data:
            st.download_button(
                f"Télécharger CSV ({st.session_state.get(f'{prefix}_csv_n') or '?'} lignes)",
                data=data,
                file_name=f"{dataset_id}_analytics.csv",
                mime="text/csv",
                key=f"{prefix}_dl_csv",
            )
    with e2:
        if st.button("Préparer stats JSON", key=f"{prefix}_st"):
            try:
                content, _, _ = client.get_dataset_external_analytics_export(dataset_id, "stats", export_params)
                st.session_state[f"{prefix}_stats_bytes"] = content
            except ApiError as exc:
                show_api_error(exc)
        data = st.session_state.get(f"{prefix}_stats_bytes")
        if data:
            st.download_button(
                "Télécharger statistiques",
                data=data,
                file_name=f"{dataset_id}_analytics_stats.json",
                mime="application/json",
                key=f"{prefix}_dl_st",
            )
    with e3:
        if st.button("Préparer rapport JSON", key=f"{prefix}_rp"):
            try:
                content, _, _ = client.get_dataset_external_analytics_export(dataset_id, "report", export_params)
                st.session_state[f"{prefix}_report_bytes"] = content
            except ApiError as exc:
                show_api_error(exc)
        data = st.session_state.get(f"{prefix}_report_bytes")
        if data:
            st.download_button(
                "Télécharger rapport",
                data=data,
                file_name=f"{dataset_id}_analytics_report.json",
                mime="application/json",
                key=f"{prefix}_dl_rp",
            )


def _metric_cell(metric: dict[str, Any] | None) -> str:
    if not metric:
        return "—"
    if metric.get("status") != "ok" or metric.get("value") is None:
        return "indisponible"
    val = metric.get("value")
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return str(val)


def _render_external_evaluation(client: ApiClient, dataset_id: str) -> None:
    st.markdown(
        '<div class="analyzer-note">'
        "<strong>Évaluation Ground Truth</strong> — compare les <em>prédictions déjà stockées</em> "
        "à une colonne 0/1 choisie manuellement. Aucun rescoring, aucun entraînement, "
        "aucun changement de seuil. <code>is_fraud</code> n'est pas fiable par défaut."
        "</div>",
        unsafe_allow_html=True,
    )
    try:
        status_payload = client.get_dataset_external_predictions(dataset_id)
    except ApiError as exc:
        show_api_error(exc)
        return
    batch = status_payload.get("batch") or {}
    if str(batch.get("status") or "") != "completed":
        empty_state(
            "Évaluation indisponible",
            "Un batch External COMPLETED est requis avant de comparer les labels.",
        )
        return

    prefix = f"ev_{dataset_id}"
    if st.button("Détecter les colonnes candidates", key=f"{prefix}_detect"):
        try:
            st.session_state[f"{prefix}_labels"] = client.get_dataset_external_evaluation_labels(dataset_id)
        except ApiError as exc:
            show_api_error(exc)
            return

    labels = st.session_state.get(f"{prefix}_labels")
    if labels:
        cands = labels.get("candidates") or []
        if not cands:
            st.warning("Aucune colonne candidate (is_fraud / Class / fraud / label / target).")
        else:
            st.markdown("**Colonnes candidates** (distributions ; mapping 0/1 non automatique)")
            st.dataframe(pd.DataFrame(cands), use_container_width=True, hide_index=True)
        st.caption(labels.get("note") or "")
        names = [c.get("column") for c in cands if c.get("column")]
        choice = st.selectbox("Colonne Ground Truth", names or ["—"], key=f"{prefix}_col")
        st.markdown("**Mapping exigé :** `0` → NON_FRAUD · `1` → FRAUD")
        confirm = st.checkbox(
            "Je confirme que la colonne choisie utilise uniquement 0 et 1 avec ce mapping.",
            key=f"{prefix}_ok",
        )
        force = st.checkbox("Remplacer une évaluation existante (archivage)", key=f"{prefix}_force")
        launch = st.button(
            "Lancer l'évaluation",
            type="primary",
            disabled=not confirm or not names,
            key=f"{prefix}_go",
        )
        if launch and choice and choice != "—":
            with st.spinner("Évaluation en cours (sans rescoring)…"):
                try:
                    report = client.create_dataset_external_evaluation(
                        dataset_id,
                        label_column=choice,
                        force=force,
                    )
                    st.session_state[f"{prefix}_report"] = report
                    success_banner("Évaluation terminée.")
                except ApiError as exc:
                    show_api_error(exc)
    else:
        st.caption("Détectez d'abord les colonnes candidates. L'évaluation n'est jamais lancée automatiquement.")

    report = st.session_state.get(f"{prefix}_report")
    if report is None:
        try:
            report = client.get_dataset_external_evaluation(dataset_id)
            st.session_state[f"{prefix}_report"] = report
        except ApiError as exc:
            if not exc.is_not_found:
                show_api_error(exc)
            return

    if not report:
        return

    align = report.get("alignment") or {}
    kpi_row(
        [
            {"label": "Lignes scorées", "value": fmt_int(align.get("scored_rows")), "hint": "Batch"},
            {"label": "Labels valides (fichier)", "value": fmt_int(align.get("valid_labels_in_file"))},
            {"label": "Lignes évaluées", "value": fmt_int(align.get("evaluated_rows")), "hint": "scorées ∩ labels 0/1"},
            {
                "label": "Exclues",
                "value": fmt_int(
                    int(align.get("excluded_missing_label") or 0)
                    + int(align.get("excluded_invalid_label") or 0)
                ),
                "hint": "labels manquants/invalides",
                "tone": "kpi-warn",
            },
        ]
    )
    st.caption(
        f"Couverture d'évaluation : {align.get('evaluation_coverage_pct')} % des lignes scorées. "
        f"Lignes non scorées avec label valide : {align.get('unscored_with_valid_label')}. "
        "L'évaluation ne porte que sur les lignes scorées avec Ground Truth 0/1."
    )
    cm = report.get("confusion_matrix") or {}
    st.markdown("**Matrice de confusion** (prédiction stockée vs label)")
    st.dataframe(
        pd.DataFrame(
            [
                {" ": "Actual FRAUD (1)", "Pred FRAUD": cm.get("tp"), "Pred NON_FRAUD": cm.get("fn")},
                {" ": "Actual NON_FRAUD (0)", "Pred FRAUD": cm.get("fp"), "Pred NON_FRAUD": cm.get("tn")},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    metrics = report.get("metrics") or {}
    st.markdown("**Métriques** (accuracy secondaire ; PR-AUC/ROC-AUC sur risk_score/100)")
    st.dataframe(
        pd.DataFrame(
            [
                {"Métrique": k, "Valeur": _metric_cell(metrics.get(k))}
                for k in (
                    "precision",
                    "recall",
                    "f1",
                    "f2",
                    "accuracy",
                    "specificity",
                    "false_positive_rate",
                    "pr_auc",
                    "roc_auc",
                )
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(report.get("score_note") or "")
    st.markdown("**Labels réels par niveau de risque prédit** (le niveau n'est pas une preuve de fraude)")
    risk = report.get("risk_level_evaluation") or []
    if risk:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Risk Level": r.get("risk_level"),
                        "Total": r.get("total"),
                        "Actual Fraud": r.get("actual_fraud"),
                        "Actual Non-Fraud": r.get("actual_non_fraud"),
                        "Actual Fraud Rate": r.get("actual_fraud_rate"),
                    }
                    for r in risk
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    for lim in report.get("limits") or []:
        st.markdown(f"- {lim}")
    if st.button("Exporter le rapport JSON", key=f"{prefix}_exp"):
        try:
            data = client.get_dataset_external_evaluation_export(dataset_id)
            st.session_state[f"{prefix}_exp_bytes"] = data
        except ApiError as exc:
            show_api_error(exc)
    data = st.session_state.get(f"{prefix}_exp_bytes")
    if data:
        st.download_button(
            "Télécharger evaluation_report.json",
            data=data,
            file_name=f"{dataset_id}_external_evaluation.json",
            mime="application/json",
            key=f"{prefix}_dl_ev",
        )


def _render_recommendations(validation: dict[str, Any]) -> None:
    recs = validation.get("recommendations") or []
    if not recs:
        empty_state("Aucune recommandation", "Le rapport de validation ne contient pas de recommandations.")
        return

    observations = [r for r in recs if r.get("kind") == "observed_fact"]
    actions = [r for r in recs if r.get("kind") != "observed_fact"]

    if observations:
        st.markdown("**Observations (faits)**")
        for rec in observations:
            _render_rec(rec)
    if actions:
        st.markdown("**Actions recommandées**")
        for rec in actions:
            _render_rec(rec)


def _render_rec(rec: dict[str, Any]) -> None:
    priority = str(rec.get("priority") or "medium")
    css = f"rec-item rec-{priority}" if priority in {"high", "medium", "low"} else "rec-item"
    kind = REC_KIND_FR.get(str(rec.get("kind")), str(rec.get("kind")))
    cat = REC_CAT_FR.get(str(rec.get("category")), str(rec.get("category")))
    st.markdown(
        f'<div class="{css}"><div class="rec-kind">{kind} · {cat} · priorité {priority}</div>'
        f"{rec.get('message')}</div>",
        unsafe_allow_html=True,
    )


def _render_analysis(client: ApiClient, dataset_id: str, datasets: list[dict[str, Any]]) -> None:
    meta = next((d for d in datasets if d.get("dataset_id") == dataset_id), None)
    if meta is None:
        try:
            meta = client.get_dataset(dataset_id)
        except ApiError as exc:
            show_api_error(exc)
            return

    st.markdown('<div class="section-title">Analyse du dataset</div>', unsafe_allow_html=True)
    st.markdown(
        f"**{meta.get('filename')}** · importé le {_fmt_dt(meta.get('imported_at'))} · "
        f"{_fmt_bytes(meta.get('file_size'))} · SHA `{str(meta.get('sha256', ''))[:12]}…`"
    )

    actions = st.columns(3)
    with actions[0]:
        regen_profile = st.button("Régénérer le profilage", use_container_width=True)
    with actions[1]:
        regen_validation = st.button("Régénérer la validation", use_container_width=True)
    with actions[2]:
        st.caption("Les rapports sont fournis par l'API.")

    profile: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None

    if regen_profile:
        with st.spinner("Régénération du profilage…"):
            try:
                profile = client.create_dataset_profile(dataset_id, force=True)
                success_banner("Profilage régénéré.")
            except ApiError as exc:
                show_api_error(exc)
    if regen_validation:
        with st.spinner("Régénération de la validation…"):
            try:
                validation = client.create_dataset_validation(dataset_id, force=True)
                success_banner("Validation régénérée.")
            except ApiError as exc:
                show_api_error(exc)

    if profile is None:
        profile = _ensure_profile(client, dataset_id)
    if profile is None:
        return
    if validation is None:
        validation = _ensure_validation(client, dataset_id)

    tabs = st.tabs(
        [
            "Vue d'ensemble",
            "Qualité des données",
            "Analyse des labels",
            "Validation ULB (D3)",
            "Prédiction externe",
            "Analyse des résultats",
            "Évaluation Ground Truth",
            "Recommandations",
        ]
    )
    with tabs[0]:
        _render_overview(meta, profile)
    with tabs[1]:
        _render_quality(profile)
    with tabs[2]:
        _render_labels(profile)
    with tabs[3]:
        if validation is None:
            empty_state("Validation indisponible", "Lancez la génération du rapport D3.")
        else:
            _render_validation(validation)
    with tabs[4]:
        _render_external_batch(client, dataset_id)
    with tabs[5]:
        _render_external_analytics(client, dataset_id)
    with tabs[6]:
        _render_external_evaluation(client, dataset_id)
    with tabs[7]:
        if validation is None:
            empty_state("Recommandations indisponibles", "Elles sont fournies par le rapport de validation.")
        else:
            _render_recommendations(validation)


def render_dataset_analyzer() -> None:
    """Point d'entrée de la page Dataset Analyzer."""
    client = get_client()
    st.markdown(
        '<div class="analyzer-note">'
        "Les datasets importés sont isolés du flux opérationnel FraudGuard (pas de MongoDB). "
        "Deux rapports indépendants : <strong>validation ULB (D3)</strong> "
        "et <strong>compatibilité External (13 champs)</strong>. "
        "Seul l'onglet Prédiction externe lance le scoring business, sur action explicite."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        datasets = _load_datasets(client)
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    limits = _load_limits(client)

    left, right = st.columns([1, 1.15])
    with left:
        datasets = _render_import(client, datasets, limits)
    with right:
        dataset_id = _render_dataset_list(datasets)

    if dataset_id:
        st.divider()
        _render_analysis(client, dataset_id, datasets)
