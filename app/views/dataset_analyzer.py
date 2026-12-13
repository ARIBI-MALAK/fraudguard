"""Page Dataset Analyzer — import / profilage / validation via FastAPI uniquement."""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from app.client.api_client import ApiError, ApiClient, get_client
from app.components.charts import label_distribution_bar, missing_values_bar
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
        "(aucun accès MongoDB, aucun scoring, aucun entraînement)."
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
        f"**Scoring autorisé (backend) :** `{scoring}` — "
        "cette page n'effectue aucun scoring ni entraînement.",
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
            "Validation & compatibilité",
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
        if validation is None:
            empty_state("Recommandations indisponibles", "Elles sont fournies par le rapport de validation.")
        else:
            _render_recommendations(validation)


def render_dataset_analyzer() -> None:
    """Point d'entrée de la page Dataset Analyzer."""
    client = get_client()
    st.markdown(
        '<div class="analyzer-note">'
        "Les datasets importés sont isolés du flux opérationnel FraudGuard. "
        "Cette page ne lit ni n'écrit dans les transactions live, et n'appelle pas le moteur de détection."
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
