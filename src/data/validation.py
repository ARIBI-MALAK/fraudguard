"""Dataset validation, model-compatibility & recommendations (Phase D3).

Consumes the D2 profiling report as the primary analysis source. Reads the
imported CSV only for supplemental read-only checks (amounts, dates, ID
duplicates). Never scores, trains, renames columns, or writes to MongoDB.
Never modifies ``original.csv`` or the ULB pipeline.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.config import Settings, get_settings
from src.data.imports import (
    ORIGINAL_FILE,
    DatasetStorageError,
    get_import,
    import_paths,
)
from src.data.profiling import (
    DatasetProfileNotFoundError,
    get_profile,
    profile_dataset,
)
from src.data.report import file_sha256
from src.data.schema import TARGET_COLUMN, V_COLUMNS
from src.models.persistence import METADATA_FILE as MODEL_METADATA_FILE
from src.preprocessing.features import CONFIG_A, CONFIG_B, FEATURE_CONFIGS, SCALED_COLUMNS

VALIDATION_VERSION = 1

CompatibilityStatus = Literal["COMPATIBLE", "PARTIALLY_COMPATIBLE", "NOT_COMPATIBLE"]
BusinessStatus = Literal["LIKELY_CARD_TRANSACTIONS", "POSSIBLY_RELATED", "UNRELATED"]
QualityStatus = Literal["PASS", "WARNINGS", "BLOCKING"]
LabelsStatus = Literal["ABSENT", "PRESENT_CLEAR", "PRESENT_AMBIGUOUS", "NOT_TRAINING_READY"]

_AMOUNT_RE = re.compile(r"^(amount|amt|montant|transaction_?amount|txn_?amount|value)$", re.I)
_ID_RE = re.compile(r"^(id|transaction_?id|txn_?id|tx_?id|uuid|reference)$", re.I)
_DATE_RE = re.compile(r"^(time|date|datetime|timestamp|trans_?date|txn_?date|created_?at)$", re.I)
_MERCHANT_RE = re.compile(r"^(merchant|merchant_?id|merchant_?name|shop|vendor|commercant)$", re.I)
_CURRENCY_RE = re.compile(r"^(currency|currency_?code|ccy|devise)$", re.I)
_CARD_RE = re.compile(r"^(card|card_?id|card_?number|pan|masked_?pan)$", re.I)

_ULB_V_SET = set(V_COLUMNS)
_BINARY_HINTS = frozenset({"0", "1", "0.0", "1.0", "true", "false", "yes", "no", "y", "n", "fraud", "normal", "legit"})

_DISCLAIMER = (
    "Compatibility describes exact column-name and type match with the current FraudGuard "
    "detection-engine input contract. It is not proof of performance, reliability, or "
    "suitability for production scoring. No prediction, scoring, or training was performed. "
    "CSV labels are not FraudGuard Human Review decisions."
)


class DatasetValidationError(Exception):
    """Validation could not run (HTTP 422)."""

    def __init__(self, message: str, *, field: str = "dataset_id") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class DatasetValidationNotFoundError(Exception):
    """No saved validation report (HTTP 404)."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def _issue(
    code: str,
    message: str,
    *,
    severity: Literal["blocking", "warning", "info"] = "warning",
    column: str | None = None,
    evidence: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {"code": code, "severity": severity, "message": message}
    if column is not None:
        item["column"] = column
    if evidence is not None:
        item["evidence"] = evidence
    return item


def _recommendation(
    category: str,
    message: str,
    *,
    kind: Literal["automatic", "observed_fact"] = "automatic",
    priority: str = "medium",
) -> dict[str, Any]:
    return {
        "category": category,
        "kind": kind,
        "priority": priority,
        "message": message,
    }


def load_model_input_contract(settings: Settings | None = None) -> dict[str, Any]:
    """Read-only contract from ``models/model_metadata.json`` (+ static preprocessing facts)."""
    cfg = settings or get_settings()
    meta_path = Path(cfg.model_dir) / MODEL_METADATA_FILE
    if not meta_path.is_file():
        # Fallback to static B_no_time contract (matches production default when metadata missing)
        feature_names = list(FEATURE_CONFIGS[CONFIG_B])
        return {
            "source": "static_fallback",
            "feature_names": feature_names,
            "feature_config": CONFIG_B,
            "has_time": False,
            "scaled_columns": [c for c in feature_names if c in SCALED_COLUMNS],
            "passthrough_columns": [c for c in feature_names if c not in SCALED_COLUMNS],
            "target_never_input": TARGET_COLUMN,
            "time_handling": (
                "Time is not part of the current model feature_names (feature_config B_no_time). "
                "If present in a CSV it is ignored by the scoring path."
            ),
            "notes": [
                "Fallback contract used because model_metadata.json was not found.",
                "Column names must match exactly; no renaming is applied.",
            ],
        }

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetStorageError("Could not read model metadata for compatibility checks.") from exc

    feature_names = list(meta.get("feature_names") or FEATURE_CONFIGS[CONFIG_B])
    feature_config = str(meta.get("feature_config") or (CONFIG_A if "Time" in feature_names else CONFIG_B))
    has_time = bool(meta.get("has_time", "Time" in feature_names))
    return {
        "source": str(meta_path.name),
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "feature_names": feature_names,
        "feature_config": feature_config,
        "has_time": has_time,
        "scaled_columns": [c for c in feature_names if c in SCALED_COLUMNS],
        "passthrough_columns": [c for c in feature_names if c not in SCALED_COLUMNS],
        "target_never_input": TARGET_COLUMN,
        "time_handling": (
            "Time is included in model inputs and StandardScaler-scaled."
            if has_time
            else (
                "Time is not part of the current model feature_names "
                f"(feature_config {feature_config}). If present in a CSV it is ignored by the scoring path; "
                "it must not be renamed or invented to force compatibility."
            )
        ),
        "preprocessing": {
            "scaler": "StandardScaler",
            "scaled_when_present": list(SCALED_COLUMNS),
            "v_features": "passthrough (expected PCA-like numeric components)",
            "input_dtype": "float64 finite values required at scoring time",
        },
        "notes": [
            "Compatibility requires exact column names as listed in feature_names.",
            "Class/label columns must never be used as model inputs.",
            "Compatibility is not a performance or reliability guarantee.",
        ],
    }


def _match_columns(columns: list[str], pattern: re.Pattern[str]) -> list[str]:
    return [c for c in columns if pattern.match(str(c).strip())]


def _ensure_profile(dataset_id: str, settings: Settings) -> dict[str, Any]:
    try:
        return get_profile(dataset_id, settings)
    except DatasetProfileNotFoundError:
        return profile_dataset(dataset_id, settings=settings, force=True)


def _business_analysis(profile: dict[str, Any]) -> dict[str, Any]:
    columns = [str(c) for c in profile.get("structure", {}).get("columns", [])]
    observations = list(profile.get("business_observations") or [])
    categories = {str(o.get("category")) for o in observations}

    detected: dict[str, list[str]] = {
        "amount": _match_columns(columns, _AMOUNT_RE),
        "identifier": _match_columns(columns, _ID_RE),
        "datetime": _match_columns(columns, _DATE_RE),
        "merchant": _match_columns(columns, _MERCHANT_RE),
        "currency": _match_columns(columns, _CURRENCY_RE),
        "card_identifier": _match_columns(columns, _CARD_RE),
    }
    # Exact ULB-like signals (name evidence only — not sufficient alone for compatibility)
    ulb_like = {
        "has_Amount_exact": "Amount" in columns,
        "has_Time_exact": "Time" in columns,
        "v_feature_count_exact": sum(1 for c in columns if c in _ULB_V_SET),
        "has_Class_exact": TARGET_COLUMN in columns,
    }

    score = 0
    facts: list[dict[str, Any]] = []
    if detected["amount"]:
        score += 2
        facts.append(
            {
                "fact": "amount_like_column_present",
                "columns": detected["amount"],
                "justification": "Column name(s) match common amount naming patterns.",
            }
        )
    if detected["datetime"] or ulb_like["has_Time_exact"]:
        score += 1
        facts.append(
            {
                "fact": "datetime_like_column_present",
                "columns": detected["datetime"] or (["Time"] if ulb_like["has_Time_exact"] else []),
                "justification": "Column name(s) suggest a temporal field.",
            }
        )
    if detected["merchant"] or detected["currency"] or detected["card_identifier"]:
        score += 2
        facts.append(
            {
                "fact": "card_domain_columns_present",
                "columns": detected["merchant"] + detected["currency"] + detected["card_identifier"],
                "justification": "Merchant, currency and/or card identifier name patterns were observed.",
            }
        )
    if detected["identifier"]:
        score += 1
        facts.append(
            {
                "fact": "identifier_column_present",
                "columns": detected["identifier"],
                "justification": "An identifier-like column name was observed.",
            }
        )
    if ulb_like["v_feature_count_exact"] >= 10 and ulb_like["has_Amount_exact"]:
        score += 3
        facts.append(
            {
                "fact": "ulb_like_pca_feature_block",
                "columns": ["Amount"] + [c for c in columns if c in _ULB_V_SET][:5],
                "justification": (
                    f"Observed Amount plus {ulb_like['v_feature_count_exact']} exact V1..V28 column names "
                    "(typical of the ULB anonymised feature layout). Name match alone is not compatibility."
                ),
            }
        )

    if score >= 5:
        status: BusinessStatus = "LIKELY_CARD_TRANSACTIONS"
        summary = "Multiple independent naming signals suggest card-payment transactions."
    elif score >= 2:
        status = "POSSIBLY_RELATED"
        summary = "Some transaction-related column names were found, but evidence is incomplete."
    else:
        status = "UNRELATED"
        summary = "Insufficient naming evidence to treat this CSV as card-payment transactions."

    return {
        "status": status,
        "summary": summary,
        "detected_role_columns": detected,
        "ulb_like_name_signals": ulb_like,
        "profile_business_observations": observations,
        "facts": facts,
        "note": (
            "Business status is based on column names and the D2 profile observations. "
            "It does not prove schema compatibility with the current model."
        ),
    }


def _quality_analysis(profile: dict[str, Any], supplemental: dict[str, Any]) -> dict[str, Any]:
    quality = profile.get("quality") or {}
    issues: list[dict[str, Any]] = []
    blocking = 0
    warnings = 0

    missing_total = int(quality.get("missing_values_total") or 0)
    if missing_total:
        issues.append(
            _issue(
                "missing_values",
                f"Profile reports {missing_total} missing value(s).",
                severity="warning",
                evidence="profile.quality.missing_values_total",
            )
        )
        warnings += 1

    n_dup = int(quality.get("duplicate_rows") or 0)
    if n_dup:
        issues.append(
            _issue(
                "duplicate_rows",
                f"Profile reports {n_dup} duplicate row(s) (not removed).",
                severity="warning",
                evidence="profile.quality.duplicate_rows",
            )
        )
        warnings += 1

    inf_map = quality.get("infinite_values_by_column") or {}
    if inf_map:
        issues.append(
            _issue(
                "infinite_values",
                f"Infinite values reported in columns: {sorted(inf_map)}.",
                severity="blocking",
                evidence="profile.quality.infinite_values_by_column",
            )
        )
        blocking += 1

    empty_cols = quality.get("empty_columns") or []
    for col in empty_cols:
        issues.append(
            _issue("empty_column", f"Column '{col}' is empty.", severity="warning", column=str(col))
        )
        warnings += 1

    invalid_num = quality.get("invalid_numeric_values_by_column") or {}
    for col, n in invalid_num.items():
        issues.append(
            _issue(
                "invalid_numeric_values",
                f"Column '{col}' has {n} non-numeric value(s) in mixed content.",
                severity="warning",
                column=str(col),
                evidence="profile.quality.invalid_numeric_values_by_column",
            )
        )
        warnings += 1

    # Supplemental checks
    for item in supplemental.get("issues") or []:
        issues.append(item)
        if item.get("severity") == "blocking":
            blocking += 1
        elif item.get("severity") == "warning":
            warnings += 1

    if blocking:
        status: QualityStatus = "BLOCKING"
    elif warnings:
        status = "WARNINGS"
    else:
        status = "PASS"

    return {
        "status": status,
        "blocking_count": blocking,
        "warning_count": warnings,
        "issues": issues,
        "from_profile": {
            "missing_values_total": missing_total,
            "duplicate_rows": n_dup,
            "infinite_values_by_column": inf_map,
            "constant_columns": quality.get("constant_columns") or [],
            "high_cardinality_columns": quality.get("high_cardinality_columns") or [],
        },
    }


def _labels_analysis(profile: dict[str, Any]) -> dict[str, Any]:
    candidates = list(profile.get("label_candidates") or [])
    if not candidates:
        return {
            "status": "ABSENT",
            "candidates": [],
            "training_readiness": {
                "seemingly_usable": False,
                "justification": "No label-like columns (Class / is_fraud / fraud / label) were found in the D2 profile.",
                "limits": [
                    "Supervised training against this CSV is not possible without an explicit target column.",
                    "Do not invent labels from FraudGuard Human Review decisions.",
                ],
            },
            "note": (
                "CSV labels are source annotations only. They are never FraudGuard Human Review "
                "statuses (PENDING_REVIEW / CONFIRMED_FRAUD / FALSE_POSITIVE)."
            ),
        }

    analysed: list[dict[str, Any]] = []
    clear = 0
    ambiguous = 0
    for cand in candidates:
        value_counts = dict(cand.get("value_counts") or {})
        keys = [k for k in value_counts if k != "null"]
        n_unique = int(cand.get("unique_count") or len(value_counts))
        key_texts = [str(k).strip() for k in keys]
        binary_like = n_unique == 2 and all(t.lower() in _BINARY_HINTS for t in key_texts)
        compact_codes = (
            2 <= n_unique <= 10
            and "null" not in value_counts
            and all(len(t) <= 16 and " " not in t for t in key_texts)
        )
        # Clear means: stable low-cardinality discrete codes — NOT that 1=fraud
        if binary_like or compact_codes:
            clarity = "clear_discrete"
            clear += 1
        else:
            clarity = "ambiguous"
            ambiguous += 1
        analysed.append(
            {
                "column": cand.get("column"),
                "matched_name": cand.get("matched_name"),
                "value_counts": value_counts,
                "unique_count": n_unique,
                "clarity": clarity,
                "mapping_assumed": False,
                "note": cand.get("note")
                or (
                    "Values are reported as observed. No mapping such as '1 = fraud' or '0 = normal' is assumed."
                ),
            }
        )

    if ambiguous and not clear:
        status: LabelsStatus = "PRESENT_AMBIGUOUS"
        usable = False
        justification = "Label columns exist but their value sets are ambiguous for supervised use."
    elif clear and ambiguous == 0:
        status = "PRESENT_CLEAR"
        usable = True
        justification = (
            "Discrete label columns with a small observed value set were found. "
            "Values are not mapped to fraud/normal automatically; an explicit mapping must be defined before training."
        )
    elif clear:
        status = "PRESENT_AMBIGUOUS"
        usable = False
        justification = "Some label columns look discrete while others are ambiguous."
    else:
        status = "NOT_TRAINING_READY"
        usable = False
        justification = "Label candidates are not suitable for training without further clarification."

    if any(int(v) == 0 for c in analysed for v in (c.get("value_counts") or {}).values()):
        # empty class counts already handled via unique
        pass

    # Single-class check
    for c in analysed:
        nonzero = {k: v for k, v in (c.get("value_counts") or {}).items() if k != "null" and int(v) > 0}
        if len(nonzero) < 2:
            status = "NOT_TRAINING_READY"
            usable = False
            justification = (
                f"Label column '{c.get('column')}' does not show at least two non-empty classes in the profile."
            )

    return {
        "status": status,
        "candidates": analysed,
        "training_readiness": {
            "seemingly_usable": usable,
            "justification": justification,
            "limits": [
                "No automatic mapping of label values to fraud/normal is performed.",
                "CSV labels must not be confused with FraudGuard Human Review decisions.",
                "A separate training pipeline would be required; the current production model is not retrained here.",
                "Class imbalance, leakage and domain shift are not evaluated in this phase.",
            ],
        },
        "note": (
            "CSV labels are source annotations only. They are never FraudGuard Human Review "
            "statuses (PENDING_REVIEW / CONFIRMED_FRAUD / FALSE_POSITIVE)."
        ),
    }


def _compatibility_analysis(profile: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    columns = [str(c) for c in profile.get("structure", {}).get("columns", [])]
    col_set = set(columns)
    kinds = dict(profile.get("structure", {}).get("detected_types") or {})
    expected = list(contract["feature_names"])
    expected_set = set(expected)

    missing = [c for c in expected if c not in col_set]
    present = [c for c in expected if c in col_set]
    unexpected = [c for c in columns if c not in expected_set and c != TARGET_COLUMN]
    # Time is special: if not in contract, presence is OK (ignored) — not "unexpected" for scoring
    if not contract.get("has_time") and "Time" in unexpected:
        unexpected = [c for c in unexpected if c != "Time"]
        time_note = "Time column is present but not required by the current model; scoring would ignore it."
    else:
        time_note = None

    type_mismatches: list[dict[str, Any]] = []
    for col in present:
        kind = kinds.get(col)
        if kind not in {None, "numeric"}:
            type_mismatches.append(
                {
                    "column": col,
                    "detected_type": kind,
                    "required": "numeric float64 finite",
                    "evidence": "profile.structure.detected_types",
                }
            )

    # Case-variant near-misses (informational — never auto-renamed)
    lower_map = {c.lower(): c for c in columns}
    near_misses: list[dict[str, str]] = []
    for feat in missing:
        alt = lower_map.get(feat.lower())
        if alt and alt != feat:
            near_misses.append(
                {
                    "expected": feat,
                    "found_different_case": alt,
                    "action": "not_renamed",
                    "note": "Exact name required; automatic renaming is forbidden.",
                }
            )

    missing_v = [c for c in missing if c in _ULB_V_SET]
    has_amount = "Amount" in col_set
    n_v_present = sum(1 for c in V_COLUMNS if c in col_set)
    n_v_expected = sum(1 for c in expected if c in _ULB_V_SET)

    differences: list[str] = []
    if missing:
        differences.append(f"Missing {len(missing)} required model feature(s): {missing[:8]}{'…' if len(missing) > 8 else ''}.")
    if type_mismatches:
        differences.append(f"{len(type_mismatches)} feature(s) are not detected as numeric.")
    if near_misses:
        differences.append(
            f"{len(near_misses)} feature(s) exist under a different case but were not renamed."
        )
    if TARGET_COLUMN in col_set:
        differences.append(
            f"'{TARGET_COLUMN}' is present as a dataset column; it must never be passed as a model input feature."
        )
    if time_note:
        differences.append(time_note)

    # Status decision — conservative
    if not missing and not type_mismatches:
        status: CompatibilityStatus = "COMPATIBLE"
        summary = (
            "All current model feature_names are present with numeric detected types. "
            "This does not guarantee scoring quality or performance."
        )
    elif has_amount and n_v_present > 0 and (n_v_present < n_v_expected or type_mismatches or near_misses):
        status = "PARTIALLY_COMPATIBLE"
        summary = (
            "Amount and some V-features match the ULB-like contract, but the feature set is incomplete "
            "or type mismatches remain. Do not score with the current engine."
        )
    elif has_amount and n_v_present == 0 and not missing_v:
        # Amount only somehow? missing_v would be all V's
        status = "NOT_COMPATIBLE"
        summary = "Required anonymised V-features are missing; the dataset does not match the model contract."
    elif has_amount and n_v_present >= max(1, n_v_expected // 2):
        status = "PARTIALLY_COMPATIBLE"
        summary = "Partial overlap with the model feature contract was observed."
    else:
        status = "NOT_COMPATIBLE"
        summary = (
            "Technical evidence is insufficient for compatibility with the current detection-engine input contract."
        )

    # Extra conservatism: if Amount missing exactly → never COMPATIBLE
    if not has_amount and status != "NOT_COMPATIBLE":
        status = "NOT_COMPATIBLE"
        summary = "Exact column 'Amount' is required by the model contract and was not found (no renaming applied)."

    return {
        "status": status,
        "summary": summary,
        "model_contract": {
            "source": contract.get("source"),
            "model_name": contract.get("model_name"),
            "model_version": contract.get("model_version"),
            "feature_config": contract.get("feature_config"),
            "feature_names": expected,
            "has_time": contract.get("has_time"),
            "scaled_columns": contract.get("scaled_columns"),
            "passthrough_columns": contract.get("passthrough_columns"),
            "target_never_input": contract.get("target_never_input"),
            "time_handling": contract.get("time_handling"),
            "preprocessing": contract.get("preprocessing"),
        },
        "missing_columns": missing,
        "present_model_columns": present,
        "unexpected_columns": unexpected,
        "type_mismatches": type_mismatches,
        "case_near_misses": near_misses,
        "differences": differences,
        "scoring_allowed": False,  # D3 never scores; even COMPATIBLE does not authorise scoring here
        "notes": [
            "No columns were renamed to force compatibility.",
            "Compatibility is not a proof of performance or reliability.",
            "This phase does not score the dataset.",
            *(contract.get("notes") or []),
        ],
    }


def _supplemental_csv_checks(
    csv_path: Path,
    profile: dict[str, Any],
    business: dict[str, Any],
) -> dict[str, Any]:
    """Read-only focused checks that D2 summarises incompletely (IDs, amounts, dates)."""
    issues: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    roles = business.get("detected_role_columns") or {}
    amount_cols = list(roles.get("amount") or [])
    # Prefer exact Amount for model-oriented amount checks
    columns = [str(c) for c in profile.get("structure", {}).get("columns", [])]
    if "Amount" in columns and "Amount" not in amount_cols:
        amount_cols = ["Amount", *amount_cols]
    id_cols = list(roles.get("identifier") or [])
    date_cols = list(roles.get("datetime") or [])
    if "Time" in columns and "Time" not in date_cols:
        date_cols = ["Time", *date_cols]

    usecols = sorted(set(amount_cols + id_cols + date_cols))
    if not usecols:
        return {"issues": issues, "details": details}

    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", usecols=lambda c: c in usecols, low_memory=False)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        issues.append(
            _issue(
                "supplemental_read_failed",
                f"Could not run supplemental CSV checks: {exc}",
                severity="warning",
                evidence="original.csv",
            )
        )
        return {"issues": issues, "details": details}

    for col in amount_cols:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        n_neg = int((numeric < 0).sum())
        n_nan = int(numeric.isna().sum())
        details[f"amount_{col}"] = {
            "min": None if numeric.dropna().empty else float(numeric.min()),
            "max": None if numeric.dropna().empty else float(numeric.max()),
            "negative_count": n_neg,
            "non_numeric_or_null": n_nan,
        }
        if n_neg:
            issues.append(
                _issue(
                    "negative_amounts",
                    f"Column '{col}' has {n_neg} negative value(s).",
                    severity="warning",
                    column=col,
                    evidence="supplemental CSV scan",
                )
            )
        # Descriptive stats from profile may already cover this; still record

    for col in id_cols:
        if col not in df.columns:
            continue
        dup = int(df[col].duplicated(keep="first").sum())
        details[f"id_{col}_duplicate_count"] = dup
        if dup:
            issues.append(
                _issue(
                    "duplicate_identifiers",
                    f"Identifier column '{col}' has {dup} duplicate value(s) after the first occurrence.",
                    severity="warning",
                    column=col,
                    evidence="supplemental CSV scan",
                )
            )

    for col in date_cols:
        if col not in df.columns:
            continue
        series = df[col]
        if col == "Time" or (pd.api.types.is_numeric_dtype(series)):
            numeric = pd.to_numeric(series, errors="coerce")
            n_neg = int((numeric < 0).sum())
            details[f"time_{col}"] = {
                "min": None if numeric.dropna().empty else float(numeric.min()),
                "max": None if numeric.dropna().empty else float(numeric.max()),
                "negative_count": n_neg,
                "interpretation_note": (
                    "If this is ULB-like 'Time', values are seconds elapsed since the first transaction — "
                    "not calendar timestamps."
                    if col == "Time"
                    else "Numeric temporal field; calendar meaning is not assumed."
                ),
            }
            if n_neg:
                issues.append(
                    _issue(
                        "negative_time",
                        f"Temporal column '{col}' has {n_neg} negative value(s).",
                        severity="warning",
                        column=col,
                        evidence="supplemental CSV scan",
                    )
                )
        else:
            as_str = series.dropna().astype(str).str.strip()
            date_like = as_str.str.contains(
                r"\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
                regex=True,
                na=False,
            )
            n_bad = int((~date_like).sum())
            details[f"date_{col}_non_date_like"] = n_bad
            details[f"date_{col}_date_like"] = int(date_like.sum())
            if n_bad > 0 and int(date_like.sum()) > 0:
                issues.append(
                    _issue(
                        "invalid_dates",
                        f"Column '{col}' has {n_bad} value(s) that do not look like calendar dates.",
                        severity="warning",
                        column=col,
                        evidence="supplemental CSV pattern scan (no pd.to_datetime)",
                    )
                )
            elif int(date_like.sum()) == 0:
                details[f"date_{col}_note"] = (
                    "Column name suggests a date/time field but values do not look like calendar dates; "
                    "no calendar parse was forced."
                )

    return {"issues": issues, "details": details}


def _build_recommendations(
    business: dict[str, Any],
    quality: dict[str, Any],
    labels: dict[str, Any],
    compatibility: dict[str, Any],
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []

    # Observed facts first
    for fact in business.get("facts") or []:
        recs.append(
            _recommendation(
                "business_observation",
                f"Observed: {fact.get('fact')} — {fact.get('justification')}",
                kind="observed_fact",
                priority="low",
            )
        )

    for issue in quality.get("issues") or []:
        if issue.get("severity") == "blocking":
            recs.append(
                _recommendation(
                    "cleaning",
                    f"Resolve blocking issue [{issue.get('code')}]: {issue.get('message')}",
                    kind="automatic",
                    priority="high",
                )
            )
        elif issue.get("severity") == "warning":
            recs.append(
                _recommendation(
                    "cleaning",
                    f"Review warning [{issue.get('code')}]: {issue.get('message')}",
                    kind="automatic",
                    priority="medium",
                )
            )

    compat_status = compatibility.get("status")
    if compat_status == "NOT_COMPATIBLE":
        recs.append(
            _recommendation(
                "ml_usage",
                "Do not score this dataset with the current FraudGuard engine. Feature contract is not met.",
                kind="automatic",
                priority="high",
            )
        )
        recs.append(
            _recommendation(
                "preparation",
                "If the goal is a separate model, design an explicit schema mapping and training pipeline; "
                "never rename columns silently to mimic V1..V28/Amount.",
                kind="automatic",
                priority="high",
            )
        )
    elif compat_status == "PARTIALLY_COMPATIBLE":
        recs.append(
            _recommendation(
                "ml_usage",
                "Do not score with the current engine until missing/mismatched features are resolved with an "
                "explicit, documented schema — automatic renaming is forbidden.",
                kind="automatic",
                priority="high",
            )
        )
        missing = compatibility.get("missing_columns") or []
        if missing:
            recs.append(
                _recommendation(
                    "preparation",
                    f"Missing exact model columns (not renamed): {missing[:12]}{'…' if len(missing) > 12 else ''}.",
                    kind="observed_fact",
                    priority="high",
                )
            )
    else:
        recs.append(
            _recommendation(
                "ml_usage",
                "Feature names match the current contract, but this report does not authorise scoring, "
                "does not validate performance, and does not replace domain QA.",
                kind="automatic",
                priority="medium",
            )
        )

    for miss in compatibility.get("case_near_misses") or []:
        recs.append(
            _recommendation(
                "preparation",
                (
                    f"Found '{miss.get('found_different_case')}' but model requires exact '{miss.get('expected')}'. "
                    "Do not auto-rename."
                ),
                kind="observed_fact",
                priority="high",
            )
        )

    train = (labels.get("training_readiness") or {})
    if labels.get("status") == "ABSENT":
        recs.append(
            _recommendation(
                "separate_training",
                "No labels found. Supervised training is not applicable without an explicit target column.",
                kind="automatic",
                priority="medium",
            )
        )
    elif train.get("seemingly_usable"):
        recs.append(
            _recommendation(
                "separate_training",
                "Labels look discrete enough to consider a *separate* training experiment only after defining "
                "an explicit value mapping, leakage checks, and evaluation protocol. Do not retrain the production model here.",
                kind="automatic",
                priority="medium",
            )
        )
    else:
        recs.append(
            _recommendation(
                "separate_training",
                f"Labels are not training-ready: {train.get('justification')}",
                kind="automatic",
                priority="medium",
            )
        )

    recs.append(
        _recommendation(
            "conditions_before_ml",
            "Before any ML use: (1) confirm schema contract explicitly, (2) resolve blocking quality issues, "
            "(3) define label semantics without assuming 1=fraud, (4) keep Human Review decisions separate, "
            "(5) never score incompatible data with the production engine.",
            kind="automatic",
            priority="high",
        )
    )
    return recs


def build_validation_report(
    *,
    dataset_id: str,
    metadata: dict[str, Any],
    profile: dict[str, Any],
    contract: dict[str, Any],
    supplemental: dict[str, Any],
) -> dict[str, Any]:
    business = _business_analysis(profile)
    quality = _quality_analysis(profile, supplemental)
    labels = _labels_analysis(profile)
    compatibility = _compatibility_analysis(profile, contract)
    recommendations = _build_recommendations(business, quality, labels, compatibility)

    return {
        "dataset_id": dataset_id,
        "analysed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validation_version": VALIDATION_VERSION,
        "source": {
            "filename": metadata.get("filename"),
            "stored_as": ORIGINAL_FILE,
            "sha256": metadata.get("sha256"),
            "profile_generated_at_utc": profile.get("generated_at_utc"),
            "profile_version": profile.get("profile_version"),
        },
        "business": business,
        "business_status": business["status"],
        "quality": quality,
        "quality_status": quality["status"],
        "labels": labels,
        "labels_status": labels["status"],
        "compatibility": compatibility,
        "compatibility_status": compatibility["status"],
        "recommendations": recommendations,
        "supplemental_checks": supplemental.get("details") or {},
        "disclaimer": _DISCLAIMER,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise DatasetStorageError("Could not write the dataset validation report.") from exc


def validate_dataset(
    dataset_id: str,
    *,
    settings: Settings | None = None,
    force: bool = True,
) -> dict[str, Any]:
    """Build (or regenerate) the validation report from the D2 profile + read-only checks."""
    cfg = settings or get_settings()
    metadata = get_import(dataset_id, cfg)
    paths = import_paths(dataset_id, cfg)

    if not force and paths.validation_json.is_file():
        return _read_validation(paths.validation_json, dataset_id)

    sha_before = file_sha256(paths.original_csv)
    if metadata.get("sha256") and sha_before != metadata["sha256"]:
        raise DatasetStorageError("Imported CSV integrity check failed before validation.")

    profile = _ensure_profile(dataset_id, cfg)
    contract = load_model_input_contract(cfg)
    business_preview = _business_analysis(profile)
    supplemental = _supplemental_csv_checks(paths.original_csv, profile, business_preview)
    report = build_validation_report(
        dataset_id=dataset_id,
        metadata=metadata,
        profile=profile,
        contract=contract,
        supplemental=supplemental,
    )
    _atomic_write_json(paths.validation_json, report)

    sha_after = file_sha256(paths.original_csv)
    if sha_after != sha_before:
        raise DatasetStorageError("Original CSV changed during validation — aborting.")
    # Ensure D2 profile file still present
    if not paths.profile_json.is_file():
        raise DatasetStorageError("Profile report missing after validation.")
    return report


def get_validation(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    get_import(dataset_id, cfg)
    paths = import_paths(dataset_id, cfg)
    if not paths.validation_json.is_file():
        raise DatasetValidationNotFoundError(dataset_id)
    return _read_validation(paths.validation_json, dataset_id)


def _read_validation(path: Path, dataset_id: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetStorageError("Could not read the dataset validation report.") from exc
    if not isinstance(data, dict):
        raise DatasetStorageError("Validation report is invalid.")
    data.setdefault("dataset_id", dataset_id)
    return data
