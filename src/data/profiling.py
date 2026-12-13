"""Generic profiling & data-quality reports for *imported* CSV datasets (Phase D2).

Independent from the ULB pipeline (``src.data.loader`` / ``quality`` / ``report``).
Never writes to MongoDB, never scores/trains, never modifies ``original.csv``.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.data.imports import (
    ORIGINAL_FILE,
    DatasetImportError,
    DatasetImportNotFoundError,
    DatasetStorageError,
    get_import,
    import_paths,
)
from src.data.report import file_sha256

PROFILE_VERSION = 1
PREVIEW_MAX_ROWS = 20
CATEGORICAL_TOP_K = 10
HIGH_CARDINALITY_MIN_UNIQUE = 20
HIGH_CARDINALITY_RATIO = 0.95
# Soft cap: imported files are already size-bounded; still protect RAM.
PROFILE_MAX_ROWS = int(os.getenv("DATASET_PROFILE_MAX_ROWS", "500000"))

LABEL_CANDIDATE_NAMES = frozenset({"class", "is_fraud", "fraud", "label"})

_BUSINESS_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "amount",
        re.compile(r"^(amount|amt|montant|transaction_?amount|txn_?amount|value)$", re.I),
        "Column name suggests a monetary transaction amount.",
    ),
    (
        "datetime",
        re.compile(r"^(time|date|datetime|timestamp|trans_?date|txn_?date|created_?at)$", re.I),
        "Column name suggests a date or time field.",
    ),
    (
        "identifier",
        re.compile(r"^(id|transaction_?id|txn_?id|tx_?id|uuid|reference)$", re.I),
        "Column name suggests a transaction or record identifier.",
    ),
    (
        "card_identifier",
        re.compile(r"^(card|card_?id|card_?number|pan|masked_?pan)$", re.I),
        "Column name suggests a card-related identifier.",
    ),
    (
        "merchant",
        re.compile(r"^(merchant|merchant_?id|merchant_?name|shop|vendor|commercant)$", re.I),
        "Column name suggests a merchant or vendor field.",
    ),
    (
        "currency",
        re.compile(r"^(currency|currency_?code|ccy|devise)$", re.I),
        "Column name suggests a currency field.",
    ),
    (
        "location",
        re.compile(r"^(country|city|region|zip|postal_?code|geo)$", re.I),
        "Column name suggests a geographic location field.",
    ),
]

_DISCLAIMER = (
    "This profile describes the imported CSV only. It does not assess compatibility "
    "with the FraudGuard detection engine. No prediction, scoring, or training was performed. "
    "Dataset labels (if any) are source annotations and are not FraudGuard Human Review decisions."
)


class DatasetProfileError(Exception):
    """Profiling failed due to invalid CSV content (HTTP 422)."""

    def __init__(self, message: str, *, field: str = "dataset_id") -> None:
        super().__init__(message)
        self.message = message
        self.field = field


class DatasetProfileNotFoundError(Exception):
    """No saved profile report for this dataset (HTTP 404)."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if pd.isna(value):
        return None
    return str(value)


def _memory_estimate_bytes(df: pd.DataFrame) -> int:
    """Estimate RAM without forcing deep string scans on every numeric column."""
    base = int(df.memory_usage(deep=False).sum())
    object_cols = list(df.select_dtypes(include=["object", "string", "category"]).columns)
    if not object_cols:
        return base
    deep_obj = int(df[object_cols].memory_usage(deep=True).sum())
    shallow_obj = int(df[object_cols].memory_usage(deep=False).sum())
    return base - shallow_obj + deep_obj


def _load_imported_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise DatasetProfileError("Original CSV file is missing for this dataset.", field="dataset_id")
    try:
        # Single pass read capped by PROFILE_MAX_ROWS. ULB (~285k×31) stays well under the default.
        df = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            low_memory=True,
            nrows=PROFILE_MAX_ROWS + 1,
        )
    except UnicodeDecodeError as exc:
        raise DatasetProfileError(
            "Unsupported encoding. Profiled CSV files must be UTF-8 or UTF-8-SIG.",
            field="file",
        ) from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DatasetProfileError(f"Malformed CSV: {exc}", field="file") from exc
    except OSError as exc:
        raise DatasetStorageError("Could not read the imported CSV for profiling.") from exc

    if df.empty and len(df.columns) == 0:
        raise DatasetProfileError("CSV has no columns to profile.", field="file")
    if len(df) > PROFILE_MAX_ROWS:
        raise DatasetProfileError(
            f"Dataset exceeds the profiling row limit of {PROFILE_MAX_ROWS} rows.",
            field="file",
        )
    # Normalize blank column names in place (no full DataFrame copy).
    renamed = []
    for i, name in enumerate(df.columns):
        text = str(name).strip()
        renamed.append(text if text else f"unnamed_{i}")
    df.columns = renamed
    return df


def _detect_column_kind(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "empty"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Object / string: try numeric parse to detect mixed
    as_str = non_null.astype(str).str.strip()
    as_str = as_str[as_str != ""]
    if as_str.empty:
        return "empty"
    numeric = pd.to_numeric(as_str, errors="coerce")
    n_num = int(numeric.notna().sum())
    n_total = len(as_str)
    if n_num == n_total:
        return "numeric"
    if 0 < n_num < n_total:
        return "mixed"
    # Datetime by pattern only — avoid pd.to_datetime here (unstable on some Win/pandas builds).
    sample = as_str.head(20)
    date_like = sample.str.contains(
        r"\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}-\d{2}-\d{2}[ T]\d{2}:",
        regex=True,
        na=False,
    )
    if bool(date_like.all()) and len(sample) > 0:
        return "datetime"
    return "categorical"


def _numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        # Avoid an extra copy when already numeric.
        return series if series.dtype != object else pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype(str).str.strip().replace("", np.nan), errors="coerce")


def _issue(code: str, message: str, *, severity: str = "warning", column: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {"code": code, "severity": severity, "message": message}
    if column is not None:
        item["column"] = column
    return item


def _build_quality(df: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    missing = {str(c): int(n) for c, n in df.isna().sum().items() if int(n) > 0}
    missing_total = int(sum(missing.values()))
    if missing:
        issues.append(
            _issue(
                "missing_values",
                f"{missing_total} missing value(s) across {len(missing)} column(s).",
            )
        )

    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    dup_pct = round(100.0 * n_dup / len(df), 4) if len(df) else 0.0
    if n_dup:
        issues.append(
            _issue(
                "duplicate_rows",
                f"{n_dup} duplicate row(s) ({dup_pct}%) after the first occurrence (not removed).",
            )
        )

    infinite_by_col: dict[str, int] = {}
    invalid_numeric: dict[str, int] = {}
    constant_columns: list[str] = []
    high_cardinality: list[dict[str, Any]] = []
    empty_columns: list[str] = []

    n_rows = len(df)
    for col in df.columns:
        name = str(col)
        kind = kinds[name]
        series = df[col]
        if kind == "empty":
            empty_columns.append(name)
            issues.append(_issue("empty_column", f"Column '{name}' has no non-null values.", column=name))
            continue

        nunique = int(series.nunique(dropna=False))
        if nunique <= 1:
            constant_columns.append(name)
            issues.append(_issue("constant_column", f"Column '{name}' is constant.", column=name))

        if kind in {"numeric", "mixed"} or (
            pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        ):
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                values = np.asarray(series, dtype="float64")
            else:
                values = np.asarray(_numeric_series(series), dtype="float64")
            n_inf = int(np.isinf(values).sum())
            if n_inf:
                infinite_by_col[name] = n_inf
                issues.append(
                    _issue(
                        "infinite_values",
                        f"Column '{name}' has {n_inf} infinite value(s).",
                        column=name,
                    )
                )

        if kind == "mixed":
            as_str = series.dropna().astype(str).str.strip()
            as_str = as_str[as_str != ""]
            coerced = pd.to_numeric(as_str, errors="coerce")
            n_invalid = int(coerced.isna().sum())
            if n_invalid:
                invalid_numeric[name] = n_invalid
                issues.append(
                    _issue(
                        "invalid_numeric_values",
                        f"Column '{name}' has {n_invalid} non-numeric value(s) among mixed content.",
                        column=name,
                    )
                )
        elif kind == "categorical":
            # Strings that look numeric but column stayed categorical are not "invalid"
            # unless the name strongly suggests amount/id numeric — skip assumption.
            pass

        if kind in {"categorical", "mixed", "identifier"} or kind == "numeric":
            uniq = int(series.nunique(dropna=True))
            ratio = (uniq / n_rows) if n_rows else 0.0
            if uniq >= HIGH_CARDINALITY_MIN_UNIQUE and ratio >= HIGH_CARDINALITY_RATIO:
                high_cardinality.append(
                    {
                        "column": name,
                        "unique_count": uniq,
                        "unique_ratio": round(ratio, 6),
                    }
                )
                issues.append(
                    _issue(
                        "high_cardinality",
                        f"Column '{name}' has high cardinality ({uniq} unique / {n_rows} rows).",
                        column=name,
                    )
                )

    if infinite_by_col:
        # already issued per column
        pass

    return {
        "issues": issues,
        "missing_values_total": missing_total,
        "missing_values_by_column": missing,
        "duplicate_rows": n_dup,
        "duplicate_rows_pct": dup_pct,
        "infinite_values_by_column": infinite_by_col,
        "constant_columns": constant_columns,
        "empty_columns": empty_columns,
        "high_cardinality_columns": high_cardinality,
        "invalid_numeric_values_by_column": invalid_numeric,
    }


def _numeric_stats(series: pd.Series) -> dict[str, Any] | None:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        numeric = series.replace([np.inf, -np.inf], np.nan).dropna()
    else:
        numeric = _numeric_series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.empty:
        return None
    desc = numeric.describe(percentiles=[0.25, 0.5, 0.75])
    return {
        "count": int(desc.get("count", 0)),
        "min": _json_safe(desc.get("min")),
        "max": _json_safe(desc.get("max")),
        "mean": _json_safe(desc.get("mean")),
        "median": _json_safe(desc.get("50%")),
        "std": _json_safe(desc.get("std")),
        "q25": _json_safe(desc.get("25%")),
        "q50": _json_safe(desc.get("50%")),
        "q75": _json_safe(desc.get("75%")),
    }


def _categorical_stats(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    unique_count = int(non_null.nunique(dropna=True))
    counts = non_null.astype(str).value_counts(dropna=False).head(CATEGORICAL_TOP_K)
    top_values = [{"value": _json_safe(idx), "count": int(cnt)} for idx, cnt in counts.items()]
    return {"unique_count": unique_count, "top_values": top_values}


def _build_descriptive_stats(df: pd.DataFrame, kinds: dict[str, str]) -> dict[str, Any]:
    numeric: dict[str, Any] = {}
    categorical: dict[str, Any] = {}
    for col in df.columns:
        name = str(col)
        kind = kinds[name]
        if kind == "empty":
            continue
        if kind == "numeric":
            stats = _numeric_stats(df[col])
            if stats is not None:
                numeric[name] = stats
            else:
                categorical[name] = _categorical_stats(df[col])
        elif kind == "boolean":
            categorical[name] = _categorical_stats(df[col])
        elif kind == "mixed":
            stats = _numeric_stats(df[col])
            if stats is not None:
                numeric[name] = {**stats, "note": "Computed on coercible numeric values only."}
            categorical[name] = _categorical_stats(df[col])
        else:
            # categorical / datetime / identifier-like object
            categorical[name] = _categorical_stats(df[col])
    return {"numeric": numeric, "categorical": categorical}


def _build_label_candidates(df: pd.DataFrame) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for col in df.columns:
        name = str(col)
        if name.strip().lower() not in LABEL_CANDIDATE_NAMES:
            continue
        counts = df[col].value_counts(dropna=False)
        value_counts = {_json_safe(k) if k is not None and not (isinstance(k, float) and math.isnan(k)) else None: int(v) for k, v in counts.items()}
        # Normalize None key to string for JSON
        normalized: dict[str, int] = {}
        for k, v in value_counts.items():
            key = "null" if k is None else str(k)
            normalized[key] = v
        candidates.append(
            {
                "column": name,
                "match_reason": "name_match",
                "matched_name": name.strip().lower(),
                "value_counts": normalized,
                "unique_count": int(df[col].nunique(dropna=False)),
                "note": (
                    "Values are reported as observed in the CSV. No mapping such as "
                    "'1 = fraud' or '0 = normal' is assumed. These labels are dataset "
                    "annotations, not FraudGuard Human Review decisions "
                    "(PENDING_REVIEW / CONFIRMED_FRAUD / FALSE_POSITIVE)."
                ),
            }
        )
    return candidates


def _build_business_observations(columns: list[str]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    for col in columns:
        for category, pattern, text in _BUSINESS_PATTERNS:
            if pattern.match(col.strip()):
                observations.append(
                    {
                        "column": col,
                        "category": category,
                        "observation": text,
                    }
                )
                break
    return observations


def _preview_rows(df: pd.DataFrame, max_rows: int = PREVIEW_MAX_ROWS) -> list[dict[str, Any]]:
    # Strictly limited preview — never materialise the full frame as records.
    head = df.iloc[:max_rows]
    columns = [str(c) for c in head.columns]
    records = head.to_dict(orient="records")
    return [{col: _json_safe(rec.get(col)) for col in columns} for rec in records]


def build_profile_report(
    df: pd.DataFrame,
    *,
    dataset_id: str,
    metadata: dict[str, Any],
    csv_path: Path,
    truncated: bool = False,
) -> dict[str, Any]:
    """Build a JSON-serialisable profile dict from an in-memory DataFrame (read-only)."""
    preview = _preview_rows(df)
    kinds = {str(c): _detect_column_kind(df[c]) for c in df.columns}
    columns = [str(c) for c in df.columns]
    dtypes = {str(c): str(t) for c, t in df.dtypes.items()}
    quality = _build_quality(df, kinds)
    sha = file_sha256(csv_path)
    size = csv_path.stat().st_size

    structure = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "dtypes": dtypes,
        "detected_types": kinds,
        "file_size_bytes": int(size),
        "memory_estimate_bytes": _memory_estimate_bytes(df),
        "preview_row_limit": PREVIEW_MAX_ROWS,
        "preview": preview,
    }
    if truncated:
        structure["row_limit_note"] = f"Profiling stopped at {PROFILE_MAX_ROWS} rows."

    return {
        "dataset_id": dataset_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile_version": PROFILE_VERSION,
        "source": {
            "filename": metadata.get("filename"),
            "stored_as": ORIGINAL_FILE,
            "sha256": sha,
            "file_size": int(size),
            "import_sha256": metadata.get("sha256"),
        },
        "structure": structure,
        "quality": quality,
        "descriptive_stats": _build_descriptive_stats(df, kinds),
        "label_candidates": _build_label_candidates(df),
        "business_observations": _build_business_observations(columns),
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
        raise DatasetStorageError("Could not write the dataset profile report.") from exc


def profile_dataset(
    dataset_id: str,
    *,
    settings: Settings | None = None,
    force: bool = True,
) -> dict[str, Any]:
    """Generate (or return cached) profile report for an imported dataset.

    ``force=True`` (default for POST) always regenerates. CSV bytes are never modified.
    """
    cfg = settings or get_settings()
    dataset_id = dataset_id  # validated below
    metadata = get_import(dataset_id, cfg)
    paths = import_paths(dataset_id, cfg)

    if not force and paths.profile_json.is_file():
        return _read_profile(paths.profile_json, dataset_id)

    sha_before = file_sha256(paths.original_csv)
    if metadata.get("sha256") and sha_before != metadata["sha256"]:
        raise DatasetStorageError("Imported CSV integrity check failed before profiling.")

    df = _load_imported_csv(paths.original_csv)
    report = build_profile_report(df, dataset_id=dataset_id, metadata=metadata, csv_path=paths.original_csv)
    _atomic_write_json(paths.profile_json, report)

    sha_after = file_sha256(paths.original_csv)
    if sha_after != sha_before:
        # Should be impossible (read-only); fail loudly if something touched the file.
        raise DatasetStorageError("Original CSV changed during profiling — aborting.")
    return report


def get_profile(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    """Load a previously saved profile report (does not compute)."""
    cfg = settings or get_settings()
    # Ensure dataset exists
    get_import(dataset_id, cfg)
    paths = import_paths(dataset_id, cfg)
    if not paths.profile_json.is_file():
        raise DatasetProfileNotFoundError(dataset_id)
    return _read_profile(paths.profile_json, dataset_id)


def _read_profile(path: Path, dataset_id: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetStorageError("Could not read the dataset profile report.") from exc
    if not isinstance(data, dict):
        raise DatasetStorageError("Profile report is invalid.")
    data.setdefault("dataset_id", dataset_id)
    return data
