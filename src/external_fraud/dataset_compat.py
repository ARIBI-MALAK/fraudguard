"""Assess imported CSV datasets for the external business fraud engine (D5.5 / D5.5.1).

Column names must match ``RAW_INFERENCE_COLUMNS`` exactly — no automatic renaming.

The 400-row sample is a **preview only**. Full compatibility and scoring use a
streaming scan of every non-empty data row (file never loaded as a whole).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.external_fraud.constants import RAW_INFERENCE_COLUMNS
from src.external_fraud.datetime_safe import parse_datetime_value
from src.external_fraud.exceptions import InvalidTransactionError

COMPAT_VERSION = 2
DEFAULT_SAMPLE_ROWS = 400
GEO_LAT_RANGE = (-90.0, 90.0)
GEO_LON_RANGE = (-180.0, 180.0)

COMPATIBLE = "COMPATIBLE"
COMPATIBLE_WITH_INVALID_ROWS = "COMPATIBLE_WITH_INVALID_ROWS"
INCOMPATIBLE = "INCOMPATIBLE"
EMPTY = "EMPTY"

COMPATIBILITY_FILENAME = "external_compatibility.json"

STRING_FIELDS = (
    "trans_date_trans_time",
    "merchant",
    "category",
    "gender",
    "state",
    "job",
    "dob",
)

# Stable reason codes — never include cell values (PII / identifiers).
REASON_EMPTY_FIELD = "empty_or_null_field"
REASON_INVALID_AMT = "invalid_amt"
REASON_NEGATIVE_AMT = "negative_amt"
REASON_INVALID_NUMERIC = "invalid_numeric"
REASON_GEO_OUT_OF_RANGE = "geo_out_of_range"
REASON_UNPARSEABLE_TRANS_DATE = "unparseable_trans_date_trans_time"
REASON_UNPARSEABLE_DOB = "unparseable_dob"
REASON_SCORING_ERROR = "scoring_error"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _is_blank_row(row: Mapping[str, Any] | None) -> bool:
    if not row:
        return True
    return not any(str(v).strip() for v in row.values() if v is not None)


def _is_nullish(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "nat", "none", "null"}


def classify_external_row(row: Mapping[str, Any]) -> str | None:
    """Return a stable skip-reason code, or ``None`` if the row is scorable.

    Does not echo cell values (dates of birth, merchant names, coordinates, etc.).
    """
    for field in RAW_INFERENCE_COLUMNS:
        if field not in row:
            return REASON_EMPTY_FIELD

    for field in STRING_FIELDS:
        if _is_nullish(row.get(field)):
            return REASON_EMPTY_FIELD

    try:
        amt = float(row["amt"])
    except (TypeError, ValueError):
        return REASON_INVALID_AMT
    if amt < 0:
        return REASON_NEGATIVE_AMT

    nums: dict[str, float] = {}
    for col in ("city_pop", "lat", "long", "merch_lat", "merch_long"):
        try:
            nums[col] = float(row[col])
        except (TypeError, ValueError):
            return REASON_INVALID_NUMERIC

    lo_lat, hi_lat = GEO_LAT_RANGE
    lo_lon, hi_lon = GEO_LON_RANGE
    if not (lo_lat <= nums["lat"] <= hi_lat and lo_lat <= nums["merch_lat"] <= hi_lat):
        return REASON_GEO_OUT_OF_RANGE
    if not (lo_lon <= nums["long"] <= hi_lon and lo_lon <= nums["merch_long"] <= hi_lon):
        return REASON_GEO_OUT_OF_RANGE

    try:
        parse_datetime_value(row["trans_date_trans_time"])
    except (ValueError, TypeError):
        return REASON_UNPARSEABLE_TRANS_DATE
    try:
        parse_datetime_value(row["dob"])
    except (ValueError, TypeError):
        return REASON_UNPARSEABLE_DOB
    return None


def _case_near_misses(columns: list[str]) -> list[dict[str, str]]:
    lower_map = {c.lower(): c for c in columns}
    misses: list[dict[str, str]] = []
    for required in RAW_INFERENCE_COLUMNS:
        if required in columns:
            continue
        alt = lower_map.get(required.lower())
        if alt is not None and alt != required:
            misses.append({"expected": required, "found": alt})
    return misses


def scan_external_csv(
    csv_path: Path,
    *,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Stream the CSV once. Never loads the full file into a DataFrame."""
    if not csv_path.is_file():
        raise FileNotFoundError(str(csv_path))

    issues: list[dict[str, Any]] = []
    sample_issues: list[dict[str, Any]] = []
    skip_reason_counts: dict[str, int] = {}
    total_rows = 0
    valid_rows = 0
    sampled = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        missing = [c for c in RAW_INFERENCE_COLUMNS if c not in columns]
        near = _case_near_misses(columns)
        if missing:
            for col in missing:
                issues.append(
                    {
                        "code": "missing_column",
                        "column": col,
                        "message": f"Required column {col!r} is missing from the CSV header.",
                        "severity": "blocking",
                    }
                )
            if near:
                for item in near:
                    issues.append(
                        {
                            "code": "case_near_miss",
                            "column": item["expected"],
                            "message": (
                                f"Found {item['found']!r} but the contract requires exact name "
                                f"{item['expected']!r} (no automatic rename)."
                            ),
                            "severity": "warning",
                        }
                    )
            return {
                "columns": columns,
                "missing_columns": missing,
                "case_near_misses": near,
                "issues": issues,
                "total_rows": 0,
                "valid_rows": 0,
                "invalid_rows": 0,
                "skip_reason_counts": {},
                "sample_rows_checked": 0,
                "sample_issue_count": 0,
                "sample_issues": [],
                "scan_complete": True,
            }

        for row_index, row in enumerate(reader):
            if _is_blank_row(row):
                continue
            total_rows += 1
            txn = {k: row.get(k) for k in RAW_INFERENCE_COLUMNS}
            reason = classify_external_row(txn)
            if sampled < sample_rows:
                sampled += 1
                if reason:
                    sample_issues.append({"row_index": row_index, "reason": reason})
            if reason:
                skip_reason_counts[reason] = skip_reason_counts.get(reason, 0) + 1
            else:
                valid_rows += 1

    invalid_rows = total_rows - valid_rows
    return {
        "columns": columns,
        "missing_columns": [],
        "case_near_misses": [],
        "issues": issues,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "skip_reason_counts": skip_reason_counts,
        "sample_rows_checked": sampled,
        "sample_issue_count": len(sample_issues),
        "sample_issues": sample_issues[:50],
        "scan_complete": True,
    }


def assess_external_csv_compatibility(
    csv_path: Path,
    *,
    row_count_hint: int | None = None,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Full-file streaming compatibility report (sample is preview only)."""
    scan = scan_external_csv(csv_path, sample_rows=sample_rows)
    missing = scan["missing_columns"]
    total_rows = int(scan["total_rows"])
    valid_rows = int(scan["valid_rows"])
    invalid_rows = int(scan["invalid_rows"])
    if row_count_hint is not None and missing:
        # Header-only incompatibility: still surface import row_count if known.
        total_rows = int(row_count_hint)

    if missing:
        status = INCOMPATIBLE
        scoring_allowed = False
        summary = (
            f"Missing {len(missing)} required column(s) for the external engine. "
            "Batch scoring is blocked until the CSV matches the 13-field contract. "
            "This check is independent of ULB (D3) validation."
        )
    elif total_rows == 0:
        status = EMPTY
        scoring_allowed = False
        summary = "The dataset contains no data rows; external batch scoring is not allowed."
    elif valid_rows == 0:
        status = INCOMPATIBLE
        scoring_allowed = False
        summary = (
            f"Scanned {total_rows} data row(s); none are valid for the external engine. "
            "Scoring is refused."
        )
    elif invalid_rows > 0:
        status = COMPATIBLE_WITH_INVALID_ROWS
        scoring_allowed = True
        summary = (
            f"Full scan: {valid_rows} valid / {invalid_rows} invalid of {total_rows} data rows. "
            "Scoring will process valid rows only; invalid rows are skipped. "
            "The 400-row sample is a preview, not a full-file guarantee."
        )
    else:
        status = COMPATIBLE
        scoring_allowed = True
        summary = (
            f"Full scan: all {valid_rows} data row(s) match the external 13-field contract. "
            "Independent of ULB (D3) compatibility."
        )

    return {
        "compatibility_version": COMPAT_VERSION,
        "assessed_at_utc": _utc_now(),
        "status": status,
        "scoring_allowed": scoring_allowed,
        "required_columns": list(RAW_INFERENCE_COLUMNS),
        "present_columns": scan["columns"],
        "missing_columns": missing,
        "case_near_misses": scan["case_near_misses"],
        "row_count_hint": total_rows,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "skip_reason_counts": scan["skip_reason_counts"],
        "scan_complete": True,
        "sample_preview_limit": sample_rows,
        "sample_rows_checked": scan["sample_rows_checked"],
        "sample_issue_count": scan["sample_issue_count"],
        "sample_issues": scan["sample_issues"],
        "issues": scan["issues"],
        "summary": summary,
        "geo_bounds": {
            "latitude": list(GEO_LAT_RANGE),
            "longitude": list(GEO_LON_RANGE),
        },
        "note": (
            "FRAUD / NON_FRAUD batch outputs are model predictions, not confirmed fraud decisions. "
            "Column names must match the external contract exactly; extra columns are ignored at scoring. "
            "ULB D3 validation (V1–V28, Amount) is a separate report and never authorises this engine."
        ),
    }


def extended_row_checks(record: dict[str, Any]) -> None:
    """Raise InvalidTransactionError without embedding cell values."""
    reason = classify_external_row(record)
    if reason:
        raise InvalidTransactionError(reason)