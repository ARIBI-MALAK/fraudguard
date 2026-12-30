"""Read-only analytics over completed external batch predictions (D5.6).

Joins ``predictions.csv`` to ``original.csv`` on ``row_index`` (DictReader order)
and copies only safe business fields: ``category``, ``merchant``, ``amt``.
Never reads or returns PII (names, PAN, address, DOB, geo, trans_num).

Does not score, train, or rewrite prediction artefacts.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import Settings, get_settings
from src.data.imports import import_paths
from src.external_fraud.batch_inference import (
    ExternalBatchNotFoundError,
    _canonicalise_counts,
    _predictions_path,
    read_prediction_metadata,
)
from src.external_fraud.constants import ENGINE_BUSINESS_ID, RISK_LEVELS

SAFE_CONTEXT_COLUMNS = ("category", "merchant", "amt", "trans_date_trans_time")
BLOCKED_COLUMNS = frozenset(
    {
        "cc_num",
        "first",
        "last",
        "street",
        "dob",
        "trans_num",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "unix_time",
        "Unnamed: 0",
    }
)
MISSING_LABEL = "(missing)"
SCORE_BIN_EDGES = tuple(range(0, 101, 10))  # 0,10,...,100
DEFAULT_MERCHANT_MIN_VOLUME = 3
MAX_FILTER_OPTIONS = 80
MAX_MERCHANT_ROWS = 100


@dataclass
class AnalyticsFilters:
    prediction: str | None = None
    risk_level: str | None = None
    category: str | None = None
    merchant: str | None = None
    amt_min: float | None = None
    amt_max: float | None = None
    score_min: int | None = None
    score_max: int | None = None
    merchant_min_volume: int = DEFAULT_MERCHANT_MIN_VOLUME

    def as_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction or "ALL",
            "risk_level": self.risk_level or "ALL",
            "category": self.category or "ALL",
            "merchant": self.merchant or "ALL",
            "amt_min": self.amt_min,
            "amt_max": self.amt_max,
            "score_min": self.score_min,
            "score_max": self.score_max,
            "merchant_min_volume": self.merchant_min_volume,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_label(value: Any) -> str:
    if value is None:
        return MISSING_LABEL
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return MISSING_LABEL
    return text


def _parse_amt(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_bin_label(score: int) -> str:
    if score >= 100:
        return "100"
    lo = (int(score) // 10) * 10
    return f"{lo}-{lo + 9}"


def _row_passes(row: dict[str, Any], filters: AnalyticsFilters) -> bool:
    if filters.prediction and row["prediction"] != filters.prediction:
        return False
    if filters.risk_level and row["risk_level"] != filters.risk_level:
        return False
    if filters.category and row["category"] != filters.category:
        return False
    if filters.merchant and row["merchant"] != filters.merchant:
        return False
    score = int(row["risk_score"])
    if filters.score_min is not None and score < filters.score_min:
        return False
    if filters.score_max is not None and score > filters.score_max:
        return False
    amt = row.get("amt")
    if filters.amt_min is not None:
        if amt is None or amt < filters.amt_min:
            return False
    if filters.amt_max is not None:
        if amt is None or amt > filters.amt_max:
            return False
    return True


def _require_completed(dataset_id: str, settings: Settings | None) -> dict[str, Any]:
    meta = _canonicalise_counts(read_prediction_metadata(dataset_id, settings))
    if meta.get("status") != "completed":
        raise ExternalBatchNotFoundError(dataset_id)
    pred_path = _predictions_path(dataset_id, settings)
    if not pred_path.is_file():
        raise ExternalBatchNotFoundError(dataset_id)
    return meta


def iter_enriched_scored_rows(
    dataset_id: str,
    settings: Settings | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream scored rows joined to safe original fields. Memory: O(1) besides IO."""
    cfg = settings or get_settings()
    _require_completed(dataset_id, cfg)
    original = import_paths(dataset_id, cfg).original_csv
    pred_path = _predictions_path(dataset_id, cfg)

    with pred_path.open("r", encoding="utf-8", newline="") as pred_handle:
        pred_reader = csv.DictReader(pred_handle)
        next_pred = next(pred_reader, None)
        with original.open("r", encoding="utf-8-sig", newline="") as orig_handle:
            orig_reader = csv.DictReader(orig_handle)
            header = list(orig_reader.fieldnames or [])
            has_category = "category" in header
            has_merchant = "merchant" in header
            has_amt = "amt" in header
            has_date = "trans_date_trans_time" in header

            for row_index, orig in enumerate(orig_reader):
                if next_pred is None:
                    break
                try:
                    target = int(next_pred["row_index"])
                except (TypeError, ValueError):
                    next_pred = next(pred_reader, None)
                    continue
                if row_index < target:
                    continue
                if row_index > target:
                    # Prediction index not found in original — skip prediction.
                    next_pred = next(pred_reader, None)
                    continue

                category = _safe_label(orig.get("category")) if has_category else None
                merchant = _safe_label(orig.get("merchant")) if has_merchant else None
                amt = _parse_amt(orig.get("amt")) if has_amt else None
                trans_date = _safe_label(orig.get("trans_date_trans_time")) if has_date else None
                if trans_date == MISSING_LABEL:
                    trans_date = None
                yield {
                    "row_index": row_index,
                    "prediction": next_pred["prediction"],
                    "risk_score": int(next_pred["risk_score"]),
                    "risk_level": next_pred["risk_level"],
                    "category": category,
                    "merchant": merchant,
                    "amt": amt,
                    "trans_date": trans_date,
                }
                next_pred = next(pred_reader, None)


def _empty_accum() -> dict[str, Any]:
    return {
        "processed_rows": 0,
        "fraud_predictions": 0,
        "non_fraud_predictions": 0,
        "risk_level_distribution": {k: 0 for k in RISK_LEVELS},
        "score_histogram": { _score_bin_label(b): 0 for b in range(0, 100, 10)} | {"100": 0},
        "high_critical_count": 0,
        "amt_sum": 0.0,
        "amt_count": 0,
        "amt_fraud_sum": 0.0,
        "amt_fraud_count": 0,
        "amt_non_fraud_sum": 0.0,
        "amt_non_fraud_count": 0,
        "amt_by_risk": {k: {"sum": 0.0, "count": 0} for k in RISK_LEVELS},
        "categories": {},
        "merchants": {},
        "category_options": set(),
        "merchant_counts": {},
    }


def _touch_group(store: dict[str, dict[str, Any]], key: str, row: dict[str, Any]) -> None:
    bucket = store.setdefault(
        key,
        {"transactions": 0, "fraud_predictions": 0, "score_sum": 0, "amt_sum": 0.0, "amt_count": 0},
    )
    bucket["transactions"] += 1
    if row["prediction"] == "FRAUD":
        bucket["fraud_predictions"] += 1
    bucket["score_sum"] += int(row["risk_score"])
    if row.get("amt") is not None:
        bucket["amt_sum"] += float(row["amt"])
        bucket["amt_count"] += 1


def _accumulate(acc: dict[str, Any], row: dict[str, Any]) -> None:
    acc["processed_rows"] += 1
    if row["prediction"] == "FRAUD":
        acc["fraud_predictions"] += 1
    else:
        acc["non_fraud_predictions"] += 1
    level = row["risk_level"]
    if level in acc["risk_level_distribution"]:
        acc["risk_level_distribution"][level] += 1
    if level in {"HIGH", "CRITICAL"}:
        acc["high_critical_count"] += 1
    acc["score_histogram"][_score_bin_label(int(row["risk_score"]))] += 1
    amt = row.get("amt")
    if amt is not None:
        acc["amt_sum"] += amt
        acc["amt_count"] += 1
        acc["amt_by_risk"][level]["sum"] += amt
        acc["amt_by_risk"][level]["count"] += 1
        if row["prediction"] == "FRAUD":
            acc["amt_fraud_sum"] += amt
            acc["amt_fraud_count"] += 1
        else:
            acc["amt_non_fraud_sum"] += amt
            acc["amt_non_fraud_count"] += 1
    if row.get("category") is not None:
        acc["category_options"].add(row["category"])
        _touch_group(acc["categories"], row["category"], row)
    if row.get("merchant") is not None:
        acc["merchant_counts"][row["merchant"]] = acc["merchant_counts"].get(row["merchant"], 0) + 1
        _touch_group(acc["merchants"], row["merchant"], row)


def _finalise_groups(groups: dict[str, dict[str, Any]], *, min_volume: int = 1) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, g in groups.items():
        n = int(g["transactions"])
        if n < min_volume:
            continue
        fraud = int(g["fraud_predictions"])
        rows.append(
            {
                "name": name,
                "transactions": n,
                "fraud_predictions": fraud,
                "fraud_prediction_rate": round((fraud / n) * 100.0, 4) if n else 0.0,
                "mean_risk_score": round(g["score_sum"] / n, 2) if n else 0.0,
                "mean_amt": round(g["amt_sum"] / g["amt_count"], 4) if g["amt_count"] else None,
            }
        )
    rows.sort(key=lambda r: (-r["fraud_predictions"], -r["transactions"], r["name"]))
    return rows


def compute_external_analytics(
    dataset_id: str,
    settings: Settings | None = None,
    filters: AnalyticsFilters | None = None,
) -> dict[str, Any]:
    """Aggregates over scored rows only. Does not re-predict."""
    cfg = settings or get_settings()
    filters = filters or AnalyticsFilters()
    meta = _require_completed(dataset_id, cfg)
    orig_header = []
    original = import_paths(dataset_id, cfg).original_csv
    with original.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        orig_header = list(reader.fieldnames or [])
    available = {
        "category": "category" in orig_header,
        "merchant": "merchant" in orig_header,
        "amt": "amt" in orig_header,
        "trans_date": "trans_date_trans_time" in orig_header,
    }

    acc = _empty_accum()
    for row in iter_enriched_scored_rows(dataset_id, cfg):
        if not _row_passes(row, filters):
            continue
        _accumulate(acc, row)

    processed = acc["processed_rows"]
    fraud = acc["fraud_predictions"]
    coverage = str(meta.get("coverage") or "valid_rows_only").upper()
    if coverage not in {"FULL", "VALID_ROWS_ONLY"}:
        coverage = "FULL" if int(meta.get("rows_skipped_invalid") or 0) == 0 else "VALID_ROWS_ONLY"

    category_rows = _finalise_groups(acc["categories"]) if available["category"] else []
    merchant_rows = (
        _finalise_groups(acc["merchants"], min_volume=max(1, filters.merchant_min_volume))
        if available["merchant"]
        else []
    )
    top_merchants = merchant_rows[:20]

    def _mean(total: float, n: int) -> float | None:
        return round(total / n, 4) if n else None

    amt_by_risk = []
    for level in RISK_LEVELS:
        bucket = acc["amt_by_risk"][level]
        amt_by_risk.append(
            {
                "risk_level": level,
                "transactions": int(acc["risk_level_distribution"][level]),
                "amount_sum": round(bucket["sum"], 4),
                "amount_mean": _mean(bucket["sum"], int(bucket["count"])),
            }
        )

    hist = [{"bucket": k, "count": acc["score_histogram"][k]} for k in [*[f"{i}-{i+9}" for i in range(0, 100, 10)], "100"]]

    cat_options = sorted(acc["category_options"])[:MAX_FILTER_OPTIONS]
    merchant_options = [
        k
        for k, _ in sorted(acc["merchant_counts"].items(), key=lambda kv: (-kv[1], kv[0]))[
            :MAX_FILTER_OPTIONS
        ]
    ]

    return {
        "dataset_id": dataset_id,
        "generated_at_utc": _utc_now(),
        "engine": ENGINE_BUSINESS_ID,
        "status": "completed",
        "coverage": coverage,
        "available_dimensions": available,
        "filters": filters.as_dict(),
        "batch": {
            "total_rows": int(meta.get("total_rows") or 0),
            "processed_rows": int(meta.get("processed_rows") or 0),
            "rows_skipped_invalid": int(meta.get("rows_skipped_invalid") or 0),
            "fraud_predictions": int(meta.get("fraud_predictions") or 0),
            "non_fraud_predictions": int(meta.get("non_fraud_predictions") or 0),
            "coverage": coverage,
        },
        "kpis": {
            "dataset_total_rows": int(meta.get("total_rows") or 0),
            "processed_rows": processed,
            "rows_skipped_invalid": int(meta.get("rows_skipped_invalid") or 0),
            "fraud_predictions": fraud,
            "non_fraud_predictions": acc["non_fraud_predictions"],
            "fraud_prediction_rate": round((fraud / processed) * 100.0, 4) if processed else 0.0,
            "high_critical_count": acc["high_critical_count"],
            "coverage": coverage,
            "filtered": processed != int(meta.get("processed_rows") or 0)
            or any(
                v not in (None, "ALL")
                for k, v in filters.as_dict().items()
                if k != "merchant_min_volume"
            ),
        },
        "prediction_distribution": {
            "FRAUD": fraud,
            "NON_FRAUD": acc["non_fraud_predictions"],
        },
        "risk_level_distribution": acc["risk_level_distribution"],
        "score_histogram": hist,
        "categories": category_rows,
        "merchants": merchant_rows[:MAX_MERCHANT_ROWS],
        "top_merchants_by_fraud_predictions": top_merchants,
        "amounts": {
            "available": available["amt"],
            "processed_amount_sum": round(acc["amt_sum"], 4) if available["amt"] else None,
            "fraud_amount_sum": round(acc["amt_fraud_sum"], 4) if available["amt"] else None,
            "mean_amount": _mean(acc["amt_sum"], acc["amt_count"]),
            "mean_amount_fraud": _mean(acc["amt_fraud_sum"], acc["amt_fraud_count"]),
            "mean_amount_non_fraud": _mean(acc["amt_non_fraud_sum"], acc["amt_non_fraud_count"]),
            "by_risk_level": amt_by_risk if available["amt"] else [],
        },
        "filter_options": {
            "categories": cat_options,
            "merchants": merchant_options,
        },
        "note": (
            "FRAUD / NON_FRAUD are model predictions, not confirmed fraud. "
            "Fraud prediction rate is not a real fraud rate. "
            "Merchant / category tables describe predictions on scored rows only; "
            "a merchant is not labelled fraudulent. "
            "Statistics ignore invalid skipped rows. "
            "PII is never joined or exported."
        ),
    }


def list_analytics_rows(
    dataset_id: str,
    settings: Settings | None = None,
    filters: AnalyticsFilters | None = None,
    *,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    filters = filters or AnalyticsFilters()
    items: list[dict[str, Any]] = []
    total = 0
    for row in iter_enriched_scored_rows(dataset_id, cfg):
        if not _row_passes(row, filters):
            continue
        if total >= offset and len(items) < limit:
            items.append(
                {
                    "row_index": row["row_index"],
                    "prediction": row["prediction"],
                    "risk_score": row["risk_score"],
                    "risk_level": row["risk_level"],
                    "category": row["category"],
                    "merchant": row["merchant"],
                    "amt": row["amt"],
                    "trans_date": row.get("trans_date"),
                }
            )
        total += 1
    return {
        "dataset_id": dataset_id,
        "items": items,
        "offset": offset,
        "limit": limit,
        "returned": len(items),
        "total": total,
        "note": "Scored rows only. Predictions are model outputs, not confirmed fraud. No PII.",
    }


def iter_filtered_csv_rows(
    dataset_id: str,
    settings: Settings | None = None,
    filters: AnalyticsFilters | None = None,
) -> Iterator[dict[str, Any]]:
    filters = filters or AnalyticsFilters()
    for row in iter_enriched_scored_rows(dataset_id, settings):
        if _row_passes(row, filters):
            yield row


_FORMULA_PREFIXES = ("=", "+", "-", "@")


def sanitize_csv_text_cell(value: Any) -> str:
    """Neutralise spreadsheet formula injection; leave ordinary text unchanged."""
    if value is None:
        return ""
    text = str(value)
    if not text:
        return text
    if text[0] in _FORMULA_PREFIXES or text[0] in {"\t", "\r"}:
        return f"'{text}"
    return text


def filtered_csv_bytes(
    dataset_id: str,
    settings: Settings | None = None,
    filters: AnalyticsFilters | None = None,
) -> tuple[bytes, int]:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "row_index",
            "trans_date",
            "prediction",
            "risk_score",
            "risk_level",
            "category",
            "merchant",
            "amt",
        ],
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    n = 0
    for row in iter_filtered_csv_rows(dataset_id, settings, filters):
        writer.writerow(
            {
                "row_index": row["row_index"],
                "trans_date": sanitize_csv_text_cell(row.get("trans_date") or ""),
                "prediction": row["prediction"],
                "risk_score": row["risk_score"],
                "risk_level": row["risk_level"],
                "category": sanitize_csv_text_cell(row["category"] if row["category"] is not None else ""),
                "merchant": sanitize_csv_text_cell(row["merchant"] if row["merchant"] is not None else ""),
                "amt": row["amt"] if row["amt"] is not None else "",
            }
        )
        n += 1
    return buf.getvalue().encode("utf-8"), n


def analytics_report_json(
    dataset_id: str,
    settings: Settings | None = None,
    filters: AnalyticsFilters | None = None,
) -> dict[str, Any]:
    payload = compute_external_analytics(dataset_id, settings, filters)
    payload["export_kind"] = "analytical_report"
    return payload
