"""Human review of External batch predictions (D6) — file persistence only.

Decisions live under ``imports/{dataset_id}/external_human_reviews/`` and never
touch MongoDB or the ULB Human Review workflow.

Queue rule: scored rows with prediction FRAUD **or** risk_level HIGH/CRITICAL.
Ground-truth evaluation (D5.7) is a separate statistical path and is not used here.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.config import Settings, get_settings
from src.data.imports import DatasetImportNotFoundError, get_import, import_paths
from src.external_fraud.analytics import iter_enriched_scored_rows
from src.external_fraud.batch_inference import ExternalBatchNotFoundError, read_prediction_metadata
from src.external_fraud.constants import ENGINE_BUSINESS_ID

REVIEW_DIR = "external_human_reviews"
REVIEW_FILE = "reviews.json"

ReviewStatus = Literal["PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]
FINAL_STATUSES = frozenset({"CONFIRMED_FRAUD", "FALSE_POSITIVE"})
ALLOWED_STATUSES = frozenset({"PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"})
MIN_COMMENT_LENGTH = 5
DEFAULT_REVIEWER_ID = "demo-analyst"

_PROCESS_LOCK = threading.Lock()
_DATASET_LOCKS: dict[str, threading.Lock] = {}


class ExternalHumanReviewError(Exception):
    def __init__(self, message: str, *, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class ExternalHumanReviewNotFoundError(Exception):
    def __init__(self, dataset_id: str, *, row_index: int | None = None) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id
        self.row_index = row_index


class ExternalHumanReviewConflictError(Exception):
    def __init__(self, message: str, *, dataset_id: str, row_index: int) -> None:
        super().__init__(message)
        self.message = message
        self.dataset_id = dataset_id
        self.row_index = row_index


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _dataset_lock(dataset_id: str) -> threading.Lock:
    with _PROCESS_LOCK:
        lock = _DATASET_LOCKS.get(dataset_id)
        if lock is None:
            lock = threading.Lock()
            _DATASET_LOCKS[dataset_id] = lock
        return lock


def review_dir(dataset_id: str, settings: Settings | None = None) -> Path:
    return import_paths(dataset_id, settings).dataset_dir / REVIEW_DIR


def _review_path(dataset_id: str, settings: Settings | None = None) -> Path:
    return review_dir(dataset_id, settings) / REVIEW_FILE


def _empty_store(dataset_id: str) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "engine": ENGINE_BUSINESS_ID,
        "updated_at_utc": None,
        "decisions": {},
        "note": (
            "Human analyst decisions on External model predictions. "
            "Not MongoDB ULB reviews. Not ground-truth evaluation."
        ),
    }


def _read_store(dataset_id: str, settings: Settings | None = None) -> dict[str, Any]:
    path = _review_path(dataset_id, settings)
    if not path.is_file():
        return _empty_store(dataset_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExternalHumanReviewError("Could not read external human reviews.") from exc
    if not isinstance(payload, dict):
        return _empty_store(dataset_id)
    payload.setdefault("dataset_id", dataset_id)
    payload.setdefault("engine", ENGINE_BUSINESS_ID)
    payload.setdefault("decisions", {})
    return payload


def _write_store(dataset_id: str, store: dict[str, Any], settings: Settings | None = None) -> None:
    root = review_dir(dataset_id, settings)
    root.mkdir(parents=True, exist_ok=True)
    path = _review_path(dataset_id, settings)
    tmp = path.with_suffix(".json.tmp")
    store = dict(store)
    store["updated_at_utc"] = _utc_now()
    blob = json.dumps(store, indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def is_review_queue_row(row: dict[str, Any]) -> bool:
    prediction = str(row.get("prediction") or "")
    risk_level = str(row.get("risk_level") or "")
    return prediction == "FRAUD" or risk_level in {"HIGH", "CRITICAL"}


def _require_completed_batch(dataset_id: str, settings: Settings | None) -> dict[str, Any]:
    try:
        get_import(dataset_id, settings)
    except DatasetImportNotFoundError:
        raise
    meta = read_prediction_metadata(dataset_id, settings)
    if meta.get("status") != "completed":
        raise ExternalBatchNotFoundError(dataset_id)
    return meta


def _decision_key(row_index: int) -> str:
    return str(int(row_index))


def list_external_human_reviews(
    dataset_id: str,
    settings: Settings | None = None,
    *,
    status_filter: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """Return queue + decisions for the completed External batch (no Mongo)."""
    cfg = settings or get_settings()
    _require_completed_batch(dataset_id, cfg)
    store = _read_store(dataset_id, cfg)
    decisions: dict[str, Any] = store.get("decisions") or {}

    items: list[dict[str, Any]] = []
    pending = confirmed = false_positive = 0
    for row in iter_enriched_scored_rows(dataset_id, cfg):
        if not is_review_queue_row(row):
            continue
        key = _decision_key(row["row_index"])
        saved = decisions.get(key)
        if isinstance(saved, dict) and saved.get("status") in ALLOWED_STATUSES:
            status = str(saved["status"])
            comment = saved.get("comment")
            reviewer_id = saved.get("reviewer_id")
            decided_at = saved.get("decided_at_utc")
            version = int(saved.get("version") or 1)
        else:
            status = "PENDING_REVIEW"
            comment = None
            reviewer_id = None
            decided_at = None
            version = 0

        if status == "PENDING_REVIEW":
            pending += 1
        elif status == "CONFIRMED_FRAUD":
            confirmed += 1
        elif status == "FALSE_POSITIVE":
            false_positive += 1

        if status_filter and status_filter != "ALL" and status != status_filter:
            continue

        items.append(
            {
                "row_index": row["row_index"],
                "trans_date": row.get("trans_date"),
                "merchant": row.get("merchant"),
                "category": row.get("category"),
                "amt": row.get("amt"),
                "prediction": row["prediction"],
                "risk_score": row["risk_score"],
                "risk_level": row["risk_level"],
                "review_status": status,
                "comment": comment,
                "reviewer_id": reviewer_id,
                "decided_at_utc": decided_at,
                "version": version,
            }
        )

    total = len(items)
    page = items[offset : offset + limit]
    return {
        "dataset_id": dataset_id,
        "engine": ENGINE_BUSINESS_ID,
        "summary": {
            "queue_total": pending + confirmed + false_positive,
            "pending_review": pending,
            "confirmed_fraud": confirmed,
            "false_positive": false_positive,
        },
        "items": page,
        "offset": offset,
        "limit": limit,
        "returned": len(page),
        "total": total,
        "updated_at_utc": store.get("updated_at_utc"),
        "note": (
            "Queue = FRAUD predictions or HIGH/CRITICAL risk. "
            "Human decisions are model-agnostic analyst labels, not ground truth CSV evaluation. "
            "Stored under the dataset folder only (no MongoDB)."
        ),
    }


def submit_external_human_review(
    dataset_id: str,
    *,
    row_index: int,
    status: str,
    comment: str | None,
    reviewer_id: str | None = None,
    expected_version: int | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    _require_completed_batch(dataset_id, cfg)
    if status not in ALLOWED_STATUSES:
        raise ExternalHumanReviewError(
            "Invalid review status.",
            details=[{"field": "status", "message": "invalid_status"}],
        )

    comment_text = (comment or "").strip()
    if status in FINAL_STATUSES and len(comment_text) < MIN_COMMENT_LENGTH:
        raise ExternalHumanReviewError(
            f"A comment of at least {MIN_COMMENT_LENGTH} characters is required for a final decision.",
            details=[{"field": "comment", "message": "required"}],
        )

    reviewer = (reviewer_id or DEFAULT_REVIEWER_ID).strip() or DEFAULT_REVIEWER_ID
    target = None
    for row in iter_enriched_scored_rows(dataset_id, cfg):
        if int(row["row_index"]) == int(row_index):
            target = row
            break
    if target is None:
        raise ExternalHumanReviewNotFoundError(dataset_id, row_index=row_index)
    if not is_review_queue_row(target):
        raise ExternalHumanReviewError(
            "This row is not eligible for External human review "
            "(requires FRAUD prediction or HIGH/CRITICAL risk).",
            details=[{"field": "row_index", "message": "not_in_queue"}],
        )

    lock = _dataset_lock(dataset_id)
    with lock:
        store = _read_store(dataset_id, cfg)
        decisions = dict(store.get("decisions") or {})
        key = _decision_key(row_index)
        existing = decisions.get(key) if isinstance(decisions.get(key), dict) else None
        current_version = int(existing.get("version") or 0) if existing else 0
        if expected_version is not None and int(expected_version) != current_version:
            raise ExternalHumanReviewConflictError(
                "Review version conflict; reload and try again.",
                dataset_id=dataset_id,
                row_index=row_index,
            )
        if existing and existing.get("status") in FINAL_STATUSES and status != existing.get("status"):
            # Allow change only with matching expected_version bump path; treat finals as editable
            # when version matches (academic demo). Conflict if version mismatched already handled.
            pass

        decision = {
            "row_index": int(row_index),
            "status": status,
            "comment": comment_text if comment_text else None,
            "reviewer_id": reviewer,
            "decided_at_utc": _utc_now(),
            "version": current_version + 1,
            "prediction_snapshot": {
                "prediction": target["prediction"],
                "risk_score": target["risk_score"],
                "risk_level": target["risk_level"],
                "merchant": target.get("merchant"),
                "category": target.get("category"),
                "amt": target.get("amt"),
                "trans_date": target.get("trans_date"),
            },
        }
        decisions[key] = decision
        store["decisions"] = decisions
        _write_store(dataset_id, store, cfg)

    return {
        "dataset_id": dataset_id,
        "decision": decision,
        "note": "Decision saved under the dataset folder. Not an ULB Mongo review.",
    }
