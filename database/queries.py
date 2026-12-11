"""Shared filter / sort helpers for transaction reads (MongoDB and in-memory).

Read-only: nothing here writes or deletes. Dates are always interpreted as UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

from database.documents import PUBLIC_RESULT_FIELDS
from database.review import REVIEW_STATUSES, default_review_for_legacy_document

PredictionFilter = Literal["NORMAL", "SUSPICIOUS"]
RiskLevelFilter = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ReviewStatusFilter = Literal["PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NOT_REQUIRED"]
SortField = Literal[
    "created_at_desc",
    "created_at_asc",
    "risk_score_desc",
    "risk_score_asc",
    "amount_desc",
    "amount_asc",
]
TimeBucket = Literal["hour", "day"]

MAX_LIMIT = 100
DEFAULT_LIMIT = 25
MAX_TIMESERIES_POINTS = 500
MAX_SCATTER_POINTS = 500
HISTOGRAM_BINS = 20

SORT_SPECS: dict[str, list[tuple[str, int]]] = {
    "created_at_desc": [("created_at", -1)],
    "created_at_asc": [("created_at", 1)],
    "risk_score_desc": [("result.risk_score", -1), ("created_at", -1)],
    "risk_score_asc": [("result.risk_score", 1), ("created_at", -1)],
    "amount_desc": [("transaction.Amount", -1), ("created_at", -1)],
    "amount_asc": [("transaction.Amount", 1), ("created_at", -1)],
}


@dataclass(frozen=True)
class TransactionQuery:
    prediction: PredictionFilter | None = None
    risk_level: RiskLevelFilter | None = None
    min_risk_score: float | None = None
    max_risk_score: float | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    from_utc: datetime | None = None
    to_utc: datetime | None = None
    q: str | None = None
    review_status: ReviewStatusFilter | None = None
    sort: SortField = "created_at_desc"
    limit: int = DEFAULT_LIMIT
    offset: int = 0

    def mongo_filter(self) -> dict[str, Any]:
        filt: dict[str, Any] = {}
        if self.prediction is not None:
            filt["result.prediction"] = self.prediction
        if self.risk_level is not None:
            filt["result.risk_level"] = self.risk_level
        if self.review_status is not None:
            # Legacy docs without review: treated as derived status only in memory filters.
            filt["review.status"] = self.review_status
        risk: dict[str, Any] = {}
        if self.min_risk_score is not None:
            risk["$gte"] = self.min_risk_score
        if self.max_risk_score is not None:
            risk["$lte"] = self.max_risk_score
        if risk:
            filt["result.risk_score"] = risk
        amount: dict[str, Any] = {}
        if self.min_amount is not None:
            amount["$gte"] = self.min_amount
        if self.max_amount is not None:
            amount["$lte"] = self.max_amount
        if amount:
            filt["transaction.Amount"] = amount
        created: dict[str, Any] = {}
        if self.from_utc is not None:
            created["$gte"] = ensure_utc(self.from_utc)
        if self.to_utc is not None:
            created["$lte"] = ensure_utc(self.to_utc)
        if created:
            filt["created_at"] = created
        if self.q:
            # Prefix / substring search on transaction_id (case-sensitive, escaped).
            filt["transaction_id"] = {"$regex": _escape_regex(self.q)}
        return filt

    def mongo_sort(self) -> list[tuple[str, int]]:
        return list(SORT_SPECS[self.sort])


@dataclass(frozen=True)
class StatsWindow:
    from_utc: datetime | None = None
    to_utc: datetime | None = None

    def mongo_filter(self) -> dict[str, Any]:
        created: dict[str, Any] = {}
        if self.from_utc is not None:
            created["$gte"] = ensure_utc(self.from_utc)
        if self.to_utc is not None:
            created["$lte"] = ensure_utc(self.to_utc)
        return {"created_at": created} if created else {}


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _escape_regex(text: str) -> str:
    special = r"\.^$*+?{}[]|()\\"
    return "".join("\\" + ch if ch in special else ch for ch in text)


def document_matches(doc: Mapping[str, Any], query: TransactionQuery) -> bool:
    """In-memory equivalent of ``TransactionQuery.mongo_filter``."""
    result = doc.get("result") or {}
    transaction = doc.get("transaction") or {}
    if query.prediction is not None and result.get("prediction") != query.prediction:
        return False
    if query.risk_level is not None and result.get("risk_level") != query.risk_level:
        return False
    score = result.get("risk_score")
    if query.min_risk_score is not None and (score is None or float(score) < query.min_risk_score):
        return False
    if query.max_risk_score is not None and (score is None or float(score) > query.max_risk_score):
        return False
    amount = transaction.get("Amount")
    if query.min_amount is not None and (amount is None or float(amount) < query.min_amount):
        return False
    if query.max_amount is not None and (amount is None or float(amount) > query.max_amount):
        return False
    created = doc.get("created_at")
    if isinstance(created, datetime):
        created = ensure_utc(created)
    if query.from_utc is not None and (created is None or created < ensure_utc(query.from_utc)):
        return False
    if query.to_utc is not None and (created is None or created > ensure_utc(query.to_utc)):
        return False
    if query.q and query.q not in str(doc.get("transaction_id", "")):
        return False
    if query.review_status is not None:
        review = doc.get("review") or default_review_for_legacy_document(doc)
        if review.get("status") != query.review_status:
            return False
    return True


def sort_documents(docs: list[dict[str, Any]], sort: SortField) -> list[dict[str, Any]]:
    def key(doc: Mapping[str, Any]):
        created = doc.get("created_at") or datetime.min.replace(tzinfo=timezone.utc)
        if isinstance(created, datetime) and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        elif isinstance(created, datetime):
            created = ensure_utc(created)
        score = float((doc.get("result") or {}).get("risk_score") or 0.0)
        amount = float((doc.get("transaction") or {}).get("Amount") or 0.0)
        if sort == "created_at_asc":
            return (created,)
        if sort == "created_at_desc":
            return (created,)
        if sort == "risk_score_desc":
            return (-score, created)
        if sort == "risk_score_asc":
            return (score, created)
        if sort == "amount_desc":
            return (-amount, created)
        if sort == "amount_asc":
            return (amount, created)
        return (created,)

    ordered = sorted(docs, key=key)
    if sort == "created_at_desc":
        ordered.reverse()
    return ordered


def _iso_maybe(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat(timespec="seconds")
    return str(value)


def public_result(result: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = result or {}
    return {key: raw[key] for key in PUBLIC_RESULT_FIELDS if key in raw}


def public_review(doc: Mapping[str, Any]) -> dict[str, Any]:
    review = dict(doc.get("review") or default_review_for_legacy_document(doc))
    return {
        "status": review.get("status"),
        "comment": review.get("comment"),
        "reviewer_id": review.get("reviewer_id"),
        "reviewed_at": _iso_maybe(review.get("reviewed_at")),
        "updated_at": _iso_maybe(review.get("updated_at")),
        "version": int(review.get("version") or 1),
    }


def public_review_history(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    history = []
    for entry in doc.get("review_history") or []:
        history.append(
            {
                "from_status": entry.get("from_status"),
                "to_status": entry.get("to_status"),
                "comment": entry.get("comment"),
                "reviewer_id": entry.get("reviewer_id"),
                "at": _iso_maybe(entry.get("at")),
                "version": entry.get("version"),
            }
        )
    return history


def public_document(doc: Mapping[str, Any], *, include_features: bool) -> dict[str, Any]:
    """API-facing document: no Mongo ``_id``, no engine ``model`` metadata."""
    transaction = dict(doc.get("transaction") or {})
    created = doc.get("created_at")
    if isinstance(created, datetime):
        created = ensure_utc(created).isoformat(timespec="seconds")
    out: dict[str, Any] = {
        "transaction_id": doc.get("transaction_id"),
        "request_id": doc.get("request_id"),
        "created_at": created,
        "amount": float(transaction.get("Amount", 0.0)),
        "result": public_result(doc.get("result")),
        "review": public_review(doc),
        "review_history": public_review_history(doc),
    }
    if include_features:
        out["transaction"] = transaction
    return out
