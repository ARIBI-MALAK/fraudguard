"""Human-review status machine (business layer, independent of the detection engine).

The automatic analysis result (``result.prediction`` / ``risk_level``) is NEVER overwritten
by a human decision. Review status lives only under ``review`` / ``review_history``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Mapping

ReviewStatus = Literal["PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NOT_REQUIRED"]
DecisionStatus = Literal["PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]

REVIEW_STATUSES = frozenset({"PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "NOT_REQUIRED"})
FINAL_STATUSES = frozenset({"CONFIRMED_FRAUD", "FALSE_POSITIVE"})
DEFAULT_REVIEWER_ID = "demo-analyst"
MIN_COMMENT_LENGTH = 5

#: Allowed transitions for this version (CLOSED is out of scope).
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "PENDING_REVIEW": frozenset({"PENDING_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"}),
    "NOT_REQUIRED": frozenset(),  # no human review workflow on non-alert transactions
    "CONFIRMED_FRAUD": frozenset(),
    "FALSE_POSITIVE": frozenset(),
}


class ReviewError(Exception):
    """Base class for review business-rule failures."""


class InvalidReviewTransitionError(ReviewError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ReviewConflictError(ReviewError):
    """Optimistic-lock failure (expected_version mismatch) or final decision already taken."""

    def __init__(self, message: str, *, transaction_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.transaction_id = transaction_id


def requires_human_review(prediction: str, risk_level: str) -> bool:
    return prediction == "SUSPICIOUS" or risk_level in {"HIGH", "CRITICAL"}


def initial_review_status(prediction: str, risk_level: str) -> ReviewStatus:
    return "PENDING_REVIEW" if requires_human_review(prediction, risk_level) else "NOT_REQUIRED"


def build_initial_review(prediction: str, risk_level: str, *, now: datetime | None = None) -> dict[str, Any]:
    stamp = now or datetime.now(timezone.utc)
    status = initial_review_status(prediction, risk_level)
    return {
        "status": status,
        "comment": None,
        "reviewer_id": None,
        "reviewed_at": None,
        "updated_at": stamp,
        "version": 1,
    }


def default_review_for_legacy_document(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Retro-compatible view when an older document has no ``review`` field."""
    result = doc.get("result") or {}
    prediction = str(result.get("prediction") or "NORMAL")
    risk_level = str(result.get("risk_level") or "LOW")
    status = initial_review_status(prediction, risk_level)
    created = doc.get("created_at")
    return {
        "status": status,
        "comment": None,
        "reviewer_id": None,
        "reviewed_at": None,
        "updated_at": created,
        "version": 1,
    }


def validate_review_request(
    *,
    current_status: str,
    new_status: str,
    comment: str | None,
    expected_version: int,
    current_version: int,
) -> str:
    """Return a cleaned comment. Raises ``InvalidReviewTransitionError`` / ``ReviewConflictError``."""
    if expected_version != current_version:
        raise ReviewConflictError(
            f"Version conflict: expected {expected_version}, current is {current_version}. Reload and retry."
        )
    if current_status in FINAL_STATUSES:
        raise ReviewConflictError(
            f"A final decision ({current_status}) is already recorded and cannot be overwritten."
        )
    allowed = ALLOWED_TRANSITIONS.get(current_status, frozenset())
    if new_status not in allowed:
        raise InvalidReviewTransitionError(
            f"Transition from {current_status} to {new_status} is not allowed."
        )
    cleaned = (comment or "").strip()
    if new_status in FINAL_STATUSES and len(cleaned) < MIN_COMMENT_LENGTH:
        raise InvalidReviewTransitionError(
            f"A comment of at least {MIN_COMMENT_LENGTH} characters is required for a final decision."
        )
    if new_status == "PENDING_REVIEW" and cleaned == "":
        cleaned = "Maintenu en attente de validation."
    return cleaned


def apply_review_decision(
    doc: dict[str, Any],
    *,
    new_status: str,
    comment: str,
    reviewer_id: str,
    expected_version: int,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return an updated deep-ish copy of ``doc`` with review + history entry appended."""
    import copy

    stamp = now or datetime.now(timezone.utc)
    updated = copy.deepcopy(doc)
    review = dict(updated.get("review") or default_review_for_legacy_document(doc))
    current_status = str(review.get("status") or "NOT_REQUIRED")
    current_version = int(review.get("version") or 1)
    cleaned = validate_review_request(
        current_status=current_status,
        new_status=new_status,
        comment=comment,
        expected_version=expected_version,
        current_version=current_version,
    )
    new_version = current_version + 1
    history_entry = {
        "from_status": current_status,
        "to_status": new_status,
        "comment": cleaned,
        "reviewer_id": reviewer_id,
        "at": stamp,
        "version": new_version,
    }
    history = list(updated.get("review_history") or [])
    history.append(history_entry)
    updated["review"] = {
        "status": new_status,
        "comment": cleaned,
        "reviewer_id": reviewer_id,
        "reviewed_at": stamp if new_status in FINAL_STATUSES else review.get("reviewed_at"),
        "updated_at": stamp,
        "version": new_version,
    }
    if new_status == "PENDING_REVIEW":
        updated["review"]["reviewed_at"] = None
    updated["review_history"] = history
    return updated
