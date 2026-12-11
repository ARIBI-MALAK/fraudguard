"""In-memory stand-in for the MongoDB repository (tests only)."""

from __future__ import annotations

import copy
import threading
from datetime import datetime, timezone
from typing import Any, Mapping

from database.mongo import DuplicateTransactionError, RepositoryUnavailableError, TransactionNotFoundError
from database.queries import (
    HISTOGRAM_BINS,
    MAX_SCATTER_POINTS,
    StatsWindow,
    TimeBucket,
    TransactionQuery,
    document_matches,
    ensure_utc,
    public_document,
    sort_documents,
)
from database.review import ReviewConflictError, apply_review_decision, default_review_for_legacy_document


class InMemoryTransactionRepository:
    def __init__(self, database_name: str = "fraud_detection_db") -> None:
        self.database_name = database_name
        self.documents: list[dict[str, Any]] = []
        self.available = True
        self.insert_calls = 0
        self.closed = False
        self._lock = threading.Lock()

    def ping(self) -> None:
        if not self.available:
            raise RepositoryUnavailableError("down")

    def insert(self, document: Mapping[str, Any]) -> None:
        with self._lock:
            self.insert_calls += 1
            if not self.available:
                raise RepositoryUnavailableError("the transaction could not be stored")
            if any(d["transaction_id"] == document["transaction_id"] for d in self.documents):
                raise DuplicateTransactionError(str(document["transaction_id"]))
            self.documents.append(copy.deepcopy(dict(document)))

    def get_by_id(self, transaction_id: str) -> dict[str, Any]:
        self._ensure_up()
        for doc in self.documents:
            if doc["transaction_id"] == transaction_id:
                return public_document(doc, include_features=True)
        raise TransactionNotFoundError(transaction_id)

    def list_transactions(self, query: TransactionQuery) -> tuple[list[dict[str, Any]], int]:
        self._ensure_up()
        matched = [d for d in self.documents if document_matches(d, query)]
        # Legacy docs: when filtering by review_status, also match derived status.
        if query.review_status is not None:
            matched = [
                d
                for d in self.documents
                if document_matches(
                    d,
                    TransactionQuery(
                        prediction=query.prediction,
                        risk_level=query.risk_level,
                        min_risk_score=query.min_risk_score,
                        max_risk_score=query.max_risk_score,
                        min_amount=query.min_amount,
                        max_amount=query.max_amount,
                        from_utc=query.from_utc,
                        to_utc=query.to_utc,
                        q=query.q,
                        review_status=None,
                        sort=query.sort,
                        limit=10**9,
                        offset=0,
                    ),
                )
                and (d.get("review") or default_review_for_legacy_document(d)).get("status") == query.review_status
            ]
        ordered = sort_documents(matched, query.sort)
        total = len(ordered)
        page = ordered[query.offset : query.offset + query.limit]
        return [public_document(d, include_features=False) for d in page], total

    def submit_review(
        self,
        transaction_id: str,
        *,
        status: str,
        comment: str | None,
        reviewer_id: str,
        expected_version: int,
    ) -> dict[str, Any]:
        self._ensure_up()
        with self._lock:
            for i, doc in enumerate(self.documents):
                if doc["transaction_id"] != transaction_id:
                    continue
                working = copy.deepcopy(doc)
                if "review" not in working:
                    working["review"] = default_review_for_legacy_document(working)
                    working["review_history"] = list(working.get("review_history") or [])
                updated = apply_review_decision(
                    working,
                    new_status=status,
                    comment=comment or "",
                    reviewer_id=reviewer_id,
                    expected_version=expected_version,
                )
                # Optimistic lock check against stored version
                stored_version = int((doc.get("review") or {}).get("version") or 1) if "review" in doc else 1
                if "review" not in doc and expected_version != 1:
                    raise ReviewConflictError(
                        f"Version conflict: expected {expected_version}, current is 1. Reload and retry.",
                        transaction_id=transaction_id,
                    )
                if "review" in doc and stored_version != expected_version:
                    raise ReviewConflictError(
                        f"Version conflict: expected {expected_version}, current is {stored_version}. Reload and retry.",
                        transaction_id=transaction_id,
                    )
                self.documents[i] = updated
                return public_document(updated, include_features=True)
            raise TransactionNotFoundError(transaction_id)

    def list_review_history(
        self,
        *,
        limit: int,
        offset: int,
        reviewer_id: str | None = None,
        to_status: str | None = None,
        from_utc: datetime | None = None,
        to_utc: datetime | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        self._ensure_up()
        rows: list[dict[str, Any]] = []
        for doc in self.documents:
            for entry in doc.get("review_history") or []:
                at = entry.get("at")
                if isinstance(at, datetime):
                    at_utc = ensure_utc(at)
                else:
                    continue
                if reviewer_id and entry.get("reviewer_id") != reviewer_id:
                    continue
                if to_status and entry.get("to_status") != to_status:
                    continue
                if from_utc is not None and at_utc < ensure_utc(from_utc):
                    continue
                if to_utc is not None and at_utc > ensure_utc(to_utc):
                    continue
                result = doc.get("result") or {}
                rows.append(
                    {
                        "transaction_id": doc.get("transaction_id"),
                        "amount": float((doc.get("transaction") or {}).get("Amount") or 0.0),
                        "prediction": result.get("prediction"),
                        "risk_level": result.get("risk_level"),
                        "risk_score": result.get("risk_score"),
                        "from_status": entry.get("from_status"),
                        "to_status": entry.get("to_status"),
                        "comment": entry.get("comment"),
                        "reviewer_id": entry.get("reviewer_id"),
                        "at": at_utc.isoformat(timespec="seconds"),
                        "version": entry.get("version"),
                    }
                )
        rows.sort(key=lambda r: r["at"] or "", reverse=True)
        total = len(rows)
        return rows[offset : offset + limit], total

    def stats_overview(self, window: StatsWindow) -> dict[str, Any]:
        self._ensure_up()
        docs = self._in_window(window)
        by_risk = {name: 0 for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        suspicious = normal = 0
        risk_scores: list[float] = []
        amounts: list[float] = []
        created_ats: list[datetime] = []
        for doc in docs:
            level = (doc.get("result") or {}).get("risk_level")
            if level in by_risk:
                by_risk[level] += 1
            prediction = (doc.get("result") or {}).get("prediction")
            if prediction == "SUSPICIOUS":
                suspicious += 1
            elif prediction == "NORMAL":
                normal += 1
            score = (doc.get("result") or {}).get("risk_score")
            if score is not None:
                risk_scores.append(float(score))
            amount = (doc.get("transaction") or {}).get("Amount")
            if amount is not None:
                amounts.append(float(amount))
            created = doc.get("created_at")
            if isinstance(created, datetime):
                created_ats.append(ensure_utc(created))
        total = len(docs)
        return {
            "total_transactions": total,
            "suspicious_count": suspicious,
            "normal_count": normal,
            "suspicious_rate": (suspicious / total) if total else 0.0,
            "avg_risk_score": round(sum(risk_scores) / len(risk_scores), 4) if risk_scores else None,
            "avg_amount": round(sum(amounts) / len(amounts), 4) if amounts else None,
            "sum_amount": float(sum(amounts)),
            "max_risk_score": round(max(risk_scores), 4) if risk_scores else None,
            "by_risk_level": by_risk,
            "window": {"from": _iso(window.from_utc), "to": _iso(window.to_utc)},
            "data_from": _iso(min(created_ats)) if created_ats else None,
            "data_to": _iso(max(created_ats)) if created_ats else None,
        }

    def stats_timeseries(self, window: StatsWindow, bucket: TimeBucket) -> list[dict[str, Any]]:
        self._ensure_up()
        buckets: dict[datetime, dict[str, Any]] = {}
        for doc in self._in_window(window):
            created = doc.get("created_at")
            if not isinstance(created, datetime):
                continue
            created = ensure_utc(created)
            key = created.replace(minute=0, second=0, microsecond=0) if bucket == "hour" else created.replace(hour=0, minute=0, second=0, microsecond=0)
            slot = buckets.setdefault(key, {"total": 0, "suspicious": 0, "normal": 0, "scores": []})
            slot["total"] += 1
            prediction = (doc.get("result") or {}).get("prediction")
            if prediction == "SUSPICIOUS":
                slot["suspicious"] += 1
            elif prediction == "NORMAL":
                slot["normal"] += 1
            score = (doc.get("result") or {}).get("risk_score")
            if score is not None:
                slot["scores"].append(float(score))
        points = []
        for start in sorted(buckets)[:500]:
            slot = buckets[start]
            scores = slot["scores"]
            points.append(
                {
                    "bucket_start": _iso(start),
                    "total": slot["total"],
                    "suspicious": slot["suspicious"],
                    "normal": slot["normal"],
                    "avg_risk_score": round(sum(scores) / len(scores), 4) if scores else None,
                }
            )
        return points

    def stats_risk(self, window: StatsWindow) -> dict[str, Any]:
        self._ensure_up()
        docs = self._in_window(window)
        scores = [float((d.get("result") or {}).get("risk_score")) for d in docs if (d.get("result") or {}).get("risk_score") is not None]
        width = 100.0 / HISTOGRAM_BINS
        counts = [0] * HISTOGRAM_BINS
        for score in scores:
            clipped = min(max(score, 0.0), 100.0)
            idx = min(int(clipped / width), HISTOGRAM_BINS - 1) if clipped < 100 else HISTOGRAM_BINS - 1
            counts[idx] += 1
        histogram = [{"bin_start": round(i * width, 4), "bin_end": round((i + 1) * width, 4), "count": counts[i]} for i in range(HISTOGRAM_BINS)]

        level_map = {name: {"count": 0, "amounts": [], "scores": []} for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        pred_map = {"NORMAL": 0, "SUSPICIOUS": 0}
        ordered = sorted(
            docs,
            key=lambda d: ensure_utc(d["created_at"]) if isinstance(d.get("created_at"), datetime) else datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        scatter = []
        for doc in ordered:
            result = doc.get("result") or {}
            level = result.get("risk_level")
            if level in level_map:
                level_map[level]["count"] += 1
                amount = (doc.get("transaction") or {}).get("Amount")
                if amount is not None:
                    level_map[level]["amounts"].append(float(amount))
                if result.get("risk_score") is not None:
                    level_map[level]["scores"].append(float(result["risk_score"]))
            prediction = result.get("prediction")
            if prediction in pred_map:
                pred_map[prediction] += 1
            if len(scatter) < MAX_SCATTER_POINTS:
                scatter.append(
                    {
                        "transaction_id": doc.get("transaction_id"),
                        "amount": float((doc.get("transaction") or {}).get("Amount") or 0.0),
                        "risk_score": float(result.get("risk_score") or 0.0),
                        "prediction": prediction,
                    }
                )
        by_risk_level = {}
        for name, data in level_map.items():
            by_risk_level[name] = {
                "count": data["count"],
                "avg_amount": round(sum(data["amounts"]) / len(data["amounts"]), 4) if data["amounts"] else None,
                "avg_risk_score": round(sum(data["scores"]) / len(data["scores"]), 4) if data["scores"] else None,
            }
        return {
            "histogram": histogram,
            "amount_vs_risk": scatter,
            "by_risk_level": by_risk_level,
            "by_prediction": pred_map,
            "window": {"from": _iso(window.from_utc), "to": _iso(window.to_utc)},
            "sample_size": len(scores),
            "scatter_size": len(scatter),
        }

    def stats_operational(self, window: StatsWindow | None = None) -> dict[str, Any]:
        self._ensure_up()
        window = window or StatsWindow()
        docs = self._in_window(window)
        by_risk = {name: 0 for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        pending = confirmed = false_pos = not_req = legacy = suspicious = normal = 0
        for doc in docs:
            level = (doc.get("result") or {}).get("risk_level")
            if level in by_risk:
                by_risk[level] += 1
            prediction = (doc.get("result") or {}).get("prediction")
            if prediction == "SUSPICIOUS":
                suspicious += 1
            elif prediction == "NORMAL":
                normal += 1
            if "review" not in doc:
                legacy += 1
                status = default_review_for_legacy_document(doc).get("status")
            else:
                status = (doc.get("review") or {}).get("status")
            if status == "PENDING_REVIEW":
                pending += 1
            elif status == "CONFIRMED_FRAUD":
                confirmed += 1
            elif status == "FALSE_POSITIVE":
                false_pos += 1
            elif status == "NOT_REQUIRED":
                not_req += 1
        return {
            "total_received": len(docs),
            "pending_review": pending,
            "confirmed_fraud": confirmed,
            "false_positive": false_pos,
            "not_required": not_req,
            "legacy_without_review": legacy,
            "suspicious_analysis": suspicious,
            "normal_analysis": normal,
            "by_risk_level": by_risk,
            "window": {"from": _iso(window.from_utc), "to": _iso(window.to_utc)},
            "source": "api_transactions",
        }

    def close(self) -> None:
        self.closed = True

    def _ensure_up(self) -> None:
        if not self.available:
            raise RepositoryUnavailableError("down")

    def _in_window(self, window: StatsWindow) -> list[dict[str, Any]]:
        query = TransactionQuery(from_utc=window.from_utc, to_utc=window.to_utc, limit=10**9)
        return [d for d in self.documents if document_matches(d, query)]


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return ensure_utc(value).isoformat(timespec="seconds")
