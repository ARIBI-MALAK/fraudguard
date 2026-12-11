"""In-memory stand-in for the MongoDB repository (tests only - nothing here touches a database)."""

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


class InMemoryTransactionRepository:
    """Same behaviour as ``MongoTransactionRepository``: unique ``transaction_id``, 503-style
    failure when "down". ``available = False`` simulates a MongoDB outage."""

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
        ordered = sort_documents(matched, query.sort)
        total = len(ordered)
        page = ordered[query.offset : query.offset + query.limit]
        return [public_document(d, include_features=False) for d in page], total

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
