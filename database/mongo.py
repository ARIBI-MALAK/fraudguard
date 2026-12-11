"""MongoDB persistence for scored transactions (synchronous PyMongo).

Scope and safety
    * The repository works ONLY inside the one database it is given (``fraud_detection_db``
      by default) and only inside one collection (``transactions``). It never lists, reads
      or modifies any other database. MongoDB's own system databases are refused outright.
    * Writes: documents are only inserted. Nothing is updated or deleted.
    * Reads: filtered find / aggregations for the dashboard (Phase 6).
    * A write is acknowledged by the server before ``insert`` returns.

Duplicates are detected by the database itself (unique index on ``transaction_id``).
"""

from __future__ import annotations

import logging
import math
import threading
from datetime import datetime
from typing import Any, Mapping, Protocol

from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

from database.queries import (
    HISTOGRAM_BINS,
    MAX_SCATTER_POINTS,
    StatsWindow,
    TimeBucket,
    TransactionQuery,
    ensure_utc,
    public_document,
)
from database.review import (
    ReviewConflictError,
    apply_review_decision,
    default_review_for_legacy_document,
)

logger = logging.getLogger("fraud_api.mongo")

SYSTEM_DATABASES = frozenset({"admin", "local", "config"})


class RepositoryError(Exception):
    """Base class of persistence errors."""


class DuplicateTransactionError(RepositoryError):
    """A transaction with this ``transaction_id`` is already stored."""

    def __init__(self, transaction_id: str) -> None:
        super().__init__(f"transaction_id '{transaction_id}' already exists")
        self.transaction_id = transaction_id


class TransactionNotFoundError(RepositoryError):
    """No document with this ``transaction_id``."""

    def __init__(self, transaction_id: str) -> None:
        super().__init__(f"transaction_id '{transaction_id}' was not found")
        self.transaction_id = transaction_id


class RepositoryUnavailableError(RepositoryError):
    """The database cannot be reached or the operation failed."""


class TransactionRepository(Protocol):
    """What the API needs from a store. Implemented by MongoDB and by the in-memory test fake."""

    database_name: str

    def ping(self) -> None: ...

    def insert(self, document: Mapping[str, Any]) -> None: ...

    def get_by_id(self, transaction_id: str) -> dict[str, Any]: ...

    def list_transactions(self, query: TransactionQuery) -> tuple[list[dict[str, Any]], int]: ...

    def submit_review(
        self,
        transaction_id: str,
        *,
        status: str,
        comment: str | None,
        reviewer_id: str,
        expected_version: int,
    ) -> dict[str, Any]: ...

    def list_review_history(
        self,
        *,
        limit: int,
        offset: int,
        reviewer_id: str | None = None,
        to_status: str | None = None,
        from_utc: datetime | None = None,
        to_utc: datetime | None = None,
    ) -> tuple[list[dict[str, Any]], int]: ...

    def stats_overview(self, window: StatsWindow) -> dict[str, Any]: ...

    def stats_timeseries(self, window: StatsWindow, bucket: TimeBucket) -> list[dict[str, Any]]: ...

    def stats_risk(self, window: StatsWindow) -> dict[str, Any]: ...

    def stats_operational(self, window: StatsWindow | None = None) -> dict[str, Any]: ...

    def close(self) -> None: ...


class MongoTransactionRepository:
    """Stores and reads scored transactions in ``<database>.<collection>`` only."""

    def __init__(
        self,
        uri: str,
        database_name: str,
        collection_name: str = "transactions",
        timeout_ms: int = 3000,
        client: MongoClient | None = None,
    ) -> None:
        name = (database_name or "").strip()
        if not name:
            raise ValueError("database_name must not be empty")
        if name.lower() in SYSTEM_DATABASES:
            raise ValueError(f"refusing to use the MongoDB system database '{name}'")
        self.database_name = name
        self.collection_name = collection_name
        self._client = client or MongoClient(
            uri,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            socketTimeoutMS=max(timeout_ms, 5000),
            appname="fraud-detection-api",
            tz_aware=True,
        )
        self._db = self._client[name]
        self._collection = self._db[collection_name]
        self._indexes_ready = False
        self._lock = threading.Lock()

    def ping(self) -> None:
        try:
            self._db.command("ping")
        except PyMongoError as exc:
            logger.warning("MongoDB ping failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc

    def ensure_indexes(self) -> None:
        if self._indexes_ready:
            return
        with self._lock:
            if self._indexes_ready:
                return
            try:
                self._collection.create_index([("transaction_id", ASCENDING)], unique=True, name="uniq_transaction_id")
                self._collection.create_index([("created_at", DESCENDING)], name="created_at_desc")
                self._collection.create_index([("result.risk_level", ASCENDING)], name="risk_level")
                self._collection.create_index([("result.prediction", ASCENDING), ("created_at", DESCENDING)], name="prediction_created")
                self._collection.create_index([("review.status", ASCENDING), ("created_at", DESCENDING)], name="review_status_created")
                self._collection.create_index([("review.updated_at", DESCENDING)], name="review_updated_desc")
            except PyMongoError as exc:
                logger.error("Could not create MongoDB indexes: %s", type(exc).__name__)
                raise RepositoryUnavailableError("MongoDB indexes could not be created") from exc
            self._indexes_ready = True

    def insert(self, document: Mapping[str, Any]) -> None:
        self.ensure_indexes()
        try:
            self._collection.insert_one(dict(document))
        except DuplicateKeyError as exc:
            raise DuplicateTransactionError(str(document.get("transaction_id"))) from exc
        except PyMongoError as exc:
            logger.error("MongoDB insert failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("the transaction could not be stored") from exc

    # --- reads ------------------------------------------------------------------------

    def get_by_id(self, transaction_id: str) -> dict[str, Any]:
        try:
            doc = self._collection.find_one({"transaction_id": transaction_id}, {"_id": 0})
        except PyMongoError as exc:
            logger.error("MongoDB find_one failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc
        if doc is None:
            raise TransactionNotFoundError(transaction_id)
        return public_document(doc, include_features=True)

    def list_transactions(self, query: TransactionQuery) -> tuple[list[dict[str, Any]], int]:
        filt = query.mongo_filter()
        try:
            total = self._collection.count_documents(filt)
            cursor = (
                self._collection.find(filt, {"_id": 0})
                .sort(query.mongo_sort())
                .skip(query.offset)
                .limit(query.limit)
            )
            items = [public_document(doc, include_features=False) for doc in cursor]
        except PyMongoError as exc:
            logger.error("MongoDB list failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc
        return items, int(total)

    def stats_overview(self, window: StatsWindow) -> dict[str, Any]:
        filt = window.mongo_filter()
        pipeline = [
            {"$match": filt} if filt else {"$match": {}},
            {
                "$group": {
                    "_id": None,
                    "total": {"$sum": 1},
                    "suspicious": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "SUSPICIOUS"]}, 1, 0]}},
                    "normal": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "NORMAL"]}, 1, 0]}},
                    "avg_risk_score": {"$avg": "$result.risk_score"},
                    "avg_amount": {"$avg": "$transaction.Amount"},
                    "sum_amount": {"$sum": "$transaction.Amount"},
                    "max_risk_score": {"$max": "$result.risk_score"},
                    "min_created_at": {"$min": "$created_at"},
                    "max_created_at": {"$max": "$created_at"},
                }
            },
        ]
        by_level_pipeline = [
            {"$match": filt} if filt else {"$match": {}},
            {"$group": {"_id": "$result.risk_level", "count": {"$sum": 1}}},
        ]
        try:
            rows = list(self._collection.aggregate(pipeline))
            levels = list(self._collection.aggregate(by_level_pipeline))
        except PyMongoError as exc:
            logger.error("MongoDB overview aggregate failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc

        by_risk = {name: 0 for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        for row in levels:
            if row["_id"] in by_risk:
                by_risk[row["_id"]] = int(row["count"])

        if not rows:
            return {
                "total_transactions": 0,
                "suspicious_count": 0,
                "normal_count": 0,
                "suspicious_rate": 0.0,
                "avg_risk_score": None,
                "avg_amount": None,
                "sum_amount": 0.0,
                "max_risk_score": None,
                "by_risk_level": by_risk,
                "window": _window_payload(window),
                "data_from": None,
                "data_to": None,
            }

        row = rows[0]
        total = int(row["total"])
        suspicious = int(row["suspicious"])
        return {
            "total_transactions": total,
            "suspicious_count": suspicious,
            "normal_count": int(row["normal"]),
            "suspicious_rate": (suspicious / total) if total else 0.0,
            "avg_risk_score": _round_or_none(row.get("avg_risk_score"), 4),
            "avg_amount": _round_or_none(row.get("avg_amount"), 4),
            "sum_amount": float(row.get("sum_amount") or 0.0),
            "max_risk_score": _round_or_none(row.get("max_risk_score"), 4),
            "by_risk_level": by_risk,
            "window": _window_payload(window),
            "data_from": _iso(row.get("min_created_at")),
            "data_to": _iso(row.get("max_created_at")),
        }

    def stats_timeseries(self, window: StatsWindow, bucket: TimeBucket) -> list[dict[str, Any]]:
        filt = window.mongo_filter()
        unit = "hour" if bucket == "hour" else "day"
        pipeline = [
            {"$match": filt} if filt else {"$match": {}},
            {
                "$group": {
                    "_id": {"$dateTrunc": {"date": "$created_at", "unit": unit, "timezone": "UTC"}},
                    "total": {"$sum": 1},
                    "suspicious": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "SUSPICIOUS"]}, 1, 0]}},
                    "normal": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "NORMAL"]}, 1, 0]}},
                    "avg_risk_score": {"$avg": "$result.risk_score"},
                }
            },
            {"$sort": {"_id": 1}},
            {"$limit": 500},
        ]
        try:
            rows = list(self._collection.aggregate(pipeline))
        except PyMongoError as exc:
            logger.error("MongoDB timeseries aggregate failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc
        return [
            {
                "bucket_start": _iso(row["_id"]),
                "total": int(row["total"]),
                "suspicious": int(row["suspicious"]),
                "normal": int(row["normal"]),
                "avg_risk_score": _round_or_none(row.get("avg_risk_score"), 4),
            }
            for row in rows
            if row.get("_id") is not None
        ]

    def stats_risk(self, window: StatsWindow) -> dict[str, Any]:
        filt = window.mongo_filter()
        match = {"$match": filt} if filt else {"$match": {}}
        try:
            scores: list[float] = []
            for doc in self._collection.find(filt, {"result.risk_score": 1, "_id": 0}).limit(50_000):
                value = (doc.get("result") or {}).get("risk_score")
                if value is not None:
                    scores.append(float(value))

            by_level = list(
                self._collection.aggregate(
                    [match, {"$group": {"_id": "$result.risk_level", "count": {"$sum": 1}, "avg_amount": {"$avg": "$transaction.Amount"}, "avg_risk_score": {"$avg": "$result.risk_score"}}}]
                )
            )
            by_prediction = list(
                self._collection.aggregate([match, {"$group": {"_id": "$result.prediction", "count": {"$sum": 1}}}])
            )
            scatter_cursor = (
                self._collection.find(filt, {"_id": 0, "transaction.Amount": 1, "result.risk_score": 1, "result.prediction": 1, "transaction_id": 1})
                .sort([("created_at", -1)])
                .limit(MAX_SCATTER_POINTS)
            )
            scatter = [
                {
                    "transaction_id": d.get("transaction_id"),
                    "amount": float((d.get("transaction") or {}).get("Amount") or 0.0),
                    "risk_score": float((d.get("result") or {}).get("risk_score") or 0.0),
                    "prediction": (d.get("result") or {}).get("prediction"),
                }
                for d in scatter_cursor
            ]
        except PyMongoError as exc:
            logger.error("MongoDB risk aggregate failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc

        histogram = _histogram(scores, HISTOGRAM_BINS)
        level_map = {name: {"count": 0, "avg_amount": None, "avg_risk_score": None} for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        for row in by_level:
            if row["_id"] in level_map:
                level_map[row["_id"]] = {
                    "count": int(row["count"]),
                    "avg_amount": _round_or_none(row.get("avg_amount"), 4),
                    "avg_risk_score": _round_or_none(row.get("avg_risk_score"), 4),
                }
        pred_map = {"NORMAL": 0, "SUSPICIOUS": 0}
        for row in by_prediction:
            if row["_id"] in pred_map:
                pred_map[row["_id"]] = int(row["count"])

        return {
            "histogram": histogram,
            "amount_vs_risk": scatter,
            "by_risk_level": level_map,
            "by_prediction": pred_map,
            "window": _window_payload(window),
            "sample_size": len(scores),
            "scatter_size": len(scatter),
        }

    def submit_review(
        self,
        transaction_id: str,
        *,
        status: str,
        comment: str | None,
        reviewer_id: str,
        expected_version: int,
    ) -> dict[str, Any]:
        """Atomically apply a human decision (optimistic lock on ``review.version``)."""
        try:
            raw = self._collection.find_one({"transaction_id": transaction_id})
        except PyMongoError as exc:
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc
        if raw is None:
            raise TransactionNotFoundError(transaction_id)

        # Materialize a legacy review view so validation runs on a complete structure.
        working = dict(raw)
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

        # Optimistic lock: match the version the client read (legacy docs: review absent ⇒ version 1).
        if "review" in raw:
            filt: dict[str, Any] = {"transaction_id": transaction_id, "review.version": expected_version}
        else:
            if expected_version != 1:
                raise ReviewConflictError(
                    f"Version conflict: expected {expected_version}, current is 1. Reload and retry.",
                    transaction_id=transaction_id,
                )
            filt = {"transaction_id": transaction_id, "review": {"$exists": False}}

        payload = {"review": updated["review"], "review_history": updated["review_history"]}
        try:
            saved = self._collection.find_one_and_update(
                filt,
                {"$set": payload},
                return_document=ReturnDocument.AFTER,
            )
        except PyMongoError as exc:
            logger.error("MongoDB review update failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("the review could not be stored") from exc
        if saved is None:
            raise ReviewConflictError(
                "Version conflict or the transaction was modified concurrently. Reload and retry.",
                transaction_id=transaction_id,
            )
        return public_document(saved, include_features=True)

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
        """Flatten ``review_history`` entries across transactions (newest first)."""
        match: dict[str, Any] = {"review_history.0": {"$exists": True}}
        pipeline: list[dict[str, Any]] = [
            {"$match": match},
            {"$project": {"transaction_id": 1, "amount": "$transaction.Amount", "review_history": 1, "result": 1}},
            {"$unwind": "$review_history"},
        ]
        entry_match: dict[str, Any] = {}
        if reviewer_id:
            entry_match["review_history.reviewer_id"] = reviewer_id
        if to_status:
            entry_match["review_history.to_status"] = to_status
        if from_utc is not None or to_utc is not None:
            at: dict[str, Any] = {}
            if from_utc is not None:
                at["$gte"] = ensure_utc(from_utc)
            if to_utc is not None:
                at["$lte"] = ensure_utc(to_utc)
            entry_match["review_history.at"] = at
        if entry_match:
            pipeline.append({"$match": entry_match})
        pipeline.extend(
            [
                {"$sort": {"review_history.at": -1}},
                {
                    "$facet": {
                        "total": [{"$count": "n"}],
                        "items": [
                            {"$skip": offset},
                            {"$limit": limit},
                            {
                                "$project": {
                                    "_id": 0,
                                    "transaction_id": 1,
                                    "amount": 1,
                                    "prediction": "$result.prediction",
                                    "risk_level": "$result.risk_level",
                                    "risk_score": "$result.risk_score",
                                    "from_status": "$review_history.from_status",
                                    "to_status": "$review_history.to_status",
                                    "comment": "$review_history.comment",
                                    "reviewer_id": "$review_history.reviewer_id",
                                    "at": "$review_history.at",
                                    "version": "$review_history.version",
                                }
                            },
                        ],
                    }
                },
            ]
        )
        try:
            rows = list(self._collection.aggregate(pipeline))
        except PyMongoError as exc:
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc
        facet = rows[0] if rows else {"total": [], "items": []}
        total = int(facet["total"][0]["n"]) if facet.get("total") else 0
        items = []
        for item in facet.get("items") or []:
            item["at"] = _iso(item.get("at"))
            items.append(item)
        return items, total

    def stats_operational(self, window: StatsWindow | None = None) -> dict[str, Any]:
        """Live API transactions only (never the ULB historical dataset)."""
        window = window or StatsWindow()
        filt = window.mongo_filter()
        match = {"$match": filt} if filt else {"$match": {}}
        pipeline = [
            match,
            {
                "$group": {
                    "_id": None,
                    "total_received": {"$sum": 1},
                    "pending_review": {"$sum": {"$cond": [{"$eq": ["$review.status", "PENDING_REVIEW"]}, 1, 0]}},
                    "confirmed_fraud": {"$sum": {"$cond": [{"$eq": ["$review.status", "CONFIRMED_FRAUD"]}, 1, 0]}},
                    "false_positive": {"$sum": {"$cond": [{"$eq": ["$review.status", "FALSE_POSITIVE"]}, 1, 0]}},
                    "not_required": {"$sum": {"$cond": [{"$eq": ["$review.status", "NOT_REQUIRED"]}, 1, 0]}},
                    "suspicious_analysis": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "SUSPICIOUS"]}, 1, 0]}},
                    "normal_analysis": {"$sum": {"$cond": [{"$eq": ["$result.prediction", "NORMAL"]}, 1, 0]}},
                }
            },
        ]
        by_level_pipeline = [match, {"$group": {"_id": "$result.risk_level", "count": {"$sum": 1}}}]
        try:
            rows = list(self._collection.aggregate(pipeline))
            levels = list(self._collection.aggregate(by_level_pipeline))
            # Legacy docs without review.status: count via application of default rules is expensive;
            # treat missing review as absent from status buckets (retro-compat list still works).
            legacy = self._collection.count_documents({**filt, "review": {"$exists": False}}) if not filt else self._collection.count_documents({"review": {"$exists": False}, **filt})
        except PyMongoError as exc:
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc

        by_risk = {name: 0 for name in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}
        for row in levels:
            if row["_id"] in by_risk:
                by_risk[row["_id"]] = int(row["count"])

        if not rows:
            return {
                "total_received": 0,
                "pending_review": 0,
                "confirmed_fraud": 0,
                "false_positive": 0,
                "not_required": 0,
                "legacy_without_review": 0,
                "suspicious_analysis": 0,
                "normal_analysis": 0,
                "by_risk_level": by_risk,
                "window": _window_payload(window),
                "source": "api_transactions",
            }
        row = rows[0]
        return {
            "total_received": int(row["total_received"]),
            "pending_review": int(row["pending_review"]),
            "confirmed_fraud": int(row["confirmed_fraud"]),
            "false_positive": int(row["false_positive"]),
            "not_required": int(row["not_required"]),
            "legacy_without_review": int(legacy),
            "suspicious_analysis": int(row["suspicious_analysis"]),
            "normal_analysis": int(row["normal_analysis"]),
            "by_risk_level": by_risk,
            "window": _window_payload(window),
            "source": "api_transactions",
        }

    def close(self) -> None:
        self._client.close()


def _window_payload(window: StatsWindow) -> dict[str, str | None]:
    return {"from": _iso(window.from_utc), "to": _iso(window.to_utc)}


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat(timespec="seconds")
    return str(value)


def _round_or_none(value: Any, digits: int) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def _histogram(scores: list[float], bins: int) -> list[dict[str, float | int]]:
    if not scores:
        return [{"bin_start": i * (100 / bins), "bin_end": (i + 1) * (100 / bins), "count": 0} for i in range(bins)]
    width = 100.0 / bins
    counts = [0] * bins
    for score in scores:
        clipped = min(max(float(score), 0.0), 100.0)
        idx = min(int(clipped / width), bins - 1) if clipped < 100 else bins - 1
        counts[idx] += 1
    return [{"bin_start": round(i * width, 4), "bin_end": round((i + 1) * width, 4), "count": counts[i]} for i in range(bins)]
