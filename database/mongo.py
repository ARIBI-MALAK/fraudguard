"""MongoDB persistence for scored transactions (synchronous PyMongo).

Scope and safety
    * The repository works ONLY inside the one database it is given (``fraud_detection_db``
      by default) and only inside one collection (``transactions``). It never lists, reads
      or modifies any other database. MongoDB's own system databases are refused outright.
    * It never deletes or updates anything: documents are only inserted.
    * A write is acknowledged by the server before ``insert`` returns, so callers can tell
      the user "stored" only when it really is.

Duplicates are detected by the database itself (unique index on ``transaction_id``), which
is race-free, instead of a "check then insert" that two concurrent requests could both pass.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Mapping, Protocol

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

logger = logging.getLogger("fraud_api.mongo")

#: MongoDB's internal databases: this application must never use them.
SYSTEM_DATABASES = frozenset({"admin", "local", "config"})


class RepositoryError(Exception):
    """Base class of persistence errors."""


class DuplicateTransactionError(RepositoryError):
    """A transaction with this ``transaction_id`` is already stored."""

    def __init__(self, transaction_id: str) -> None:
        super().__init__(f"transaction_id '{transaction_id}' already exists")
        self.transaction_id = transaction_id


class RepositoryUnavailableError(RepositoryError):
    """The database cannot be reached or the write was not acknowledged."""


class TransactionRepository(Protocol):
    """What the API needs from a store. Implemented by MongoDB and by the in-memory test fake."""

    database_name: str

    def ping(self) -> None:
        """Return normally if the store is reachable, else raise ``RepositoryUnavailableError``."""

    def insert(self, document: Mapping[str, Any]) -> None:
        """Store one document. Raises ``DuplicateTransactionError`` / ``RepositoryUnavailableError``."""

    def close(self) -> None:
        """Release resources."""


class MongoTransactionRepository:
    """Stores one document per scored transaction in ``<database>.<collection>``."""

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
        # Connection is lazy: building the client never blocks and never fails if MongoDB is down.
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

    # --- health -----------------------------------------------------------------------

    def ping(self) -> None:
        try:
            self._db.command("ping")  # server round-trip; reads and writes no data
        except PyMongoError as exc:
            logger.warning("MongoDB ping failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("MongoDB is not reachable") from exc

    # --- writes -----------------------------------------------------------------------

    def ensure_indexes(self) -> None:
        """Create the indexes once (idempotent). The unique one is what rejects duplicates."""
        if self._indexes_ready:
            return
        with self._lock:
            if self._indexes_ready:
                return
            try:
                self._collection.create_index([("transaction_id", ASCENDING)], unique=True, name="uniq_transaction_id")
                self._collection.create_index([("created_at", DESCENDING)], name="created_at_desc")
                self._collection.create_index([("result.risk_level", ASCENDING)], name="risk_level")
            except PyMongoError as exc:
                logger.error("Could not create MongoDB indexes: %s", type(exc).__name__)
                raise RepositoryUnavailableError("MongoDB indexes could not be created") from exc
            self._indexes_ready = True

    def insert(self, document: Mapping[str, Any]) -> None:
        self.ensure_indexes()
        try:
            self._collection.insert_one(dict(document))  # copy: PyMongo adds "_id" to the dict it receives
        except DuplicateKeyError as exc:  # must come before PyMongoError (it is a subclass)
            raise DuplicateTransactionError(str(document.get("transaction_id"))) from exc
        except PyMongoError as exc:
            logger.error("MongoDB insert failed: %s", type(exc).__name__)
            raise RepositoryUnavailableError("the transaction could not be stored") from exc

    def close(self) -> None:
        self._client.close()
