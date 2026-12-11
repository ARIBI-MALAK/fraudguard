"""In-memory stand-in for the MongoDB repository (tests only - nothing here touches a database)."""

from __future__ import annotations

import copy
import threading
from typing import Any, Mapping

from database.mongo import DuplicateTransactionError, RepositoryUnavailableError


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
                raise RepositoryUnavailableError("down")
            if any(d["transaction_id"] == document["transaction_id"] for d in self.documents):
                raise DuplicateTransactionError(str(document["transaction_id"]))
            self.documents.append(copy.deepcopy(dict(document)))

    def close(self) -> None:
        self.closed = True
