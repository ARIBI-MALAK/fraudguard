"""Tests des routes de l'énoncé : /transactions/score, /transactions/batch et /alerts."""

from __future__ import annotations

from api.routes.scoring import MAX_BATCH_SIZE
from database.mongo import RepositoryUnavailableError
from tests.test_api import client, payload, pipeline, repo  # noqa: F401 (fixtures pytest)

RESULT_KEYS = ("prediction", "risk_score", "risk_level", "review_status")


def batch(client, *transactions):
    return client.post("/transactions/batch", json={"transactions": list(transactions)})


def test_score_gives_the_same_result_as_predict(client):
    a = client.post("/predict", json=payload(80.0, transaction_id="a")).json()
    r = client.post("/transactions/score", json=payload(80.0, transaction_id="b"))
    assert r.status_code == 200
    assert {k: r.json()[k] for k in RESULT_KEYS} == {k: a[k] for k in RESULT_KEYS}
    assert client.get("/transactions/b").status_code == 200


def test_score_rejects_duplicates_and_invalid_bodies(client):
    client.post("/transactions/score", json=payload(transaction_id="a"))
    assert client.post("/transactions/score", json=payload(transaction_id="a")).status_code == 409
    assert client.post("/transactions/score", json={"Amount": 1.0}).status_code == 422


def test_batch_scores_and_stores_every_transaction_in_order(client, repo):
    r = batch(client, payload(1.0, transaction_id="low"), payload(95.0, transaction_id="high"), payload(2.0))
    assert r.status_code == 200
    body = r.json()
    assert (body["total"], body["stored"], body["suspicious"], body["normal"]) == (3, 3, 1, 2)
    assert [i["index"] for i in body["items"]] == [0, 1, 2]
    assert [i["prediction"] for i in body["items"]] == ["NORMAL", "SUSPICIOUS", "NORMAL"]
    assert body["items"][2]["transaction_id"]
    assert len(repo.documents) == 3


def test_batch_reports_duplicates_without_blocking_the_others(client, repo):
    client.post("/predict", json=payload(transaction_id="old"))
    body = batch(client, *(payload(transaction_id=i) for i in ("old", "new", "new"))).json()
    assert [i["status"] for i in body["items"]] == ["duplicate", "stored", "duplicate"]
    assert body["items"][0]["prediction"] is None
    assert len(repo.documents) == 2


def test_batch_with_one_invalid_transaction_stores_nothing(client, repo):
    assert batch(client, payload(), {"Amount": 1.0}).status_code == 422
    assert repo.documents == []


def test_batch_size_limits(client, repo):
    assert batch(client).status_code == 422
    assert batch(client, *[payload()] * (MAX_BATCH_SIZE + 1)).status_code == 422
    assert repo.documents == []


def test_batch_503_when_mongodb_is_down(client, repo):
    repo.available = False
    assert batch(client, payload()).status_code == 503


def test_batch_when_mongodb_goes_down_midway(client, repo, monkeypatch):
    insert = repo.insert
    calls = []

    def flaky(document):
        calls.append(document)
        if len(calls) >= 2:
            raise RepositoryUnavailableError("down")
        insert(document)

    monkeypatch.setattr(repo, "insert", flaky)
    body = batch(client, payload(), payload(), payload()).json()
    assert [i["status"] for i in body["items"]] == ["stored", "not_stored", "not_stored"]
    assert body["items"][1]["risk_score"] is None
    assert len(calls) == 2


def test_alerts_contains_only_suspicious_transactions(client):
    batch(client, payload(1.0, transaction_id="low"), payload(40.0, transaction_id="mid"), payload(99.0, transaction_id="top"))
    body = client.get("/alerts", params={"sort": "risk_score_desc"}).json()
    assert body["total"] == 2
    assert [i["transaction_id"] for i in body["items"]] == ["top", "mid"]
    assert client.get("/alerts", params={"limit": 1}).json()["total"] == 2


def test_alerts_filter_by_review_status(client):
    batch(client, payload(98.0, transaction_id="a"), payload(99.0, transaction_id="b"))
    r = client.post(
        "/transactions/a/review",
        json={"status": "CONFIRMED_FRAUD", "comment": "montant inhabituel", "expected_version": 1},
    )
    assert r.status_code == 200
    pending = client.get("/alerts", params={"review_status": "PENDING_REVIEW"}).json()
    assert [i["transaction_id"] for i in pending["items"]] == ["b"]
    assert client.get("/alerts").json()["total"] == 2


def test_alerts_errors(client, repo):
    assert client.get("/alerts", params={"risk_level": "UNKNOWN"}).status_code == 422
    repo.available = False
    assert client.get("/alerts").status_code == 503
