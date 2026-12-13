# FraudGuard API (Phases 5–B)

FastAPI service for FraudGuard: score transactions, store them in MongoDB
(`fraud_detection_db.transactions`), expose operational and historical statistics, and
support **human review** of alerts.

* The detection engine is loaded **once at startup**. It is never retrained or modified here.
* `risk_score` is a 0–100 triage score — **not a probability of fraud**.
* `SUSPICIOUS` means elevated risk estimated by the detection engine; it is **not** confirmed fraud.
* Public JSON responses **never** expose algorithm name, version, MLflow ids, `model_score` or `score_type`.
* A successful `/predict` means the result **is stored**; if MongoDB cannot store it, the API returns `503` and announces no prediction.

## Prerequisites

1. Dependencies from `requirements.txt`.
2. Trained artefacts in `models/` (used only by the engine at startup).
3. MongoDB at `MONGODB_URI` (default `mongodb://localhost:27017`).
4. Historical aggregates file (for `/stats/historical`):

```powershell
python scripts/build_historical_aggregates.py
# regenerate after replacing the CSV:
python scripts/build_historical_aggregates.py --force
```

This script **reads** `data/raw/creditcard.csv` and writes `data/processed/historical_aggregates.json`.
It never modifies the CSV.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB URI (keep secrets in `.env`, never commit) |
| `MONGODB_DB_NAME` | `fraud_detection_db` | Only database used by the API |
| `MONGODB_COLLECTION` | `transactions` | Collection for live transactions |
| `MONGODB_TIMEOUT_MS` | `3000` | Timeout before 503 |
| `MODEL_DIR` | `models` | Engine artefacts directory |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Used by the Streamlit client |

## Run

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Swagger: <http://127.0.0.1:8000/docs>

## Tests

```powershell
python -m pytest tests/test_api.py tests/test_api_reads.py tests/test_reviews.py tests/test_dashboard_client.py
python -m pytest tests/test_mongo_integration.py
python -m pytest
```

Integration tests use **only** `fraud_detection_db_test`.

---

## `GET /health`

`200` only if the detection engine **and** the database are up; otherwise `503`.

```json
{
  "status": "ok",
  "api": {"status": "up", "detail": {"service": "fraudguard-api"}},
  "detection_engine": {"status": "up", "detail": {"ready": true}},
  "database": {"status": "up", "detail": {"ready": true}},
  "timestamp": "2026-12-11T19:00:00+00:00"
}
```

No algorithm name or version is returned.

## `POST /predict`

Body: `V1`…`V28`, `Amount` (required), optional `transaction_id`, optional ignored `Time`.
`Class` and unknown fields → `422`.

Initial human-review status:

* `PENDING_REVIEW` if `prediction == SUSPICIOUS` **or** `risk_level` ∈ {`HIGH`, `CRITICAL`}
* otherwise `NOT_REQUIRED`

```json
{
  "transaction_id": "tx-0001",
  "prediction": "NORMAL",
  "fraud_prediction": false,
  "risk_score": 1.9,
  "risk_level": "LOW",
  "scored_at": "2026-12-11T19:00:00+00:00",
  "review_status": "NOT_REQUIRED",
  "stored": true,
  "note": "risk_score is a monotone rescaling ..."
}
```

### PowerShell example

```powershell
$body = @{
  transaction_id = "demo-ps-001"
  V1 = -1.35; V2 = 0.45; V3 = 1.20; V4 = -0.85; V5 = 0.32
  V6 = -0.21; V7 = 0.15; V8 = -0.12; V9 = 0.54; V10 = -0.42
  V11 = 0.18; V12 = -0.65; V13 = 0.22; V14 = -0.91; V15 = 0.31
  V16 = -0.17; V17 = 0.28; V18 = -0.33; V19 = 0.41; V20 = -0.14
  V21 = 0.26; V22 = -0.19; V23 = 0.12; V24 = -0.08; V25 = 0.17
  V26 = -0.11; V27 = 0.09; V28 = -0.05
  Amount = 150.00
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

A synthetic example that scores `SUSPICIOUS` is **not** a confirmed fraud until a human decides so.

---

## Transactions

### `GET /transactions`

Pagination (`limit` ≤ 100, `offset`), filters: `prediction`, `risk_level`, `review_status`,
`min_risk_score`, `max_risk_score`, `min_amount`, `max_amount`, `from`, `to`, `q`, `sort`.

List items include `result` (public fields only) and `review` (no engine metadata, history omitted for brevity).

### `GET /transactions/{transaction_id}`

Full detail: features, public analysis result, `review`, `review_history`.

Legacy documents without `review` remain readable: status is derived (`PENDING_REVIEW` / `NOT_REQUIRED`) with `version = 1`.

---

## Human review

### `GET /reviews/pending`

Queue of `PENDING_REVIEW` transactions (paginated, newest first).

### `POST /transactions/{transaction_id}/review`

```json
{
  "status": "CONFIRMED_FRAUD",
  "comment": "Transaction examinée et fraude confirmée.",
  "reviewer_id": "demo-analyst",
  "expected_version": 1
}
```

Rules:

| Rule | Behaviour |
|---|---|
| Allowed statuses | `CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `PENDING_REVIEW` |
| Comment | Required (≥ 5 chars) for final decisions |
| `reviewer_id` | Optional; default `demo-analyst` (demo identity, not real auth) |
| `expected_version` | Required; mismatch → **409** `review_conflict` |
| Final decision | Cannot be overwritten → **409** |
| `NOT_REQUIRED` | Cannot enter the review workflow → **422** |
| History | Append-only; automatic `result.*` never overwritten |

```powershell
# After /predict returned review_status=PENDING_REVIEW and you read expected_version from GET detail:
$review = @{
  status = "FALSE_POSITIVE"
  comment = "Comportement client habituel apres verification."
  reviewer_id = "demo-analyst"
  expected_version = 1
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/transactions/demo-ps-001/review" -Method Post -ContentType "application/json" -Body $review
```

### `GET /reviews/history`

Flattened decision history with filters `reviewer_id`, `to_status`, `from`, `to`, pagination.

---

## Statistics

### Live (API transactions only)

* `GET /stats/overview`
* `GET /stats/timeseries?bucket=hour|day`
* `GET /stats/risk`
* `GET /stats/operational` — pending / confirmed fraud / false positive / not_required / risk levels

These **never** include the 284 807 historical ULB rows.

### Historical (ULB dataset)

`GET /stats/historical` reads `data/processed/historical_aggregates.json` (no recompute per request).
It may verify the CSV SHA-256 for integrity without modifying the file.

* `404` if the aggregates file is missing.
* `409` if the file is stale vs the current CSV (regenerate with `--force`).

`Class` in the historical file is a **dataset label**, not a human decision and not an engine input.

---

## Errors

Uniform shape: `{"error": {"code", "message", "details?"}, "request_id"}`.

| HTTP | code | When |
|---|---|---|
| 409 | `duplicate_transaction` | Same `transaction_id` on `/predict` |
| 409 | `review_conflict` | Version mismatch or final decision already set |
| 409 | `historical_aggregates_stale` | Aggregates SHA mismatch |
| 404 | `transaction_not_found` | Unknown id |
| 404 | `historical_aggregates_missing` | Aggregates file absent |
| 422 | `validation_error` | Invalid body / transition / filters |
| 503 | `database_unavailable` | MongoDB down |
| 503 | `detection_engine_unavailable` | Engine not loaded |

---

## MongoDB document (internal)

```json
{
  "transaction_id": "...",
  "request_id": "...",
  "created_at": "...",
  "source": "api",
  "transaction": {"V1": 0.0, "Amount": 12.5},
  "result": {
    "prediction": "SUSPICIOUS",
    "fraud_prediction": true,
    "risk_score": 70.0,
    "risk_level": "HIGH",
    "model_score": 0.5,
    "score_type": "...",
    "decision_threshold": 0.285,
    "scored_at": "..."
  },
  "model": {"name": "...", "version": "..."},
  "review": {
    "status": "PENDING_REVIEW",
    "comment": null,
    "reviewer_id": null,
    "reviewed_at": null,
    "updated_at": "...",
    "version": 1
  },
  "review_history": []
}
```

`model` and technical `result` fields stay in Mongo for traceability; they are stripped from all public responses.

Indexes: unique `transaction_id`, `created_at`, `result.risk_level`, `result.prediction+created_at`,
`review.status+created_at`, `review.updated_at`.

Writes: insert (predict) and atomic `find_one_and_update` (review). No deletes, no silent overwrites of history.

---

## External business fraud engine (D5.4)

Separate detection path for kartik2112-style **raw business transactions** — not the ULB PCA schema.

* `GET /external-fraud/health` — external engine status only (independent from `GET /health`).
* `POST /external-fraud/predict` — scores one transaction; **nothing is written to MongoDB**.

Full contract, examples and HTTP codes: [EXTERNAL_FRAUD_API.md](EXTERNAL_FRAUD_API.md).

Batch scoring on **imported** CSVs (Dataset Analyzer): [EXTERNAL_BATCH_PREDICTION.md](EXTERNAL_BATCH_PREDICTION.md).

Analytics of completed batches (no re-scoring): [EXTERNAL_RESULTS_ANALYTICS.md](EXTERNAL_RESULTS_ANALYTICS.md).

Ground-truth evaluation of stored predictions: [EXTERNAL_MODEL_EVALUATION.md](EXTERNAL_MODEL_EVALUATION.md).
