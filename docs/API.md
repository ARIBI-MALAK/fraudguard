# Fraud Detection API (Phases 5–6)

FastAPI service that scores one card transaction with the final model
(`models/fraud_model.joblib`, XGBoost v1) and stores every transaction and its result in
MongoDB (`fraud_detection_db.transactions`). Phase 6 adds read-only history and statistics
endpoints for the Streamlit dashboard.

* The model is loaded **once at startup**. It is never retrained or modified.
* `risk_score` is a 0-100 rescaling of the model score for triage - **not a probability of fraud**.
* `SUSPICIOUS` means the model estimates elevated risk; it is not confirmed fraud.
* A successful `/predict` answer means the result **is stored**: if MongoDB cannot store it, the API
  answers `503` and announces no prediction.

## Prerequisites

1. Python environment with `requirements.txt` installed (FastAPI, Uvicorn, PyMongo are already listed).
2. The trained model in `models/` (`fraud_model.joblib` + `model_metadata.json`).
3. MongoDB reachable at `MONGODB_URI` (default `mongodb://localhost:27017`). The database
   `fraud_detection_db` and its collection are created automatically on the first stored transaction.

## Configuration (environment variables or `.env`, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB server (may contain credentials: keep it in `.env`, never commit it) |
| `MONGODB_DB_NAME` | `fraud_detection_db` | The only database the API uses |
| `MONGODB_COLLECTION` | `transactions` | Collection that receives the documents |
| `MONGODB_TIMEOUT_MS` | `3000` | How long to wait for MongoDB before answering 503 |
| `MODEL_DIR` | `models` | Folder with the model and its metadata |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Base URL used by the Streamlit dashboard client |

The API never reads `data/raw/creditcard.csv`.

## Run

```powershell
# from the project root
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive documentation (Swagger UI): <http://127.0.0.1:8000/docs> - OpenAPI: `/openapi.json`.

## Tests

```powershell
python -m pytest tests/test_api.py tests/test_api_reads.py tests/test_dashboard_client.py
python -m pytest tests/test_mongo_integration.py   # needs MongoDB; uses ONLY fraud_detection_db_test
python -m pytest                                   # everything
```

## `GET /health`

`200` only if the model is loaded **and** MongoDB answers a ping; otherwise `503` with the same body.

```powershell
curl.exe -i http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "model": {"status": "up", "detail": {"name": "XGBoost", "version": "v1"}},
  "mongodb": {"status": "up", "detail": {"database": "fraud_detection_db"}},
  "timestamp": "2026-12-11T18:40:00+00:00"
}
```

## `POST /predict`

Body (JSON): the 29 model features `V1` ... `V28` and `Amount` (all required, finite numbers; `Amount >= 0`;
|value| <= 1e9), plus optional:

| Field | Behaviour |
|---|---|
| `transaction_id` | Optional, 1-64 chars `A-Z a-z 0-9 . _ : -`. Must be unique. Generated (UUID hex) if omitted. |
| `Time` | Accepted and **ignored completely** (not used, not stored). |
| `Class` or any other field | **Rejected** (422). |

Numbers must be JSON numbers: strings (`"1.5"`), booleans, `null`, `NaN` and `Infinity` are rejected.

```powershell
# PowerShell: build a body with V1..V28 = 0 and Amount = 12.5
$body = @{ transaction_id = "tx-0001"; Amount = 12.5 }
1..28 | ForEach-Object { $body["V$_"] = 0.0 }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body ($body | ConvertTo-Json)
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @transaction.json
```

Response `200`:

```json
{
  "transaction_id": "tx-0001",
  "prediction": "NORMAL",
  "fraud_prediction": false,
  "risk_score": 1.9,
  "risk_level": "LOW",
  "model_name": "XGBoost",
  "model_version": "v1",
  "decision_threshold": 0.2849845588207245,
  "model_score": 2.86e-05,
  "score_type": "classifier_output_uncalibrated",
  "scored_at": "2026-12-11T18:40:00+00:00",
  "stored": true,
  "note": "risk_score is a monotone rescaling of the model score for triage; it is not the probability of fraud."
}
```

`prediction` is `SUSPICIOUS` exactly when `model_score >= decision_threshold` (equivalently `risk_score >= 50`).
`risk_level` is `LOW` (<25), `MEDIUM` (<50), `HIGH` (<75) or `CRITICAL`.

### Errors

Every error has the same shape and never echoes submitted values or internal details:

```json
{"error": {"code": "validation_error", "message": "The request body is invalid.",
           "details": [{"field": "Class", "message": "Extra inputs are not permitted", "type": "extra_forbidden"}]},
 "request_id": "9f2c..."}
```

| HTTP | `error.code` | When |
|---|---|---|
| 409 | `duplicate_transaction` | `transaction_id` already stored. Nothing is written; the first record is kept. |
| 422 | `validation_error` | Missing / unknown / non-numeric / out-of-range field, invalid `transaction_id`, invalid JSON. |
| 503 | `database_unavailable` | MongoDB unreachable or the write not acknowledged. The prediction is **not** recorded or announced. |
| 503 | `model_unavailable` | The model could not be loaded at startup (see `/health`). |
| 500 | `internal_error` | Unexpected error (details only in the server log). |
| 404 | `transaction_not_found` | Unknown `transaction_id` on `GET /transactions/{id}`. |
| 404 / 405 | `not_found` / `method_not_allowed` | Unknown route / wrong method. |

Each response has an `X-Request-ID` header; the same id is stored in the MongoDB document (`request_id`).

## Read endpoints (Phase 6)

All dates are UTC. Reads never modify documents. Maximum page size: **100**.

### `GET /transactions`

Paginated history. Query parameters:

| Param | Default | Notes |
|---|---|---|
| `limit` | 25 | 1–100 |
| `offset` | 0 | ≥ 0 |
| `sort` | `created_at_desc` | also `created_at_asc`, `risk_score_*`, `amount_*` |
| `prediction` | — | `NORMAL` or `SUSPICIOUS` |
| `risk_level` | — | `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` |
| `min_risk_score` / `max_risk_score` | — | 0–100 |
| `min_amount` / `max_amount` | — | ≥ 0 |
| `from` / `to` | — | ISO-8601 UTC bounds on `created_at` |
| `q` | — | substring match on `transaction_id` |

Response: `{ items, total, limit, offset }` — list items omit the raw feature vector (only `amount`).

### `GET /transactions/{transaction_id}`

Full document including `transaction` (V1–V28, Amount). `404` if unknown.

### `GET /stats/overview`

KPIs: totals, suspicious rate, averages, counts by `risk_level`. Optional `from` / `to`.

### `GET /stats/timeseries`

Buckets `hour` or `day` (default window: last 7 days if `from`/`to` omitted). Points: `bucket_start`, `total`, `suspicious`, `normal`, `avg_risk_score`.

### `GET /stats/risk`

Histogram of `risk_score` (20 bins), `amount_vs_risk` scatter (max 500 points), averages by risk level and prediction counts.

## Stored document (`fraud_detection_db.transactions`)

```json
{
  "transaction_id": "tx-0001",
  "request_id": "9f2c...",
  "created_at": "2026-12-11T18:40:00Z",
  "transaction": {"V1": 0.0, "...": 0.0, "V28": 0.0, "Amount": 12.5},
  "result": {"prediction": "NORMAL", "fraud_prediction": false, "risk_score": 1.9, "risk_level": "LOW",
             "model_score": 2.86e-05, "score_type": "classifier_output_uncalibrated",
             "decision_threshold": 0.2849845588207245, "scored_at": "2026-12-11T18:40:00+00:00"},
  "model": {"name": "XGBoost", "version": "v1"}
}
```

Indexes (created automatically): unique `transaction_id` (this is what makes duplicate detection race-free),
`created_at` (descending), `result.risk_level`, and `(result.prediction, created_at)`.

**Writes:** the API only **inserts**. It never updates or deletes documents, never drops anything, and refuses
MongoDB's system databases (`admin`, `local`, `config`). **Reads:** filtered finds and aggregations for the dashboard.
