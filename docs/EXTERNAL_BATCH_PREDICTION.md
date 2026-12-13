# External batch prediction (D5.5 / D5.5.1)

Batch scoring applies the **external business fraud engine** (D5.2 `XGB_FULL`, D5.1.1 preprocessor) to **user-uploaded CSVs** stored under `data/processed/imports/{dataset_id}/`. It does **not** train models, touch MongoDB, or use the ULB `creditcard.csv` pipeline.

Training sources `fraudTrain.csv` / `fraudTest.csv` are **not** valid upload targets for this workflow.

## User workflow (Dataset Analyzer)

1. Import a CSV on **Dataset Analyzer**.
2. Profiling (D2) and **ULB validation (D3)** remain available as **separate** reports.
3. Open **Prédiction externe** to see **external engine compatibility** (13-field contract, full-file scan).
4. If at least one row is valid, click **Lancer la prédiction** (never auto-started after upload).
5. Review counts, skip reasons, paginated **valid-row** results, and export `predictions.csv`.

`FRAUD` / `NON_FRAUD` are **model predictions**, not human-confirmed fraud.

### ULB D3 vs External (independent)

| Report | Contract | Controls External scoring? |
|--------|----------|----------------------------|
| Validation ULB (D3) | `Time`, `V1`–`V28`, `Amount` | **Never** |
| Compatibilité External | 13 raw business fields | **Yes** |

A D3 failure does **not** block External scoring. A D3 success never authorises External scoring by itself.

## Compatibility contract

Exact column names (no automatic rename):

| Column | Requirement |
|--------|-------------|
| `trans_date_trans_time` | Parseable timestamp |
| `amt` | Numeric, ≥ 0 |
| `merchant`, `category`, `gender`, `state`, `job` | Non-empty strings |
| `city_pop` | Numeric |
| `dob` | Parseable date (used for age only) |
| `lat`, `long`, `merch_lat`, `merch_long` | Numeric WGS84 ranges |

Extra columns are ignored at scoring time. Unknown categoricals follow D5.1.1 (`__UNKNOWN__` / `__RARE__`).

### Sample vs full scan

- A **400-row sample** is a UI preview only.
- Compatibility **always streams the entire file** (no full DataFrame in memory).
- Invalid rows **after** line 400 are counted with skip-reason codes (no cell values / PII).

### Scoring rules

- **Valid rows**: eligible for scoring.
- **Invalid rows**: skipped and counted (`skip_reason_counts`).
- **Zero valid rows** or missing columns: scoring **refused**.
- Results are labelled `coverage=full` or `coverage=valid_rows_only` so a partial score is never presented as a full-file run.

Compatibility is saved as `external_compatibility.json` beside the import.

## Batch processing

- Module: `src/external_fraud/batch_inference.py`
- Reuses `ExternalFraudInferenceEngine.predict()` per **valid** row (same path as D5.3 / D5.4).
- Configurable `chunk_size` (default 2000) flushes the result file periodically.
- Writes `predictions.csv.tmp` then **atomic replace** to `predictions.csv` only after invariants pass.
- On failure: status `failed`, temporary files deleted, lock released, **no** completed CSV.

### Metadata invariants

`prediction_metadata.json` includes:

`dataset_id`, `engine`, `status`, `started_at`, `completed_at`, `chunk_size`,
`total_rows`, `processed_rows`, `rows_skipped_invalid`,
`fraud_predictions`, `non_fraud_predictions`, `risk_level_distribution`,
`skip_reason_counts`, `coverage`.

Invariants:

- `total_rows = processed_rows + rows_skipped_invalid`
- `processed_rows = fraud_predictions + non_fraud_predictions`
- `sum(risk_level_distribution) = processed_rows`

## Result storage

```
data/processed/imports/{dataset_id}/external_predictions/
  predictions.csv          # row_index, prediction, risk_score, risk_level (no PII)
  prediction_metadata.json
  .batch.lock              # during run only
```

`force=true` on POST archives the previous `external_predictions/` folder to `{dataset_id}/archive_<UTC>/` before a new run. Failed runs do not restore an archived result as if it were the new batch.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/datasets/{id}/external-compatibility` | Full-file compatibility (cached v2+) |
| `GET` | `/datasets/{id}/external-predictions` | Compatibility + batch status |
| `POST` | `/datasets/{id}/external-predictions` | Start batch (`force`, `chunk_size`) |
| `GET` | `/datasets/{id}/external-predictions/results` | Paginated **scored** rows |
| `GET` | `/datasets/{id}/external-predictions/export` | Download CSV (**completed** only) |

Errors: `external_dataset_incompatible` (422), `external_batch_in_progress` / `external_batch_already_completed` (409), `external_batch_not_found` (404), `external_engine_unavailable` (503).

## Lifecycle with startup cleanup

When `dataset_imports_clean_on_startup` is **true** (API default), `clean_imported_datasets` removes each `{dataset_id}` folder entirely—including `external_predictions/` and `archive_*`. Batch artefacts are **ephemeral per API process lifetime**. Persist exports locally if you need them across restarts.

## Limits (synchronous — no background jobs)

- Upload: `DATASET_MAX_UPLOAD_BYTES` (unchanged).
- HTTP client (Dataset Analyzer): **600 s** timeout on `POST .../external-predictions`.
- Chunk size default 2000 (query `chunk_size`, max 100_000).
- Validation and scoring stream the CSV; memory is bounded by chunk flush + one row of features.
- If a file cannot finish within 600 s, the request fails; no async job queue in this phase.

## Limits of the model

- Trained on kartik2112-style US card transactions (~0.6% fraud).
- `risk_score` is `round(raw_score × 100)`, not a calibrated probability.
