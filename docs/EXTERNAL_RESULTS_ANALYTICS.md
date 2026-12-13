# External results analytics (D5.6)

Read-only analysis of **completed** `external_business_fraud` batch outputs on Dataset Analyzer.  
**No re-scoring, no training, no MongoDB.**

## Data used

| Source | Fields |
|--------|--------|
| `predictions.csv` | `row_index`, `prediction`, `risk_score`, `risk_level` |
| `prediction_metadata.json` | dataset totals, skipped rows, coverage |
| `original.csv` (join on `row_index`) | **only** `category`, `merchant`, `amt` if present |

Join is streaming (same DictReader order as D5.5). Blocked and never copied: `cc_num`, `first`, `last`, `street`, `dob`, `trans_num`, raw geo, `unix_time`.

If a context column is missing from the original header, the corresponding charts/tables are omitted (`available_dimensions`).

## KPIs

All rates and amounts are computed on **scored (filtered) rows**, except:

- **Total dataset** / **ignored rows** come from batch metadata (whole file).
- **Coverage** `FULL` vs `VALID_ROWS_ONLY`.

| KPI | Meaning |
|-----|---------|
| Processed (filter) | Scored rows matching active filters |
| FRAUD / NON_FRAUD | Model **predictions**, not confirmed fraud |
| Fraud prediction rate | `100 * FRAUD / processed` — **not** a real fraud rate |
| HIGH / CRITICAL | Count of those risk levels among filtered scored rows |

## Aggregations

- **Category / merchant**: counts, FRAUD prediction count, prediction rate, mean risk score (and mean amt if available).
- **Merchant min volume** (default 3): merchants below the threshold are dropped from aggregate tables to avoid over-interpreting tiny samples. A merchant is **never** labelled fraudulent.
- **Amounts**: sums and means on scored rows with numeric `amt`; breakdown by risk level.
- **Risk**: LOW–CRITICAL distribution, FRAUD/NON_FRAUD donut, score histogram (10-point buckets).

Unknown / empty `category` or `merchant` values are labelled `(missing)`.

## Filters

`prediction`, `risk_level`, `category`, `merchant`, `amt` min/max, `risk_score` min/max.  
They apply to KPIs, charts, tables, and exports. Pagination is server-side (`offset`/`limit`); Streamlit does not load the full result set.

## API

| Method | Path |
|--------|------|
| `GET` | `/datasets/{id}/external-predictions/analytics` |
| `GET` | `/datasets/{id}/external-predictions/analytics/rows` |
| `GET` | `/datasets/{id}/external-predictions/analytics/export` (CSV, header `X-Export-Row-Count`) |
| `GET` | `/datasets/{id}/external-predictions/analytics/export-stats` |
| `GET` | `/datasets/{id}/external-predictions/analytics/export-report` |

`404 external_batch_not_found` if the batch is missing or not `completed`.

## Interpretation limits

- Domain of the D5.2 model (kartik2112-style US card data).
- High threshold → few FRAUD flags; zeros are valid outcomes.
- `VALID_ROWS_ONLY` means skipped invalid rows are **out** of all analytics except the ignored-row KPI.
- Startup cleanup of import folders also deletes prediction artefacts.

## Isolation

Analytics never call `/predict` or `/external-fraud/predict`, never write MongoDB, and never modify models. Each `dataset_id` is read from its own import directory.