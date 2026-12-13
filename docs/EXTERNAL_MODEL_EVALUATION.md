# External model evaluation (D5.7)

Compare **stored** `external_business_fraud` predictions with an explicit Ground Truth column.  
**No training, no rescoring, no threshold search, no MongoDB.**

## Workflow (Dataset Analyzer → Évaluation Ground Truth)

1. Import a CSV and complete a batch (D5.5).
2. Click **Détecter les colonnes candidates**.
3. Select a column (`is_fraud`, `Class`, `fraud`, `label`, `target` if present).
4. Confirm the mapping **`0` = NON_FRAUD**, **`1` = FRAUD**.
5. Click **Lancer l'évaluation** (never automatic).
6. Review metrics and export JSON.

A column named `is_fraud` is **not** trusted automatically. Ambiguous encodings (`yes/no`, `true/false`, `fraud/legitimate`) are **refused**.

## Alignment

Evaluation uses only rows that have:

- a stored prediction (`predictions.csv`);
- a valid `0`/`1` label;
- the same `row_index` as in the original CSV.

Missing/invalid labels are counted and excluded. Unscored rows with a valid label are reported, not scored. Labels are **never** used as model features. `predictions.csv` is never rewritten.

## Metrics

Confusion matrix on **stored** binary predictions vs labels: TP, FP, TN, FN.

Derived: precision, recall, F1, F2, accuracy (secondary), specificity, FPR.

**PR-AUC / ROC-AUC** use the persisted ranking `risk_score / 100` (integer 0–100 from the batch), **not** a re-computed `predict_proba` and **not** the binary flag. The engine threshold is documented from batch metadata and **not** re-tuned.

If only one class is present among evaluated labels, PR-AUC and ROC-AUC are **unavailable**; other metrics remain.

## Risk levels

For each predicted LOW / MEDIUM / HIGH / CRITICAL:

| Risk Level | Total | Actual Fraud | Actual Non-Fraud | Actual Fraud Rate |

Actual rates use valid Ground Truth only. Risk level is an engine output, **not** proof of fraud.

## Storage and API

`data/processed/imports/{dataset_id}/external_evaluation/`

- `evaluation_report.json`
- `evaluation_rows.csv` (`row_index`, `y_true`, `y_pred`, `prediction`, `risk_score`, `risk_level` — no PII)

`force=true` archives the previous folder as `archive_eval_<UTC>/`.

| Method | Path |
|--------|------|
| `GET` | `/datasets/{id}/external-evaluation/labels` |
| `POST` | `/datasets/{id}/external-evaluation?force=` |
| `GET` | `/datasets/{id}/external-evaluation` |
| `GET` | `/datasets/{id}/external-evaluation/export` |

Startup cleanup of import directories also removes evaluation artefacts (same as batch results).

## Limits

- Discretised ranking scores coarsen AUC versus raw probabilities.
- Evaluation coverage is only scored ∩ valid labels.
- Imbalanced data: accuracy is a weak indicator.