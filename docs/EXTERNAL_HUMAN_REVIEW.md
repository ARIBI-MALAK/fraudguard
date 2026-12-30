# External human review (D6)

Analyst decisions on **External** batch predictions. Stored under:

`data/processed/imports/{dataset_id}/external_human_reviews/reviews.json`

## Isolation

| | External human review | ULB Review page |
|--|--|--|
| Storage | Dataset folder (JSON) | MongoDB `transactions` |
| Queue | FRAUD **or** HIGH/CRITICAL | SUSPICIOUS / HIGH / CRITICAL (ULB) |
| API | `/datasets/{id}/external-human-reviews` | `/reviews/*`, `/transactions/{id}/review` |

Not the same as **Ground Truth evaluation** (D5.7): GT compares predictions to a CSV `0/1` column; human review is an analyst label.

## API

- `GET /datasets/{dataset_id}/external-human-reviews?status=&offset=&limit=`
- `POST /datasets/{dataset_id}/external-human-reviews`  
  Body: `row_index`, `status` (`PENDING_REVIEW` \| `CONFIRMED_FRAUD` \| `FALSE_POSITIVE`), `comment`, `reviewer_id`, optional `expected_version`.

Final decisions (`CONFIRMED_FRAUD`, `FALSE_POSITIVE`) require a comment (≥ 5 characters).

## UI

Dataset Analyzer steps: **Import → Détection → Validation humaine**.
