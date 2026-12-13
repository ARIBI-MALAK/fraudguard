# External Business Fraud API (D5.4)

Endpoints **indépendants** du moteur ULB (`POST /predict`). Aucune écriture MongoDB.

Moteur : `external_business_fraud` (D5.3 `ExternalFraudInferenceEngine` + preprocessor D5.1.1).

## Routes

| Méthode | Chemin | Rôle |
|---|---|---|
| `GET` | `/external-fraud/health` | Disponibilité du moteur externe (modèle + preprocessor) |
| `POST` | `/external-fraud/predict` | Scoring d’une transaction brute (non persistée) |

`GET /health` reste dédié à l’API ULB + MongoDB — **non couplé** au moteur externe.

## Chargement

Au **startup** FastAPI (comme le modèle ULB), une seule fois :

- `models/external_fraud/external_fraud_model.joblib`
- `data/processed/external_fraud/preprocessor.joblib`

Si chargement impossible → `POST /external-fraud/predict` répond **503** ; `/external-fraud/health` → `"status": "unavailable"`.

## Contrat `POST /external-fraud/predict`

### Corps JSON (13 champs obligatoires)

| Champ | Type | Notes |
|---|---|---|
| `trans_date_trans_time` | string | `YYYY-MM-DD HH:MM:SS` |
| `amt` | number | ≥ 0 |
| `merchant` | string | |
| `category` | string | |
| `gender` | string | |
| `state` | string | |
| `city_pop` | integer | ≥ 0 |
| `job` | string | |
| `dob` | string | `YYYY-MM-DD` — âge uniquement, **jamais renvoyé** |
| `lat` | number | |
| `long` | number | |
| `merch_lat` | number | |
| `merch_long` | number | |

`extra="forbid"` : champs supplémentaires (`cc_num`, `first`, …) → **422**.

Aucune feature encodée demandée.

### Réponse 200

```json
{
  "prediction": "NON_FRAUD",
  "risk_score": 2,
  "risk_level": "LOW",
  "engine": "external_business_fraud"
}
```

- `prediction` : `FRAUD` | `NON_FRAUD` (seuil figé D5.2, **non exposé** dans la réponse).
- `risk_score` : entier `round(score_brut × 100)` — **indice non calibré**, pas une probabilité.
- `risk_level` : LOW / MEDIUM / HIGH / CRITICAL (sur `risk_score`).

Pas de PII, pas de coordonnées, pas de chemins d’artefacts, pas de détails XGBoost.

### Codes HTTP

| Code | Situation |
|---|---|
| 200 | Prédiction OK |
| 422 | Validation Pydantic ou règles métier D5.3 |
| 503 | Moteur externe indisponible |
| 500 | Erreur interne (message générique) |

Format d’erreur identique au reste de l’API : `error.code`, `error.message`, `request_id`.

## `GET /external-fraud/health`

```json
{
  "status": "healthy",
  "engine": "external_business_fraud"
}
```

`status` : `healthy` | `unavailable` (HTTP 200 dans les deux cas).

## Exemple

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\scripts\test_external_fraud_api.ps1
```

```bash
curl -s http://127.0.0.1:8000/external-fraud/predict -H "Content-Type: application/json" -d "{\"trans_date_trans_time\":\"2020-03-15 14:22:10\",\"amt\":25,\"merchant\":\"fraud_Shop\",\"category\":\"grocery_pos\",\"gender\":\"F\",\"state\":\"NC\",\"city_pop\":3495,\"job\":\"Analyst\",\"dob\":\"1988-03-09\",\"lat\":36.07,\"long\":-81.17,\"merch_lat\":36.01,\"merch_long\":-82.04}"
```

## ULB vs externe

| | ULB `POST /predict` | Externe `POST /external-fraud/predict` |
|---|---|---|
| Entrée | `V1..V28`, `Amount` | 13 champs métier kartik2112 |
| MongoDB | Oui | **Non** |
| Label | NORMAL / SUSPICIOUS | NON_FRAUD / FRAUD |
| Moteur | `fraud_model.joblib` | `external_fraud_model.joblib` |

## Limites

- Dataset synthétique / pédagogique.
- Scores non calibrés.
- Preprocessor requis sur disque (hors bundle modèle).
- Pas d’interface Streamlit ni d’agrégats ops dans cette phase.