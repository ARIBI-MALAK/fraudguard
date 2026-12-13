# External Fraud Inference Engine (D5.3)

Moteur d’inférence **local** pour le dataset externe (kartik2112 / fraud-detection).  
**Indépendant** du moteur ULB (`models/fraud_model.joblib`). Pas d’API, pas de Streamlit, pas de MongoDB dans cette phase.

---

## Audit préalable (artefacts)

| Artefact | Contenu |
|---|---|
| `models/external_fraud/external_fraud_model.joblib` | `model` (XGBClassifier D5.2 **XGB_FULL**), `feature_columns` (79), `threshold` (**0.9145247042179108**), `experiment_id`, `encoding_version` |
| `data/processed/external_fraud/preprocessor.joblib` | **`ExternalFraudPreprocessor` D5.1.1** (one-hot, fréquences, vocabulaires train) — **non inclus** dans le bundle modèle |
| `models/external_fraud/external_model_metadata.json` | Seuil, features, métriques, justification D5.2 |

Les 79 colonnes du bundle et du preprocessor sont **identiques** (ordre figé).  
Feature engineering : `derive_engineered_frame_for_inference` → `ExternalFraudPreprocessor.transform` (même code que D5.1.1).

---

## Architecture

```
Transaction brute (champs métier)
        │
        ▼
schemas.validate_raw_transaction
        │
        ▼
features.derive_engineered_frame_for_inference
        │
        ▼
preprocessor.transform  (preprocessor.joblib, fit train only)
        │
        ▼
Vérification 79 features / ordre
        │
        ▼
XGBoost predict_proba[:,1]  (external_fraud_model.joblib)
        │
        ▼
Seuil D5.2  →  prediction FRAUD / NON_FRAUD
        │
        ▼
risk_score = round(raw * 100), risk_level
```

Module principal : `src/external_fraud/inference.py` — classe `ExternalFraudInferenceEngine`.

---

## Contrat d’entrée (obligatoire)

Champs **bruts** requis (alignés sur `RAW_INFERENCE_COLUMNS` / D5.1.1) :

| Champ | Rôle |
|---|---|
| `trans_date_trans_time` | Horodatage transaction |
| `amt` | Montant (≥ 0) |
| `merchant` | Libellé commerçant → `merchant_freq` |
| `category` | Catégorie → one-hot (+ `__UNKNOWN__`) |
| `gender` | Genre (souvent F/M) → one-hot |
| `state` | État US → one-hot |
| `city_pop` | Population ville |
| `job` | Profession → `job_freq` |
| `dob` | Date naissance (âge uniquement, **non conservée**) |
| `lat`, `long` | Position client |
| `merch_lat`, `merch_long` | Position commerçant → distance Haversine |

**Interdits** en entrée : `cc_num`, `first`, `last`, `street`, `trans_num`, `is_fraud`, etc.

L’appelant **ne fournit pas** les 79 features encodées.

---

## Features calculées (79)

Numériques : `amt`, `city_pop`, `hour`, `dayofweek`, `month`, `distance_client_merchant`, `age`, `merchant_freq`, `job_freq`.  
One-hot : `gender__*`, `category__*`, `state__*` (vocabulaire train + `__UNKNOWN__`).  
Merchant/job : fréquences train ; rare/inconnu → `__RARE__` (stratégie D5.1.1).

---

## Score, seuil et niveaux

| Élément | Règle |
|---|---|
| Score brut | `predict_proba(class=1)` — **indice de classement, pas probabilité calibrée** |
| Seuil | **0.9145247042179108** (F2 sur validation D5.2, figé) |
| `prediction` | `FRAUD` si brut ≥ seuil, sinon `NON_FRAUD` |
| `risk_score` | entier `round(brut × 100)` dans [0, 100] |
| `risk_level` | LOW [0,25) · MEDIUM [25,50) · HIGH [50,75) · CRITICAL [75,100] sur `risk_score` |
| `engine` | `external_business_fraud` |

---

## Exemple

```powershell
python scripts/predict_external_example.py
```

```python
from src.external_fraud.inference import ExternalFraudInferenceEngine

engine = ExternalFraudInferenceEngine.load_default()
result = engine.predict({...})  # dict champs bruts
print(result.to_dict())
```

---

## Limites

- Dataset synthétique / pédagogique ; généralisation production non garantie.  
- Scores non calibrés ; ne pas interpréter `risk_score` comme une probabilité.  
- Le preprocessor doit être présent sur disque à côté du modèle.  
- Fairness / biais : surveiller en ops (voir D5.2).  
- Aucune persistance ni log des champs bruts PII dans le module d’inférence.

---

## Isolation

- Ne modifie pas `/predict` ULB, MongoDB, Dashboard, Review, Historique, Analyzer.  
- Ne réentraîne pas le modèle ; n’utilise pas le jeu Test pour ajuster le seuil.