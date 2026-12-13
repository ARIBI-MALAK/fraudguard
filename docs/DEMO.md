# Démonstration courte (données synthétiques)

Durée visée : 8–12 minutes. Ne jamais présenter une prédiction comme une **fraude confirmée**.

**Ne pas redémarrer l’API** pendant la démo si des imports Analyzer doivent rester (`DATASET_IMPORTS_CLEAN_ON_STARTUP=true`).

## Prérequis

MongoDB, API (`8000`), Streamlit (`8501`). Modèles ULB et External présents sur disque.

## Scénario

### 1. Transaction ULB (PowerShell)

```powershell
.\scripts\demo_predict_examples.ps1
```

Ou un seul POST :

```powershell
$body = @{
  transaction_id = "demo-$(Get-Random)"
  Amount = 150.0
}
1..28 | ForEach-Object { $body["V$_"] = 0.1 }
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body ($body | ConvertTo-Json)
```

Dire : `SUSPICIOUS` = score de tri, pas une fraude prouvée. `risk_score` ≠ probabilité.

### 2. Dashboard

Ouvrir <http://127.0.0.1:8501> → **Dashboard** → Actualiser. La transaction apparaît dans les dernières opérations. Les KPI sont **opérationnels** (API/Mongo), pas le CSV ULB historique.

### 3. Review et Historique

Si `review_status = PENDING_REVIEW` : page **Review** → accord / désaccord + commentaire (`demo-analyst` n’est pas une vraie auth).

Page **Historique** : archive des transactions et décisions. Ces trois pages **ne** scorent **pas** le moteur External et **n’**affichent **pas** les imports Analyzer.

### 4. Dataset Analyzer — petit CSV

Créer `demo_external_tiny.csv` (13 champs + `is_fraud`) — **pas** `fraudTrain.csv` / `fraudTest.csv` / `creditcard.csv`.

Exemple d’en-tête :

`trans_date_trans_time,merchant,category,amt,gender,state,city_pop,job,dob,lat,long,merch_lat,merch_long,is_fraud`

Quelques lignes synthétiques (`grocery_pos`, montants 10–80, `is_fraud` 0 ou 1).

Analyzer → importer → profilage D2 (indépendant) → **Compatibilité External** (pas la validation ULB D3).

### 5. Prédiction External (manuelle)

Bouton **Lancer la prédiction** uniquement si `scoring_allowed`. Attendre la fin (synchrone, timeout HTTP ~600 s — le fichier tiny doit rester petit).

`FRAUD` / `NON_FRAUD` = sorties `XGB_FULL`, pas des labels confirmés.

### 6. Résultats, analytics, GT, exports

- Tableau des prédictions (lignes valides).
- Analytics : KPI, catégories, commerçants — **taux de prédiction ≠ taux de fraude réel**.
- Si `is_fraud` 0/1 : évaluation GT **manuelle** (mapping explicite `0→NON_FRAUD`, `1→FRAUD`). AUC sur `risk_score/100` discrétisé, pas un rescoring.
- Export CSV / rapport JSON.

Rappel cleanup : un **redémarrage API** peut effacer l’import.

## Script moteur External seul

```powershell
.\scripts\test_external_fraud_api.ps1
```
