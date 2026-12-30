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

### 2. Tableau de bord

Ouvrir <http://127.0.0.1:8501> → **Tableau de bord**. La transaction apparaît dans les dernières opérations. Les KPI sont **opérationnels** (API/Mongo), pas le CSV ULB historique.

### 3. Alertes à vérifier et Historique

Si `review_status = PENDING_REVIEW` : page **Alertes à vérifier** → confirmer la fraude ou signaler une fausse alerte, avec une raison (`demo-analyst` n’est pas une vraie auth).

Page **Historique** : archive des transactions et décisions. Ces trois pages **ne** scorent **pas** le moteur External et **n’**affichent **pas** les imports Analyzer.

### 4–6. Analyser un fichier (3 étapes)

Créer un petit `demo_external_tiny.csv` (13 champs + `is_fraud` optionnel) — **pas** les gros CSV train/test.

1. **Import** — « Importer ce fichier », vérifier la compatibilité External (pas D3 ULB).  
2. **Détection** — « Lancer l'analyse » (manuel). KPI, graphiques, table, export CSV.  
3. **Validation humaine** — décisions CONFIRMED_FRAUD / FALSE_POSITIVE / PENDING_REVIEW (commentaire obligatoire pour une décision finale). Stockage fichier dataset, **pas** Mongo / Review ULB.

`FRAUD` / `NON_FRAUD` = sorties modèle. Décision humaine ≠ Ground Truth D5.7.

Rappel cleanup : un **redémarrage API** peut effacer l’import (et les reviews associées).

## Script moteur External seul

```powershell
.\scripts\test_external_fraud_api.ps1
```
