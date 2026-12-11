# Dashboard FraudGuard (Phase 6)

Interface Streamlit en **français professionnel** pour surveiller les décisions du modèle.
Le Dashboard parle **uniquement** à l'API FastAPI (`API_BASE_URL`) — jamais à MongoDB ni au dataset.

## Prérequis

1. MongoDB démarré.
2. API démarrée avec le modèle chargé.
3. Dépendances installées (`streamlit`, `requests`, `plotly`).

## Lancement

```powershell
# Terminal 1 — API
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Dashboard
streamlit run app/Home.py --server.port 8501
```

Ouvrir <http://127.0.0.1:8501>.

Configurer l'URL de l'API via `.env` :

```
API_BASE_URL=http://127.0.0.1:8000
```

## Pages

| Page | Rôle |
|---|---|
| Vue d'ensemble | KPI, série temporelle, répartition des risques, dernières transactions |
| Surveillance | Historique filtrable + détail d'une transaction |
| Alertes & Fraudes | Suspectes / HIGH / CRITICAL (filtre dérivé, sans workflow manuel) |
| Analyse des risques | Histogramme, camembert, scatter montant vs score |
| Tester une transaction | Formulaire → `POST /predict` |
| État du système | `GET /health`, latence, configuration |

Chaque page propose un bouton **Rafraîchir les données** (sidebar).

## Rappels métier

* `risk_score` (0–100) = triage, **pas** une probabilité de fraude.
* `SUSPICIOUS` / SUSPECTE = risque élevé estimé, **pas** une fraude confirmée.
