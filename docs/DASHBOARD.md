# Dashboard FraudGuard (Phase C.2)

Interface Streamlit professionnelle en **français** — trois pages uniquement :

1. **Dashboard** — surveillance opérationnelle (KPI + graphiques + transactions de la semaine)
2. **Review** — valider ou contester le verdict de l'analyse automatique (alertes de la **semaine en cours**)
3. **Historique** — archive complète des transactions et des décisions humaines

Le Dashboard parle **uniquement** à l'API FastAPI (`API_BASE_URL`). Il ne se connecte jamais
à MongoDB et n'affiche jamais le nom, la version ou l'algorithme du moteur de détection.

Il n'existe **aucun** formulaire d'envoi de transaction. Les envois se font exclusivement
depuis PowerShell via `POST /predict`.

## Prérequis

1. MongoDB démarré.
2. API FastAPI démarrée.
3. Dépendances : `streamlit`, `requests`, `plotly`.

## Lancement

```powershell
# Terminal 1 — API
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Dashboard
streamlit run app/Home.py --server.port 8501
```

Ouvrir <http://127.0.0.1:8501>.

## Pages et endpoints

| Page | Endpoints |
|---|---|
| Dashboard | `/stats/operational`, `/stats/risk`, `/stats/timeseries`, `/transactions`, `/transactions/{id}`, `/health` |
| Review | `/reviews/pending`, `/transactions/{id}`, `POST /transactions/{id}/review` |
| Historique | `/transactions`, `/transactions/{id}`, `/reviews/history` |

## Workflow de démonstration

```text
PowerShell → FastAPI → MongoDB → Dashboard → Review → Historique
```

1. Démarrer API + Dashboard.
2. Envoyer une transaction :

```powershell
.\scripts\demo_predict_examples.ps1
```

3. **Dashboard** → Actualiser → la transaction apparaît dans « Dernières transactions ».
4. Si `PENDING_REVIEW`, ouvrir **Review** → indiquer si vous êtes **d'accord** ou **pas d'accord** avec l'analyse, avec commentaire.
5. **Historique** → archive complète (y compris hors semaine en cours).
6. Les KPI et graphiques du Dashboard se mettent à jour après actualisation.

## Rappels métier

* Les KPI du Dashboard sont **opérationnels** (transactions API), jamais le dataset ULB.
* `SUSPICIOUS` / SUSPECTE = risque élevé estimé, **pas** une fraude confirmée.
* `demo-analyst` est une identité de démonstration, pas une authentification réelle.
* Actualisation manuelle dans la barre latérale ; actualisation auto optionnelle sur le Dashboard (8 s).
