# FraudGuard

Une application qui repère les paiements par carte inhabituels et laisse une personne décider.

**[Ouvrir le guide du projet](https://aribi-malak.github.io/fraudguard/)** : l'idée, les écrans, les résultats, les limites et l'équipe, expliqués en mots simples.

Projet de fin de module « Développement d'applications intelligentes », EMSI. Encadrant : M. Bakkaliyedri Othman.

## En bref

1. Un paiement arrive dans l'application.
2. Le modèle lui donne une note de risque de 0 à 100.
3. À partir de 50, une alerte est créée.
4. Une personne confirme la fraude ou signale une fausse alerte.

La note n'est pas une probabilité, et une alerte n'est pas une fraude prouvée.

## Lancer le projet

Le dossier complet du projet contient le code, les données et les modèles. Ouvrez [Docker Desktop](https://www.docker.com/products/docker-desktop/), puis double-cliquez sur **`LANCER.bat`** : il démarre tout, ajoute les paiements d'exemple et ouvre l'application. `ARRETER.bat` arrête le projet.

Ou, à la main :

```powershell
docker compose up -d --build
docker compose exec api python scripts/send_diverse_transactions.py
```

| Adresse | Contenu |
|---|---|
| http://127.0.0.1:8501 | L'application |
| http://127.0.0.1:8000/guide | Le guide, sans Internet |
| http://127.0.0.1:8000/docs | La documentation de l'API |

Pour arrêter : `docker compose down`. Les données sont conservées.

### Données et modèles

Ils sont inclus dans le dossier complet. Le dépôt Git ne garde que le code : si vous partez d'un clone, placez-y ces fichiers.

| Chemin | Rôle |
|---|---|
| `models/fraud_model.joblib`, `models/model_metadata.json` | Modèle du tableau de bord |
| `models/external_fraud/` | Modèle de l'analyse de fichier |
| `data/processed/external_fraud/preprocessor.joblib` | Préparation des données de l'analyse de fichier |
| `data/raw/creditcard.csv` | Paiements d'exemple ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) |

Sources et licences : [docs/DATASETS.md](docs/DATASETS.md).

### Sans Docker (Windows, Python 3.12 ou 3.13, MongoDB)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt numpy==2.4.4 pandas==2.2.3 scikit-learn==1.8.0 xgboost==3.2.0 imbalanced-learn==0.14.1 shap==0.52.0 joblib==1.5.3 mlflow==3.17.2
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run app/Home.py --server.port 8501
```

Avec cette méthode, les fichiers importés dans « Analyser un fichier » sont effacés à chaque démarrage de l'API (`DATASET_IMPORTS_CLEAN_ON_STARTUP`).

## Organisation

| Dossier | Contenu |
|---|---|
| `app/` | Interface (Streamlit) |
| `api/` | API (FastAPI) |
| `database/` | Enregistrement dans MongoDB |
| `src/` | Données, modèles, notes de risque, explications |
| `scripts/` | Entraînement et démonstration |
| `docs/` | Guide et documentation technique |
| `tests/` | Tests automatiques : `python -m pytest tests/` |

## Équipe

| Membre | Domaine | Branche |
|---|---|---|
| Malak Aribi (responsable) | Modèles, mesures de qualité et explication des alertes | `malak` |
| Oumaima Amtot | Données et exploration | `oumaima` |
| Aicha Benabdelhanine | Interface | `aicha` |
| Mohtada Yacour | API et base de données | `mohtada` |
| Badr Ilala | Tests et Docker | `badr` |

[Voir les branches de l'équipe](https://github.com/ARIBI-MALAK/fraudguard/branches/all). Détail des tâches : [docs/EQUIPE.md](docs/EQUIPE.md).
