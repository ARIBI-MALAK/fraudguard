# FraudGuard

Academic prototype: two isolated card-fraud engines behind FastAPI + a Streamlit UI.

1. **ULB engine** — `V1`–`V28` + `Amount` → `POST /predict` → MongoDB → Dashboard / Review / Historique.
2. **External engine** — 13 raw business fields → `POST /external-fraud/predict` (single) or Dataset Analyzer batch. **No Mongo writes.**

`risk_score` is a 0–100 triage index, **not** a calibrated probability. `SUSPICIOUS` / `FRAUD` are **model outputs**, not confirmed fraud.

## Requirements

- Windows (tested), Python **3.12 or 3.13**
- MongoDB listening on `mongodb://localhost:27017` (ULB path only)
- Local artefacts **not stored in Git** (see below)

## Install

```powershell
cd C:\fraud-detection-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest
Copy-Item .env.example .env
```

Place datasets and models **on disk** (Git ignores them):

| Path | Role |
|------|------|
| `data/raw/creditcard.csv` | ULB training/history (~150 MiB). [Download](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| `data/raw/external/fraudTrain.csv` | External train only (not an Analyzer upload) |
| `data/raw/external/fraudTest.csv` | External eval only |
| `models/fraud_model.joblib` | ULB engine |
| `models/model_metadata.json` | ULB threshold / risk bounds |
| `models/external_fraud/external_fraud_model.joblib` | External `XGB_FULL` |
| `data/processed/external_fraud/preprocessor.joblib` | External D5.1.1 preprocessor |

Sources and licences: [docs/DATASETS.md](docs/DATASETS.md).

If models are missing, **do not retrain during a demo**. Obtain the artefacts from the project author, or (offline, not demo) `python scripts/train.py` and `python scripts/train_external_fraud.py` after data prep.

Optional historical charts:

```powershell
python scripts/build_historical_aggregates.py
```

## Run

**Do not restart the API mid-demo** if Dataset Analyzer imports must be kept: `.env.example` sets `DATASET_IMPORTS_CLEAN_ON_STARTUP=true`, which **deletes** `data/processed/imports/` on process start.

```powershell
# Terminal 1 — API
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — UI
streamlit run app/Home.py --server.port 8501
```

- API docs: <http://127.0.0.1:8000/docs>
- UI: <http://127.0.0.1:8501> — pages **Dashboard**, **Review**, **Historique**, **Dataset Analyzer** (Analyzer is isolated from operational Mongo).

Health: `GET /health` (ULB + Mongo). External engine: `GET /external-fraud/health`.

## Tests

```powershell
python -m pytest tests/
```

## Demo

Follow [docs/DEMO.md](docs/DEMO.md) (synthetic transactions and a tiny CSV only).

## Layout

| Path | Content |
|------|---------|
| `api/` | FastAPI |
| `app/` | Streamlit |
| `src/external_fraud/` | External engine |
| `docs/` | API, dashboard, external workflow |
| `reports/` | Training / EDA outputs (local, gitignored; regenerable via scripts) |
| `scripts/` | Train / demo helpers |

Git does **not** version `.env`, `data/raw/*`, `models/*`, `mlruns/`, or `reports/*`.
