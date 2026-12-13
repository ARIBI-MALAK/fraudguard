# Datasets — sources and licences

None of the large CSVs or trained models are in Git (see `.gitignore`). Another machine needs the files on disk, or a copy of artefacts from the author.

## ULB — Credit Card Fraud (PCA)

| | |
|--|--|
| File | `data/raw/creditcard.csv` (~150 MiB, 284 807 rows) |
| Schema | `Time`, `V1`–`V28`, `Amount`, `Class` |
| Use in FraudGuard | Train/eval of the ULB engine; historical aggregates. **Not** a Dataset Analyzer External upload. |
| Source | [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB / Worldline). |
| Licence | Follow the Kaggle dataset licence (typically Open Data Commons). Academic use as published; do not redistributing cardholder PII — this set is PCA-anonymised. |

`Class=1` is the **source label**, distinct from Human Review (`CONFIRMED_FRAUD` / `FALSE_POSITIVE`).

## External — kartik2112-style business transactions

| | |
|--|--|
| Files | `data/raw/external/fraudTrain.csv` (~335 MiB), `fraudTest.csv` (~143 MiB) |
| Schema | 23 columns including `trans_date_trans_time`, `merchant`, `category`, `amt`, geo, PII, `is_fraud` |
| Use in FraudGuard | **Train/eval only** for the External engine. Do **not** upload these full files in Dataset Analyzer (size and PII). Demo with a **tiny synthetic CSV** (13 contract fields + optional `is_fraud` 0/1). |
| Source | Public Kaggle “fraud train/test” / kartik2112-style synthetic US card data (see `reports/D5_0_external_dataset_feasibility.md`). |
| Licence | Follow the Kaggle page for that dataset. Treat names, `cc_num`, address, `dob` as **PII**: the External API and analytics never return them. |

`is_fraud` is a **source annotation**, not a FraudGuard human decision.

## Generated / local (not third-party)

| Path | Notes |
|------|--------|
| `data/processed/` | Features, preprocessor, imports (ephemeral if startup cleanup is on) |
| `data/synthetic/` | Reserved |
| `models/` | Trained joblibs (gitignored) |
| `mlruns/` | Local MLflow (gitignored) |
