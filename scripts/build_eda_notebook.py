"""Generate and execute notebooks/01_eda.ipynb.

Usage:   python scripts/build_eda_notebook.py            (build + execute)
         python scripts/build_eda_notebook.py --no-execute

The notebook is generated from this script so it stays in sync with src/data/eda.py;
executing it embeds the real outputs/charts computed from the CSV.
Requires: nbformat, nbclient, ipykernel (all installed with `pip install -r requirements-dev.txt`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_eda.ipynb"

md, code = new_markdown_cell, new_code_cell

CELLS = [
    md("""# 01 - Exploratory Data Analysis
**ULB Credit Card Fraud Detection dataset** (real data, `data/raw/creditcard.csv`)

This notebook is purely descriptive. **No model is trained**, no row is modified or deleted, and the raw CSV is only read.
Every number and chart is computed from the actual file by the helpers in `src/data/eda.py` (the same code used by `scripts/run_eda.py`, which writes `reports/eda_results.json` and `reports/figures/`).

Contents: overview - class imbalance - missing values - Amount - Time - feature distributions - correlations - outliers - duplicates - split preview."""),
    code("""import sys
from pathlib import Path

# Make the project importable when the notebook runs from notebooks/
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from src.data import eda
from src.data.loader import load_dataset
from src.data.report import file_sha256
from src.data.schema import FEATURE_COLUMNS, V_COLUMNS, TARGET_COLUMN

pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
sns.set_theme(style="whitegrid")
FIG_DIR = PROJECT_ROOT / "reports" / "figures"   # charts are also saved here"""),
    md("## 1. Load the dataset and dataset overview"),
    code("""csv_path = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
sha_before = file_sha256(csv_path)
df = load_dataset(csv_path)          # validates the schema; raises a clear error if the file is missing/invalid
overview = eda.compute_overview(df)
print(f"Rows: {overview['rows']:,}   Columns: {overview['columns']}   Memory: {overview['memory_mb']} MB")
print("Data types:", overview["dtype_counts"])
display(df.head())"""),
    md("## 2. Statistical description"),
    code("""display(eda.compute_describe(df).loc[["Time", "Amount"]])
v = eda.compute_describe(df).loc[V_COLUMNS]
print(f"V1-V28 column means range from {v['mean'].min():.2e} to {v['mean'].max():.2e}")
print(f"V1-V28 standard deviations range from {v['std'].min():.3f} to {v['std'].max():.3f}")
display(v[["mean", "std", "min", "50%", "max"]])"""),
    md("## 3. Class distribution, fraud percentage and imbalance ratio"),
    code("""cls = eda.compute_class_stats(df)
print(f"Normal: {cls['normal']:,}   Fraud: {cls['fraud']:,}")
print(f"Fraud percentage: {cls['fraud_pct']}%")
print(f"Normal-to-fraud ratio: {cls['normal_per_fraud']} : 1")
print(f"Accuracy of a model that always predicts 'normal': {cls['normal_pct']}%  (why accuracy alone is misleading)")
eda.plot_class_distribution(df, save_to=FIG_DIR / "class_distribution.png");"""),
    md("## 4. Missing values"),
    code("""missing = eda.compute_missing(df)
print("Total missing values:", missing["total_missing"])
print("Rows with any missing value:", missing["rows_with_any_missing"])
display(df.isna().sum().rename("missing").to_frame().T)"""),
    md("## 5. Amount distribution"),
    code("""amt = eda.compute_amount_stats(df)
display(pd.DataFrame({k: amt[k] for k in ("overall", "normal", "fraud")}))
print(f"Skewness: {amt['skewness']:.2f}")
print(f"Rows with Amount = 0: {amt['zero_amount_rows']:,}  (fraud: {amt['zero_amount_fraud_rows']})")
eda.plot_amount_distribution(df, save_to=FIG_DIR / "amount_distribution.png");"""),
    md("""## 6. Time distribution
`Time` is the number of seconds since the first transaction in the dataset (it spans about 48 hours); it is not a clock time."""),
    code("""tm = eda.compute_time_stats(df, n_bins=8)
print(f"Span: {tm['span_hours']} hours")
display(pd.DataFrame(tm["bins"]))
eda.plot_time_distribution(df, save_to=FIG_DIR / "time_distribution.png");"""),
    md("## 7. Feature distributions (V1-V28) and descriptive class separation"),
    code("""eda.plot_feature_distributions(df, save_to=FIG_DIR / "feature_distributions.png");"""),
    code("""sep = eda.compute_feature_separation(df)
print("Standardised mean difference = (mean fraud - mean normal) / pooled std   [descriptive only - not a model]")
display(sep.head(10))
eda.plot_feature_separation(df, save_to=FIG_DIR / "feature_separation.png");"""),
    md("## 8. Correlation analysis"),
    code("""corr = eda.compute_correlations(df)
print("Strongest correlations with Class:", corr["top_with_class"])
print(f"Max |correlation| between any two V1-V28 features: {corr['max_abs_corr_among_v_features']:.2e}")
print("Strongest feature-to-feature correlations:")
display(pd.DataFrame(corr["top_feature_pairs"]))
eda.plot_correlation_heatmap(df, save_to=FIG_DIR / "correlation_heatmap.png");"""),
    md("""## 9. Outlier analysis
Tukey fences (1.5 x IQR). Outliers are **reported, not removed**: in fraud detection the unusual transactions are often the ones we are looking for."""),
    code("""out = eda.compute_outliers(df)
print(f"Mean outlier rate per feature - normal: {out['outlier_pct_normal'].mean():.2f}%   fraud: {out['outlier_pct_fraud'].mean():.2f}%")
display(out.sort_values("outlier_pct_fraud", ascending=False).head(10))
eda.plot_outliers(df, save_to=FIG_DIR / "outliers.png");"""),
    md("""## 10. Duplicate analysis
Duplicates are **reported only - nothing is deleted**. Identical *feature* records (Class excluded) define groups that the splitter keeps inside a single split."""),
    code("""dup = eda.compute_duplicates(df)
print(f"Exact duplicate rows (after first occurrence): {dup['duplicate_rows']:,} ({dup['duplicate_pct']}%)")
print(f"  normal: {dup['duplicates_normal']:,}   fraud: {dup['duplicates_fraud']}")
print(f"  = {dup['normal_removed_pct_of_all_normal']}% of all normal rows and {dup['fraud_removed_pct_of_all_fraud']}% of all fraud rows")
print(f"Distinct feature records: {dup['distinct_feature_records']:,}")
print(f"Groups with >1 identical row: {dup['groups_with_multiple_rows']} ({dup['rows_in_multi_row_groups']:,} rows), largest group: {dup['largest_group_size']} rows")
print(f"Identical-feature groups with conflicting labels: {dup['groups_with_conflicting_labels']}")
print(f"Fraud rate: {cls['fraud_pct']}% with duplicates -> {dup['fraud_rate_after_removal_pct']}% if they were removed")
eda.plot_duplicates(df, save_to=FIG_DIR / "duplicates.png");"""),
    md("""## 11. Preview of the group-aware split
The split itself is produced by `python scripts/prepare_data.py` (see `src/preprocessing/splitting.py`). Here we only display its saved result, if it exists."""),
    code("""meta_path = PROJECT_ROOT / "data" / "processed" / "split_metadata.json"
if meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for scenario in ("A_keep_all", "B_dedup"):
        print(f"Scenario {scenario}: {meta['scenarios'][scenario]}")
        display(pd.DataFrame(meta["split_summary"][scenario]["splits"]).T)
    v = meta["verification"]
    print("Groups crossing splits:", v["groups_crossing_splits"],
          "| identical feature records shared between splits:", v["identical_feature_records_shared_between_splits"],
          "| stratification OK:", v["stratification_ok"])
else:
    print("No split yet - run: python scripts/prepare_data.py")"""),
    md("## 12. Integrity check - the raw CSV was not modified"),
    code("""sha_after = file_sha256(csv_path)
print("SHA-256 before:", sha_before)
print("SHA-256 after :", sha_after)
print("Raw CSV unchanged:", sha_before == sha_after)"""),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-execute", action="store_true", help="only write the notebook, do not run it")
    args = parser.parse_args()

    if sys.platform == "win32":  # avoids a harmless ZMQ/Proactor event-loop warning on Windows
        import asyncio

        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    nb = new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_execute:
        from nbclient import NotebookClient

        print("Executing notebook (this takes about a minute) ...")
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}}).execute()

    nbformat.write(nb, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
