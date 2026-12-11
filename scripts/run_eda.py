"""Run the exploratory data analysis on the real dataset.

Usage (project root, PowerShell):

    python scripts/run_eda.py

Writes to reports/:
    eda_results.json            every statistic, computed from the CSV
    figures/*.png               the EDA charts
    tables/*.csv                full per-feature tables (separation, outliers)

Nothing is modified or dropped; no model is trained.
Afterwards run  python scripts/build_eda_report.py  to assemble reports/eda_report.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.data import eda  # noqa: E402
from src.data.loader import load_dataset, resolve_dataset_path  # noqa: E402
from src.data.report import file_sha256  # noqa: E402
from src.data.schema import DatasetError  # noqa: E402


def main() -> int:
    eda.use_headless_backend()
    csv_path = resolve_dataset_path()
    try:
        hash_before = file_sha256(csv_path) if csv_path.is_file() else None
        df = load_dataset(csv_path)
    except DatasetError as exc:
        print(f"\nDATASET ERROR\n{exc}", file=sys.stderr)
        return 1

    reports = get_settings().reports_dir
    figures_dir = reports / "figures"
    tables_dir = reports / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("Computing statistics ...")
    results = eda.eda_results(df)
    results["source_sha256"] = hash_before
    (reports / "eda_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    eda.compute_feature_separation(df).to_csv(tables_dir / "feature_separation.csv", index=False)
    eda.compute_outliers(df).to_csv(tables_dir / "outliers_by_feature.csv", index=False)
    eda.compute_describe(df).to_csv(tables_dir / "describe_all_columns.csv")

    for name, (plot_fn, filename) in eda.CHARTS.items():
        print(f"Plotting {name} ...")
        fig = plot_fn(df, save_to=figures_dir / filename)
        eda.plt.close(fig)

    unchanged = file_sha256(csv_path) == hash_before
    c, d = results["class"], results["duplicates"]
    print("\n=== EDA key findings (computed from the CSV) ===")
    print(f"Rows x columns          : {results['overview']['rows']:,} x {results['overview']['columns']}")
    print(f"Normal / fraud          : {c['normal']:,} / {c['fraud']:,}  (fraud {c['fraud_pct']}%, {c['normal_per_fraud']} normal per fraud)")
    print(f"Missing values          : {results['missing']['total_missing']}")
    print(f"Duplicate rows          : {d['duplicate_rows']:,} (normal {d['duplicates_normal']:,}, fraud {d['duplicates_fraud']})")
    print(f"Max |corr| among V1-V28 : {results['correlations']['max_abs_corr_among_v_features']:.2e}")
    print(f"Raw CSV unchanged       : {unchanged}")
    print(f"\nWrote {reports / 'eda_results.json'}, {len(eda.CHARTS)} figures in {figures_dir}, tables in {tables_dir}")
    return 0 if unchanged else 2


if __name__ == "__main__":
    sys.exit(main())
