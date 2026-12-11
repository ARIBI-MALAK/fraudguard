"""Inspect the ULB dataset and write a data quality report to ``reports/``.

Usage (from the project root, PowerShell):

    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --path data/raw/creditcard.csv

Outputs:
    reports/data_quality_report.md
    reports/data_quality_report.json

The CSV is only read, never modified. Its SHA-256 is computed before and after
loading to prove that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make "src" importable when running the script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.data.loader import load_dataset, resolve_dataset_path  # noqa: E402
from src.data.report import build_report, file_sha256, render_markdown  # noqa: E402
from src.data.schema import DatasetError, DatasetSchemaError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the ULB dataset and write a quality report.")
    parser.add_argument("--path", default=None, help="CSV path (default: DATASET_PATH / data/raw/creditcard.csv)")
    args = parser.parse_args()

    csv_path = resolve_dataset_path(args.path)
    print(f"Dataset: {csv_path}")

    try:
        hash_before = file_sha256(csv_path) if csv_path.is_file() else None
        df = load_dataset(csv_path)  # raises clear errors if missing / invalid
    except DatasetSchemaError as exc:
        print(f"\nINVALID DATASET\n{exc}", file=sys.stderr)
        return 2
    except DatasetError as exc:
        print(f"\nDATASET ERROR\n{exc}", file=sys.stderr)
        return 1

    report = build_report(df, source_path=csv_path)
    hash_after = file_sha256(csv_path)
    unchanged = hash_before == hash_after
    report["source"]["unchanged_during_inspection"] = unchanged

    reports_dir = get_settings().reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "data_quality_report.md"
    json_path = reports_dir / "data_quality_report.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    q = report["quality"]
    s = q["stats"]
    print("\n=== Data quality summary (computed from the CSV) ===")
    print(f"Rows x columns      : {report['shape']['rows']:,} x {report['shape']['columns']}")
    print(f"Schema valid        : {q['is_valid']}")
    print(f"Missing values      : {s['missing_values_total']}")
    print(f"Duplicate rows      : {s['duplicate_rows']:,} ({s['duplicate_rows_pct']}%) - NOT removed")
    if "class_counts" in s:
        print(f"Class 0 (normal)    : {s['class_counts']['0']:,}")
        print(f"Class 1 (fraud)     : {s['class_counts']['1']:,}")
        print(f"Fraud rate          : {s['fraud_rate_pct']}%")
    print(f"Warnings / errors   : {len(report['quality']['issues'])} issue(s)")
    for issue in q["issues"]:
        print(f"  - [{issue['severity']}] {issue['code']}: {issue['message']}")
    print(f"SHA-256             : {report['source']['sha256']}")
    print(f"CSV unchanged       : {unchanged}")
    print(f"\nReport written to:\n  {md_path}\n  {json_path}")
    return 0 if q["is_valid"] and unchanged else 2


if __name__ == "__main__":
    sys.exit(main())
