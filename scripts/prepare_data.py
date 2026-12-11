"""Split the ULB dataset (group-aware, stratified) and fit preprocessing pipelines.

Usage (project root, PowerShell):

    python scripts/prepare_data.py
    python scripts/prepare_data.py --seed 42 --method cumulative

Writes to data/processed/ and reports/. The raw CSV is only read (its SHA-256 is
checked before and after). No machine learning model is trained here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.data.loader import load_dataset, resolve_dataset_path  # noqa: E402
from src.data.report import file_sha256  # noqa: E402
from src.data.schema import DatasetError  # noqa: E402
from src.preprocessing.prepare import run_preparation  # noqa: E402
from src.preprocessing.splitting import DEFAULT_FRACTIONS, SPLIT_NAMES  # noqa: E402


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", default=None, help="CSV path (default: DATASET_PATH)")
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--method", choices=["cumulative", "sgkf"], default="cumulative")
    parser.add_argument("--out", default=str(settings.processed_data_dir), help="output folder")
    args = parser.parse_args()

    csv_path = resolve_dataset_path(args.path)
    try:
        hash_before = file_sha256(csv_path) if csv_path.is_file() else None
        df = load_dataset(csv_path)
    except DatasetError as exc:
        print(f"\nDATASET ERROR\n{exc}", file=sys.stderr)
        return 1

    start = time.time()
    meta = run_preparation(
        df, args.out, seed=args.seed, fractions=DEFAULT_FRACTIONS, method=args.method, source_path=csv_path
    )
    elapsed = time.time() - start
    unchanged = file_sha256(csv_path) == hash_before

    v = meta["verification"]
    print(f"Split method: {meta['split_method']}   seed: {meta['random_seed']}   ({elapsed:.1f}s)")
    g = meta["split_summary"]["groups"]
    print(
        f"Duplicate groups: {g['n_groups_with_multiple_rows']} groups with >1 identical row "
        f"({g['rows_in_multi_row_groups']} rows, largest group {g['largest_group_size']}); "
        f"{g['n_groups']:,} distinct feature records in total"
    )
    for scenario in meta["split_summary"]:
        if scenario not in meta["scenarios"]:
            continue
        print(f"\nScenario {scenario}: {meta['scenarios'][scenario]}")
        print(f"  {'split':<11}{'rows':>9}{'normal':>9}{'fraud':>7}{'fraud %':>9}")
        for split in (*SPLIT_NAMES, "total"):
            s = meta["split_summary"][scenario]["splits"].get(split) or meta["split_summary"][scenario]["total"]
            print(f"  {split:<11}{s['rows']:>9,}{s['normal']:>9,}{s['fraud']:>7}{s['fraud_pct']:>9.4f}")
    rem = meta["split_summary"]["scenario_B_removed_rows"]
    print("\nRows removed by scenario B (exact duplicates):")
    for split in (*SPLIT_NAMES, "total"):
        r = rem[split]
        print(f"  {split:<11} removed {r['removed_rows']:>5}  (normal {r['removed_normal']}, fraud {r['removed_fraud']})")

    print("\nVerification:")
    print(f"  all rows assigned exactly once        : {v['all_rows_assigned']}")
    print(f"  groups crossing splits                : {v['groups_crossing_splits']}")
    print(f"  identical feature records shared      : {v['identical_feature_records_shared_between_splits']}  (independent hash check)")
    print(f"  stratification within tolerance       : {v['stratification_ok']}")
    for lim in v["limitations"]:
        print(f"  LIMITATION: {lim}")
    print(f"  PASSED (hard checks)                  : {v['passed']}")
    print(f"\nFitted {len(meta['preprocessors'])} preprocessors on TRAINING rows only; artifacts in {args.out}")
    print(f"Raw CSV unchanged: {unchanged}")
    return 0 if v["passed"] and unchanged else 2


if __name__ == "__main__":
    sys.exit(main())
