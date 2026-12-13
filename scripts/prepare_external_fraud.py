"""Prepare the external fraud dataset for a future independent ML engine (D5.1).

Usage (project root, PowerShell):

    python scripts/prepare_external_fraud.py
    python scripts/prepare_external_fraud.py --validation-fraction 0.15 --rare-min-count 50

Reads ``data/raw/external/fraudTrain.csv`` and ``fraudTest.csv`` in chunks.
Writes artefacts under ``data/processed/external_fraud/``.
Does **not** train any model. Does **not** modify ULB artefacts or source CSVs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.report import file_sha256  # noqa: E402
from src.external_fraud.constants import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RARE_MIN_COUNT,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VALIDATION_FRACTION,
)
from src.external_fraud.prepare import run_external_preparation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN_CSV, help="fraudTrain.csv path")
    parser.add_argument("--test", default=DEFAULT_TEST_CSV, help="fraudTest.csv path")
    parser.add_argument("--out", default=DEFAULT_OUTPUT_DIR, help="output directory")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
        help="chronological share of fraudTrain reserved for validation",
    )
    parser.add_argument(
        "--rare-min-count",
        type=int,
        default=DEFAULT_RARE_MIN_COUNT,
        help="min train count before merchant/job collapse to __RARE__",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.is_file() or not test_path.is_file():
        print("ERROR: source CSV missing", file=sys.stderr)
        return 1

    sha_train = file_sha256(train_path)
    sha_test = file_sha256(test_path)
    print(f"fraudTrain SHA-256: {sha_train}")
    print(f"fraudTest  SHA-256: {sha_test}")

    started = time.time()
    result = run_external_preparation(
        train_csv=train_path,
        test_csv=test_path,
        output_dir=args.out,
        validation_fraction=args.validation_fraction,
        rare_min_count=args.rare_min_count,
        chunk_size=args.chunk_size,
    )
    elapsed = time.time() - started

    rows = result["rows"]
    split = result["split_metadata"]
    print(f"Prepared in {elapsed:.1f}s → {result['output_dir']}")
    print(
        f"Rows: train={rows['train']:,}  validation={rows['validation']:,}  "
        f"test={rows['test']:,}"
    )
    print(f"Validation start: {split['validation_start']}")
    print(
        "Date ranges: "
        f"train {split['date_ranges']['train']} | "
        f"val {split['date_ranges']['validation']} | "
        f"test {split['date_ranges']['test']}"
    )
    print(
        "Fraud rates: "
        f"train={split['fraud_rates']['train']:.6f}  "
        f"val={split['fraud_rates']['validation']:.6f}  "
        f"test={split['fraud_rates']['test']:.6f}"
    )

    if file_sha256(train_path) != sha_train or file_sha256(test_path) != sha_test:
        print("ERROR: source CSV modified", file=sys.stderr)
        return 2
    print("Source CSVs unchanged (SHA-256 match).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
