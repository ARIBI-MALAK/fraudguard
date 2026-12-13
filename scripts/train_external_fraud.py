"""Train and compare External Fraud models (D5.2).

Usage (project root):

    python scripts/train_external_fraud.py
    python scripts/train_external_fraud.py --skip-test

Reads ``data/processed/external_fraud/`` only.
Writes ``models/external_fraud/`` (never touches ULB ``fraud_model.joblib``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.report import file_sha256  # noqa: E402
from src.external_fraud.train_run import run_external_training  # noqa: E402
from src.external_fraud.training_constants import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SEED,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--processed", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--out", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Stop after Validation selection (do not score test holdout)",
    )
    args = parser.parse_args()

    ulb_model = Path("models/fraud_model.joblib")
    ulb_meta = Path("models/model_metadata.json")
    sha_model = file_sha256(ulb_model) if ulb_model.is_file() else None
    sha_meta = file_sha256(ulb_meta) if ulb_meta.is_file() else None

    result = run_external_training(
        processed_dir=args.processed,
        model_dir=args.out,
        seed=args.seed,
        skip_test=args.skip_test,
    )

    sel = result["selection"]
    print("\n=== D5.2 selection (Validation) ===")
    print(f"Selected: {sel['selected_experiment_id']}")
    print(f"PR-AUC={sel['validation_metrics']['pr_auc']:.6f}  "
          f"F2={sel['validation_metrics']['f2']:.6f}  "
          f"P={sel['validation_metrics']['precision']:.6f}  "
          f"R={sel['validation_metrics']['recall']:.6f}")
    print(f"Threshold={sel['threshold']:.6f} (criterion={sel['threshold_criterion']})")
    if result["test_metrics"] is not None:
        tm = result["test_metrics"]["metrics"]
        print("\n=== Final Test (single use) ===")
        print(f"PR-AUC={tm['pr_auc']:.6f}  F2={tm['f2']:.6f}  "
              f"P={tm['precision']:.6f}  R={tm['recall']:.6f}  "
              f"FP={tm['fp']} FN={tm['fn']}")

    if ulb_model.is_file() and file_sha256(ulb_model) != sha_model:
        print("ERROR: ULB fraud_model.joblib changed", file=sys.stderr)
        return 2
    if ulb_meta.is_file() and file_sha256(ulb_meta) != sha_meta:
        print("ERROR: ULB model_metadata.json changed", file=sys.stderr)
        return 2
    print("\nULB artefacts unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
