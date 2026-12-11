"""Phase 4 - selection stage: train all candidates and track them in MLflow.

Usage (project root, PowerShell):

    python scripts/train.py                 # full grid: 3 models x 4 data configurations (+ imbalance study)
    python scripts/train.py --quick         # tiny models, for a smoke test only (not real results)

What it does
    * verifies the Phase-3 splits / preprocessors before any long run
    * trains Random Forest, XGBoost and Isolation Forest on each of the four data
      configurations (scenario A/B x with/without Time), using the saved splits and
      preprocessors
    * selects each decision threshold on VALIDATION data
    * logs params, train/validation metrics and artifacts to MLflow (experiment
      'Financial_Fraud_Detection', local store in mlruns/)

The TEST split is never loaded here. Next steps:
    python scripts/compare_models.py     # validation-only comparison + freeze the selection
    python scripts/evaluate.py           # one-time test evaluation, final model, registry
"""

from __future__ import annotations

import argparse
import json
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
from src.models import tracking  # noqa: E402
from src.models.data import verify_inputs  # noqa: E402
from src.models.specs import FAMILIES  # noqa: E402
from src.models.trainer import run_selection_sweep  # noqa: E402
from src.preprocessing.features import FEATURE_CONFIGS  # noqa: E402
from src.preprocessing.splitting import SCENARIOS  # noqa: E402


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test models (not real results)")
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--features", nargs="+", choices=list(FEATURE_CONFIGS), default=list(FEATURE_CONFIGS))
    parser.add_argument("--no-imbalance-study", action="store_true", help="skip the none/SMOTE comparison runs")
    parser.add_argument("--criterion", default="f2", choices=["f1", "f2", "recall_at_precision"], help="validation threshold criterion")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    csv_path = resolve_dataset_path()
    try:
        hash_before = file_sha256(csv_path)
        df = load_dataset(csv_path)
        checks = verify_inputs(df, settings.processed_data_dir, csv_path)
    except (DatasetError, FileNotFoundError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("Inputs verified:", json.dumps(checks))

    experiment_id = tracking.configure_mlflow(settings)
    print(f"MLflow tracking: {settings.mlflow_tracking_uri}  (experiment '{settings.mlflow_experiment_name}' id={experiment_id})")

    start = time.time()
    summary = run_selection_sweep(
        df,
        settings.processed_data_dir,
        scenarios=tuple(args.scenarios),
        feature_configs=tuple(args.features),
        families=tuple(args.families),
        seed=args.seed,
        n_jobs=args.n_jobs,
        quick=args.quick,
        imbalance_study=not args.no_imbalance_study,
        criterion=args.criterion,
        extra_params={"source_sha256": checks["source_sha256"], "split_seed": checks["split_seed"]},
    )
    elapsed = time.time() - start
    unchanged = file_sha256(csv_path) == hash_before

    out = settings.reports_dir / "last_training_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sweep_run_id": summary.sweep_run_id, "n_runs": summary.n_runs, "quick": args.quick,
                               "group_best_run_ids": summary.group_best_run_ids}, indent=2), encoding="utf-8")
    print(f"\nDone: {summary.n_runs} MLflow runs (+1 parent) in {elapsed / 60:.1f} min; sweep run id {summary.sweep_run_id}")
    print(f"Raw CSV unchanged: {unchanged}")
    print("Next: python scripts/compare_models.py   (MLflow UI: mlflow ui --backend-store-uri \"" + settings.mlflow_tracking_uri + "\")")
    return 0 if unchanged else 2


if __name__ == "__main__":
    sys.exit(main())
