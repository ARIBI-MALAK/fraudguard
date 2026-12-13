"""Orchestrate D5.2 External Fraud training: 4 sequential experiments + final test."""

from __future__ import annotations

import gc
import json
import platform
import sys
import time
import traceback
import tracemalloc
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

from src.data.report import file_sha256
from src.evaluation.metrics import compute_metrics
from src.evaluation.thresholds import select_threshold, threshold_study
from src.external_fraud.training_constants import (
    COMPARISON_FILE,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SEED,
    EXPERIMENT_IDS,
    FAIRNESS_FILE,
    FINAL_METADATA_FILE,
    FINAL_MODEL_FILE,
    RESOURCE_FILE,
    RF_PARAMS,
    SELECTION_FILE,
    TEST_METRICS_FILE,
    THRESHOLD_CRITERION,
    XGB_PARAMS,
)
from src.external_fraud.training_data import ExternalTrainingData, load_external_training_data, matrix_float32
from src.external_fraud.training_fairness import fairness_report_for_experiment
from src.external_fraud.training_models import (
    build_random_forest,
    build_xgboost,
    experiment_spec,
    predict_scores,
)

try:
    import xgboost as xgb_lib

    XGB_VERSION = getattr(xgb_lib, "__version__", "unknown")
except Exception:  # pragma: no cover
    XGB_VERSION = "unavailable"


@dataclass
class ExperimentResult:
    experiment_id: str
    family: str
    feature_set: str
    status: str  # success | failed
    feature_columns: list[str] = field(default_factory=list)
    n_features: int = 0
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    imbalance: dict[str, Any] = field(default_factory=dict)
    threshold: dict[str, Any] = field(default_factory=dict)
    metrics_validation: dict[str, Any] = field(default_factory=dict)
    metrics_train: dict[str, Any] = field(default_factory=dict)
    threshold_study_top: list[dict[str, Any]] = field(default_factory=list)
    fit_seconds: float = 0.0
    peak_memory_mib: float = 0.0
    error: str | None = None
    reduced_config_suggestion: str | None = None
    model_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _peak_mib() -> float:
    current, peak = tracemalloc.get_traced_memory()
    _ = current
    return peak / (1024 * 1024)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _ulb_hashes() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in ("fraud_model.joblib", "model_metadata.json"):
        p = Path("models") / name
        out[name] = file_sha256(p) if p.is_file() else None
    return out


def run_one_experiment(
    experiment_id: str,
    data: ExternalTrainingData,
    model_dir: Path,
    seed: int = DEFAULT_SEED,
) -> tuple[ExperimentResult, Any | None]:
    """Fit one config on train, select threshold on validation. Never touches test."""
    spec = experiment_spec(experiment_id)
    feature_set = spec["feature_set"]
    family = spec["family"]
    columns = (
        data.feature_columns_full
        if feature_set == "FULL"
        else data.feature_columns_no_age_gender
    )
    result = ExperimentResult(
        experiment_id=experiment_id,
        family=family,
        feature_set=feature_set,
        status="failed",
        feature_columns=list(columns),
        n_features=len(columns),
    )

    tracemalloc.start()
    model = None
    try:
        X_train = matrix_float32(data.X_train, columns)
        y_train = data.y_train
        X_val = matrix_float32(data.X_val, columns)
        y_val = data.y_val

        spw = data.scale_pos_weight
        if family == "xgboost":
            model = build_xgboost(scale_pos_weight=spw, seed=seed)
            result.hyperparameters = {
                **{k: getattr(model, k, XGB_PARAMS.get(k)) for k in XGB_PARAMS},
                "scale_pos_weight": spw,
            }
            result.imbalance = {
                "strategy": "scale_pos_weight",
                "scale_pos_weight": spw,
                "n_pos_train": int(y_train.sum()),
                "n_neg_train": int(len(y_train) - y_train.sum()),
                "computed_from": "train_labels_only",
            }
        else:
            model = build_random_forest(seed=seed)
            result.hyperparameters = {k: getattr(model, k, RF_PARAMS.get(k)) for k in RF_PARAMS}
            result.imbalance = {
                "strategy": "class_weight=balanced",
                "class_weight": "balanced",
                "n_pos_train": int(y_train.sum()),
                "n_neg_train": int(len(y_train) - y_train.sum()),
                "computed_from": "train_labels_only",
            }

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        result.fit_seconds = time.perf_counter() - t0

        train_scores = predict_scores(model, X_train)
        val_scores = predict_scores(model, X_val)

        thr = select_threshold(y_val, val_scores, criterion=THRESHOLD_CRITERION)
        result.threshold = thr.to_dict()
        result.threshold["score_note"] = (
            "Scores are predict_proba[:,1] — not demonstrated calibrated probabilities."
        )

        result.metrics_validation = compute_metrics(y_val, val_scores, thr.threshold)
        result.metrics_train = compute_metrics(y_train, train_scores, thr.threshold)

        study = threshold_study(y_val, val_scores, n_points=25)
        # Keep a compact top-by-F2 sample for the report.
        top = study.sort_values("f2", ascending=False).head(5)
        result.threshold_study_top = top.to_dict(orient="records")

        exp_path = model_dir / "experiments" / f"{experiment_id}.joblib"
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "feature_columns": columns,
                "threshold": thr.threshold,
                "experiment_id": experiment_id,
            },
            exp_path,
        )
        result.model_path = str(exp_path).replace("\\", "/")
        result.status = "success"
        result.peak_memory_mib = _peak_mib()

        # Free large arrays before returning (model kept for selection phase separately).
        del X_train, X_val, train_scores, val_scores
        gc.collect()
        return result, model

    except MemoryError as exc:
        result.status = "failed"
        result.error = f"MemoryError: {exc}"
        result.reduced_config_suggestion = (
            "Retry with n_estimators halved, max_depth reduced, n_jobs=1, "
            "and/or train on a chronological subsample of train rows."
        )
        result.peak_memory_mib = _peak_mib()
        return result, None
    except Exception as exc:  # noqa: BLE001 — record and continue other experiments
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
        if "memory" in str(exc).lower() or "Unable to allocate" in str(exc):
            result.reduced_config_suggestion = (
                "Resource-related failure: reduce n_estimators/max_depth/n_jobs "
                "or enable float32-only path with smaller RF forest."
            )
        result.peak_memory_mib = _peak_mib()
        return result, None
    finally:
        tracemalloc.stop()
        gc.collect()


def select_final_configuration(results: list[ExperimentResult]) -> dict[str, Any]:
    """Pick the best successful experiment on Validation (PR-AUC primary, then F2, FP)."""
    successful = [r for r in results if r.status == "success"]
    if not successful:
        raise RuntimeError("No successful experiment to select from")

    def key(r: ExperimentResult) -> tuple[float, float, float, float]:
        m = r.metrics_validation
        # Higher PR-AUC, F2, recall better; fewer FP better → negate FP
        return (
            float(m.get("pr_auc", float("-inf"))),
            float(m.get("f2", float("-inf"))),
            float(m.get("recall", float("-inf"))),
            -float(m.get("fp", float("inf"))),
        )

    ranked = sorted(successful, key=key, reverse=True)
    winner = ranked[0]
    runners = [
        {
            "experiment_id": r.experiment_id,
            "pr_auc": r.metrics_validation.get("pr_auc"),
            "f2": r.metrics_validation.get("f2"),
            "precision": r.metrics_validation.get("precision"),
            "recall": r.metrics_validation.get("recall"),
            "fp": r.metrics_validation.get("fp"),
        }
        for r in ranked
    ]
    justification = (
        f"{winner.experiment_id} selected on Validation by primary metric PR-AUC="
        f"{winner.metrics_validation['pr_auc']:.6f}, with F2="
        f"{winner.metrics_validation['f2']:.6f}, Precision="
        f"{winner.metrics_validation['precision']:.6f}, Recall="
        f"{winner.metrics_validation['recall']:.6f}, FP="
        f"{winner.metrics_validation['fp']}. "
        "Decision is measurement-driven (not family-default). "
        "Threshold frozen from Validation before any Test evaluation."
    )
    return {
        "selected_experiment_id": winner.experiment_id,
        "family": winner.family,
        "feature_set": winner.feature_set,
        "feature_columns": winner.feature_columns,
        "n_features": winner.n_features,
        "threshold": winner.threshold["threshold"],
        "threshold_criterion": THRESHOLD_CRITERION,
        "validation_metrics": winner.metrics_validation,
        "ranking": runners,
        "justification": justification,
        "selected_before_test": True,
    }


def evaluate_final_on_test(
    *,
    model: Any,
    feature_columns: list[str],
    threshold: float,
    data: ExternalTrainingData,
) -> dict[str, Any]:
    """Single final evaluation on the holdout test set."""
    X_test = matrix_float32(data.X_test, feature_columns)
    scores = predict_scores(model, X_test)
    metrics = compute_metrics(data.y_test, scores, threshold)
    del X_test, scores
    gc.collect()
    return {
        "split": "test",
        "n": int(len(data.y_test)),
        "threshold": float(threshold),
        "threshold_source": "validation_frozen",
        "score_note": "predict_proba[:,1] — not demonstrated calibrated probabilities",
        "metrics": metrics,
        "evaluated_once": True,
        "no_retrain_after_test": True,
    }


def run_external_training(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    seed: int = DEFAULT_SEED,
    skip_test: bool = False,
) -> dict[str, Any]:
    """Run all D5.2 experiments sequentially and optionally the final test evaluation."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ulb_before = _ulb_hashes()

    data = load_external_training_data(processed_dir)
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "xgboost": XGB_VERSION,
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    results: list[ExperimentResult] = []
    models: dict[str, Any] = {}
    resources: list[dict[str, Any]] = []

    for experiment_id in EXPERIMENT_IDS:
        print(f"[D5.2] Training {experiment_id} …", flush=True)
        res, model = run_one_experiment(experiment_id, data, out_dir, seed=seed)
        results.append(res)
        resources.append(
            {
                "experiment_id": experiment_id,
                "status": res.status,
                "fit_seconds": res.fit_seconds,
                "peak_tracemalloc_mib": res.peak_memory_mib,
                "error": res.error,
                "reduced_config_suggestion": res.reduced_config_suggestion,
            }
        )
        if model is not None:
            models[experiment_id] = model
        _write_json(out_dir / "experiments" / f"{experiment_id}_metrics.json", res.to_dict())
        print(
            f"[D5.2] {experiment_id}: {res.status} "
            f"fit={res.fit_seconds:.1f}s peak≈{res.peak_memory_mib:.1f}MiB",
            flush=True,
        )
        gc.collect()

    comparison = {
        "environment": env,
        "experiments": [r.to_dict() for r in results],
        "primary_metric": "pr_auc",
        "secondary_operational": ["f2", "recall", "precision", "fp"],
    }
    _write_json(out_dir / COMPARISON_FILE, comparison)
    _write_json(out_dir / RESOURCE_FILE, {"runs": resources, "environment": env})

    selection = select_final_configuration(results)
    _write_json(out_dir / SELECTION_FILE, selection)

    # Fairness on validation for successful runs (using FULL demographic columns for groups).
    fairness_payload: dict[str, Any] = {"split": "validation_only", "experiments": {}}
    for res in results:
        if res.status != "success" or res.experiment_id not in models:
            continue
        cols = res.feature_columns
        X_val = matrix_float32(data.X_val, cols)
        scores = predict_scores(models[res.experiment_id], X_val)
        thr = float(res.threshold["threshold"])
        fairness_payload["experiments"][res.experiment_id] = fairness_report_for_experiment(
            experiment_id=res.experiment_id,
            feature_set=res.feature_set,
            X_val_full=data.X_val,
            y_val=data.y_val,
            scores_val=scores,
            threshold=thr,
        )
        del X_val, scores
        gc.collect()
    _write_json(out_dir / FAIRNESS_FILE, fairness_payload)

    selected_id = selection["selected_experiment_id"]
    final_model = models[selected_id]
    final_path = out_dir / FINAL_MODEL_FILE
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": selection["feature_columns"],
            "threshold": selection["threshold"],
            "experiment_id": selected_id,
            "encoding_version": data.feature_manifest.get("encoding_version"),
        },
        final_path,
    )

    test_metrics: dict[str, Any] | None = None
    if not skip_test:
        print(f"[D5.2] Final test evaluation with frozen {selected_id} …", flush=True)
        test_metrics = evaluate_final_on_test(
            model=final_model,
            feature_columns=selection["feature_columns"],
            threshold=float(selection["threshold"]),
            data=data,
        )
        _write_json(out_dir / TEST_METRICS_FILE, test_metrics)

    metadata = {
        "engine": "external_fraud",
        "isolated_from_ulb": True,
        "encoding_version": data.feature_manifest.get("encoding_version"),
        "selected_experiment_id": selected_id,
        "family": selection["family"],
        "feature_set": selection["feature_set"],
        "feature_columns": selection["feature_columns"],
        "n_features": selection["n_features"],
        "threshold": selection["threshold"],
        "threshold_criterion": selection["threshold_criterion"],
        "threshold_selected_on": "validation",
        "score_note": "predict_proba[:,1] — not demonstrated calibrated probabilities",
        "imbalance": next(r.imbalance for r in results if r.experiment_id == selected_id),
        "hyperparameters": next(
            r.hyperparameters for r in results if r.experiment_id == selected_id
        ),
        "validation_metrics": selection["validation_metrics"],
        "test_metrics": None if test_metrics is None else test_metrics["metrics"],
        "selection_justification": selection["justification"],
        "reproducibility": {
            "seed": seed,
            "environment": env,
            "processed_dir": str(Path(processed_dir)).replace("\\", "/"),
            "split_metadata_rows": data.split_metadata.get("rows"),
        },
        "artefacts": {
            "final_model": FINAL_MODEL_FILE,
            "comparison": COMPARISON_FILE,
            "selection": SELECTION_FILE,
            "fairness": FAIRNESS_FILE,
            "resources": RESOURCE_FILE,
            "test_metrics": TEST_METRICS_FILE if test_metrics is not None else None,
        },
        "ulb_isolation": {
            "before": ulb_before,
            "after": _ulb_hashes(),
            "unchanged": ulb_before == _ulb_hashes(),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(out_dir / FINAL_METADATA_FILE, metadata)

    # Copy feature manifest for convenience next to the model.
    _write_json(out_dir / "feature_manifest.json", data.feature_manifest)

    return {
        "model_dir": str(out_dir),
        "results": [r.to_dict() for r in results],
        "selection": selection,
        "test_metrics": test_metrics,
        "metadata": metadata,
        "fairness": fairness_payload,
        "resources": resources,
        "environment": env,
    }
