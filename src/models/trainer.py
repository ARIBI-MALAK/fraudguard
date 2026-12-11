"""Train candidates, select thresholds on validation, and track everything in MLflow.

This is the *selection stage*. Allowed data: training (fit) and validation (hyper-parameter
choice, threshold, model ranking). The test split is never loaded here - see
``src.models.data``. Test metrics are added later by ``scripts/evaluate.py``.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import mlflow
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import compute_metrics
from src.evaluation.plots import plot_confusion_matrix, plot_feature_importance, plot_precision_recall_curves, plot_threshold_study
from src.evaluation.thresholds import ThresholdResult, select_threshold, threshold_study
from src.explainability.importance import native_importance
from src.models import tracking
from src.models.data import ExperimentData, load_experiment_data
from src.models.factory import build_estimator, fit_estimator, resample_training_data
from src.models.scoring import get_scores
from src.models.specs import (
    FAMILIES,
    STRATEGY_CLASS_WEIGHT,
    STRATEGY_NONE,
    STRATEGY_SMOTE,
    SUPERVISED_FAMILIES,
    ModelSpec,
    candidate_specs,
    features_label,
    run_name,
    scenario_label,
)
from src.preprocessing.features import FEATURE_CONFIGS, get_feature_columns
from src.preprocessing.splitting import SCENARIOS


@dataclass
class CandidateResult:
    """Everything produced by training one candidate (selection stage: no test data)."""

    spec: ModelSpec
    scenario: str
    feature_config: str
    seed: int
    pipeline: Pipeline                      # fitted preprocessor + model; takes RAW features
    threshold: ThresholdResult
    metrics: dict[str, dict[str, Any]]      # keys: train, val, val_common
    weighting: dict[str, Any]
    resampling: dict[str, Any]
    fit_seconds: float
    sizes: dict[str, int]
    val_scores: np.ndarray = field(repr=False)
    y_val: np.ndarray = field(repr=False)
    val_common_scores: np.ndarray = field(repr=False)
    y_val_common: np.ndarray = field(repr=False)
    run_id: str | None = None
    model_uri: str | None = None

    @property
    def val_pr_auc(self) -> float:
        return float(self.metrics["val"]["pr_auc"])

    @property
    def model(self) -> Any:
        return self.pipeline.steps[-1][1]


def train_candidate(
    spec: ModelSpec,
    data: ExperimentData,
    seed: int = 42,
    n_jobs: int = -1,
    threshold_criterion: str = "f2",
) -> CandidateResult:
    """Fit one candidate on the TRAINING split, pick its threshold on VALIDATION, score everything.

    * Class weights / ``scale_pos_weight`` come from the training labels only.
    * SMOTE (if requested) is applied to the training data only.
    * Isolation Forest is fitted without labels.
    """
    X_train, y_train, resample_info = resample_training_data(data.X_train, data.y_train, spec.strategy, seed)
    estimator, weighting = build_estimator(spec, data.y_train, seed, n_jobs=n_jobs)

    start = time.perf_counter()
    fit_estimator(spec, estimator, X_train, y_train)
    fit_seconds = time.perf_counter() - start

    train_scores = get_scores(estimator, data.X_train)   # evaluated on the ORIGINAL (un-resampled) training rows
    val_scores = get_scores(estimator, data.X_val)
    common_scores = get_scores(estimator, data.X_val_common)
    y_val = data.y_val.to_numpy()

    threshold = select_threshold(y_val, val_scores, criterion=threshold_criterion)  # validation only
    t = threshold.threshold
    metrics = {
        "train": compute_metrics(data.y_train.to_numpy(), train_scores, t),
        "val": compute_metrics(y_val, val_scores, t),
        "val_common": compute_metrics(data.y_val_common.to_numpy(), common_scores, t),
    }
    pipeline = Pipeline([("preprocess", data.preprocessor.named_steps["preprocess"]), ("model", estimator)])
    return CandidateResult(
        spec=spec,
        scenario=data.scenario,
        feature_config=data.feature_config,
        seed=seed,
        pipeline=pipeline,
        threshold=threshold,
        metrics=metrics,
        weighting=weighting,
        resampling=resample_info,
        fit_seconds=fit_seconds,
        sizes=data.sizes,
        val_scores=val_scores,
        y_val=y_val,
        val_common_scores=common_scores,
        y_val_common=data.y_val_common.to_numpy(),
    )


# --- MLflow logging --------------------------------------------------------------------


def _run_params(result: CandidateResult, criterion: str) -> dict[str, Any]:
    spec = result.spec
    params: dict[str, Any] = {
        "model_name": spec.family,
        "model_family": spec.family,
        "config_id": spec.config_id,
        "dataset_scenario": result.scenario,
        "feature_config": result.feature_config,
        "uses_time": "Time" in get_feature_columns(result.feature_config),
        "imbalance_strategy": spec.strategy,
        "random_seed": result.seed,
        "decision_threshold": result.threshold.threshold,
        "threshold_criterion": criterion,
        "threshold_selected_on": "validation",
        "n_train_rows": result.sizes["n_train"],
        "n_train_rows_after_resampling": result.resampling["n_rows_after"],
        "n_train_fraud_after_resampling": result.resampling["n_fraud_after"],
        "n_val_rows": result.sizes["n_val"],
        "n_val_common_rows": result.sizes["n_val_common"],
    }
    # spw_power only exists for the class-weight strategy; recording it otherwise would be misleading.
    params.update({f"hp.{k}": v for k, v in spec.params.items() if not (k == "spw_power" and spec.strategy != STRATEGY_CLASS_WEIGHT)})
    params.update({k: v for k, v in result.weighting.items()})
    if result.resampling.get("resampling") == "smote":
        params["smote_sampling_strategy"] = result.resampling["smote_sampling_strategy"]
        params["smote_k_neighbors"] = result.resampling["smote_k_neighbors"]
        params["smote_applied_to"] = "training data only"
    return params


def log_candidate_run(
    result: CandidateResult,
    data: ExperimentData,
    criterion: str,
    env: dict[str, Any],
    nested: bool = True,
) -> str:
    """Create one MLflow run for a candidate: params, train/validation metrics, artifacts. Returns run_id."""
    name = run_name(result.spec, result.scenario, result.feature_config)
    with mlflow.start_run(run_name=name, nested=nested) as run:
        mlflow.set_tags(
            {
                tracking.TAG_STAGE: tracking.STAGE_SELECTION,
                "model_family": result.spec.family,
                "scenario": scenario_label(result.scenario),
                "features": features_label(result.feature_config),
                "imbalance_strategy": result.spec.strategy,
                "config_id": result.spec.config_id,
                "group_best": "false",
                "test_evaluated": "false",
            }
        )
        tracking.log_params_clean(_run_params(result, criterion))
        # Training / validation metrics (separate prefixes). No test metrics at this stage.
        tracking.log_evaluation("train", result.metrics["train"])
        tracking.log_evaluation("val", result.metrics["val"])
        tracking.log_evaluation("val_common", result.metrics["val_common"])
        tracking.log_metrics_clean(
            {
                "decision_threshold": result.threshold.threshold,
                "threshold_criterion_value": result.threshold.criterion_value,
                "fit_seconds": result.fit_seconds,
                "overfit_gap_pr_auc": result.metrics["train"]["pr_auc"] - result.metrics["val"]["pr_auc"],
            }
        )

        # Artifacts: configs + evaluation figures (validation).
        tracking.log_json(
            {
                "spec": {"family": result.spec.family, "config_id": result.spec.config_id,
                         "params": result.spec.params, "strategy": result.spec.strategy},
                "weighting": result.weighting,
                "resampling": result.resampling,
                "seed": result.seed,
                "threshold": result.threshold.to_dict(),
                "sizes": result.sizes,
                "data_used": {"fit": "train", "threshold_and_hyperparameter_selection": "validation", "test": "not used"},
            },
            "config/training_config.json",
        )
        pre_cfg = data.preprocessor_path / "preprocessing_config.json"
        if pre_cfg.exists():
            mlflow.log_artifact(str(pre_cfg), artifact_path="config")
        tracking.log_json(env, "config/environment.json")
        _log_validation_figures(result)
        return run.info.run_id


def _log_validation_figures(result: CandidateResult) -> None:
    study = threshold_study(result.y_val, result.val_scores)
    tracking.log_dataframe_csv(study, "evaluation/threshold_study_validation.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = {
            "evaluation": [
                plot_confusion_matrix(result.metrics["val"], f"Validation @ threshold {result.threshold.threshold:.4g}", tmp / "confusion_matrix_validation.png"),
                plot_precision_recall_curves([("validation", result.y_val, result.val_scores)], tmp / "pr_curve_validation.png",
                                             title="Precision-Recall (validation)",
                                             operating_points=[(result.metrics["val"]["recall"], result.metrics["val"]["precision"])]),
                plot_threshold_study(study, result.threshold.threshold, tmp / "threshold_study_validation.png"),
            ]
        }
        for artifact_dir, paths in files.items():
            for p in paths:
                mlflow.log_artifact(str(p), artifact_path=artifact_dir)


def finalize_group_best(result: CandidateResult, data: ExperimentData) -> None:
    """Mark a run as the best of its group; attach the fitted model and native importance."""
    assert result.run_id is not None
    # The logged pipeline takes RAW features (it contains the preprocessor), so the input
    # example must be raw rows too.
    result.model_uri = tracking.attach_model_to_run(result.run_id, result.pipeline, data.raw_example)
    with tracking.resume_run(result.run_id):
        mlflow.set_tag("group_best", "true")
        imp = native_importance(result.model, list(data.X_val.columns))
        if imp is not None:
            tracking.log_dataframe_csv(imp, "explainability/native_importance.csv")
            with tempfile.TemporaryDirectory() as tmp:
                path = plot_feature_importance(
                    imp, f"{result.spec.family}: native importance ({imp['kind'].iloc[0]})", Path(tmp) / "native_importance.png"
                )
                mlflow.log_artifact(str(path), artifact_path="explainability")


# --- Orchestration ---------------------------------------------------------------------


@dataclass
class SweepSummary:
    sweep_run_id: str
    n_runs: int
    group_best_run_ids: list[str]
    runs: list[dict[str, Any]]


def run_selection_sweep(
    df: pd.DataFrame,
    processed_dir: str | Path,
    scenarios: tuple[str, ...] = SCENARIOS,
    feature_configs: tuple[str, ...] | None = None,
    families: tuple[str, ...] = FAMILIES,
    seed: int = 42,
    n_jobs: int = -1,
    quick: bool = False,
    imbalance_study: bool = True,
    criterion: str = "f2",
    extra_params: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
    data_loader: Callable[..., ExperimentData] = load_experiment_data,
) -> SweepSummary:
    """Run the whole selection stage inside one parent MLflow run.

    For every (scenario, feature configuration) and every model family the grid is trained,
    the best candidate (highest VALIDATION PR-AUC) is marked ``group_best`` and its model is
    stored. For Random Forest and XGBoost the imbalance study then re-trains the best
    hyper-parameters with ``none`` and ``smote`` strategies.
    """
    feature_configs = feature_configs or tuple(FEATURE_CONFIGS)
    env = tracking.environment_info()
    runs: list[dict[str, Any]] = []
    best_ids: list[str] = []

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    with mlflow.start_run(run_name=f"selection sweep {stamp}", tags={tracking.TAG_SWEEP: tracking.STAGE_SELECTION}) as parent:
        tracking.log_params_clean(
            {"seed": seed, "quick_mode": quick, "families": list(families), "scenarios": list(scenarios),
             "feature_configs": list(feature_configs), "threshold_criterion": criterion,
             "imbalance_study": imbalance_study, **(extra_params or {})}
        )
        tracking.log_json(env, "environment.json")

        def record(result: CandidateResult, group: str) -> None:
            runs.append(
                {
                    "run_id": result.run_id, "name": run_name(result.spec, result.scenario, result.feature_config),
                    "family": result.spec.family, "scenario": result.scenario, "feature_config": result.feature_config,
                    "strategy": result.spec.strategy, "config_id": result.spec.config_id, "group": group,
                    "val_pr_auc": result.val_pr_auc, "threshold": result.threshold.threshold,
                }
            )

        for scenario in scenarios:
            for feature_config in feature_configs:
                data = data_loader(df, processed_dir, scenario, feature_config)
                log(f"\n=== scenario {scenario} | {feature_config} | train={data.sizes['n_train']:,} "
                    f"(fraud {data.sizes['n_train_fraud']}) val={data.sizes['n_val']:,} (fraud {data.sizes['n_val_fraud']})")
                best_by_family: dict[str, CandidateResult] = {}

                for family in families:
                    group_best: CandidateResult | None = None
                    for spec in candidate_specs(family, quick=quick):
                        result = train_candidate(spec, data, seed=seed, n_jobs=n_jobs, threshold_criterion=criterion)
                        result.run_id = log_candidate_run(result, data, criterion, env)
                        record(result, f"{family}|{spec.strategy}")
                        log(f"  {run_name(spec, scenario, feature_config):<62} val PR-AUC={result.val_pr_auc:.4f} "
                            f"P={result.metrics['val']['precision']:.3f} R={result.metrics['val']['recall']:.3f} "
                            f"thr={result.threshold.threshold:.4g} fit={result.fit_seconds:.0f}s")
                        if group_best is None or result.val_pr_auc > group_best.val_pr_auc:
                            group_best = result
                    assert group_best is not None
                    finalize_group_best(group_best, data)
                    best_ids.append(group_best.run_id)  # type: ignore[arg-type]
                    best_by_family[family] = group_best

                if imbalance_study:
                    for family in SUPERVISED_FAMILIES:
                        if family not in best_by_family:
                            continue
                        base_spec = best_by_family[family].spec
                        for strategy in (STRATEGY_NONE, STRATEGY_SMOTE):
                            spec = base_spec.with_strategy(strategy)
                            result = train_candidate(spec, data, seed=seed, n_jobs=n_jobs, threshold_criterion=criterion)
                            result.run_id = log_candidate_run(result, data, criterion, env)
                            record(result, f"{family}|{strategy}")
                            finalize_group_best(result, data)
                            best_ids.append(result.run_id)  # type: ignore[arg-type]
                            log(f"  [imbalance study] {run_name(spec, scenario, feature_config):<53} val PR-AUC={result.val_pr_auc:.4f} "
                                f"P={result.metrics['val']['precision']:.3f} R={result.metrics['val']['recall']:.3f}")

        mlflow.log_metric("n_runs", len(runs))
        return SweepSummary(parent.info.run_id, len(runs), best_ids, runs)
