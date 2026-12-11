"""MLflow helpers: local tracking, run logging, model logging, registry.

Tracking is fully local: a SQLite database and an artifact folder inside ``mlruns/``
(no cloud service). The SQLite backend is used because MLflow 3.x puts the plain-folder
file store in maintenance mode; it also gives us a real Model Registry.

Conventions
* Experiment name: ``Financial_Fraud_Detection``.
* Selection runs (stage=selection) record **training and validation** metrics only.
* **Test** metrics are added later - to the same runs - by ``scripts/evaluate.py`` once
  the final model and its threshold have been frozen on validation.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import Settings, get_settings
from src.evaluation.metrics import metrics_to_log

REGISTERED_MODEL_NAME = "fraud-detector"
CHAMPION_ALIAS = "champion"

TAG_STAGE = "stage"
STAGE_SELECTION = "selection"
STAGE_COMPARISON = "comparison"
TAG_SWEEP = "sweep"


def configure_mlflow(settings: Settings | None = None, tracking_uri: str | None = None,
                     experiment_name: str | None = None) -> str:
    """Point MLflow at the local store and return the experiment id (created if needed)."""
    settings = settings or get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    name = experiment_name or settings.mlflow_experiment_name

    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    settings.mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        artifact_root = (
            settings.mlflow_artifact_root if tracking_uri is None else (Path(uri.removeprefix("sqlite:///")).parent / "artifacts").as_uri()
        )
        experiment_id = client.create_experiment(name, artifact_location=artifact_root)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def environment_info() -> dict[str, Any]:
    """Library and platform versions (for reproducibility)."""
    import imblearn
    import joblib
    import shap
    import sklearn
    import xgboost

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "imbalanced_learn": imblearn.__version__,
        "shap": shap.__version__,
        "joblib": joblib.__version__,
        "mlflow": mlflow.__version__,
    }


def _clean_param(value: Any) -> str:
    return "None" if value is None else str(value)


def log_params_clean(params: Mapping[str, Any]) -> None:
    """Log params as strings (MLflow params are strings; None becomes 'None')."""
    mlflow.log_params({k: _clean_param(v) for k, v in params.items()})


def log_metrics_clean(metrics: Mapping[str, float]) -> None:
    mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and not np.isnan(v)})


def log_evaluation(prefix: str, metrics: Mapping[str, Any]) -> None:
    """Log precision/recall/F1/F2/PR-AUC/ROC-AUC/FPR/TP/FP/TN/FN with ``prefix`` (train/val/test...)."""
    log_metrics_clean(metrics_to_log(dict(metrics), prefix))


def log_dataframe_csv(df: pd.DataFrame, artifact_file: str) -> None:
    mlflow.log_text(df.to_csv(index=False), artifact_file)


def log_json(obj: Any, artifact_file: str) -> None:
    mlflow.log_dict(json.loads(json.dumps(obj, default=_json_default)), artifact_file)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def log_figure_file(path: str | Path, artifact_dir: str) -> None:
    mlflow.log_artifact(str(path), artifact_path=artifact_dir)


def log_pipeline_model(pipeline: Any, input_example: pd.DataFrame) -> str:
    """Log a full (preprocessor + model) pipeline inside the ACTIVE run; returns its model URI.

    ``cloudpickle`` serialisation is explicit: MLflow's default (``skops``) refuses to log
    tree ensembles without a trust list. Only load models you trained yourself.
    """
    info = mlflow.sklearn.log_model(
        pipeline,
        name="model",
        serialization_format="cloudpickle",
        input_example=input_example,
    )
    mlflow.set_tag("model_uri", info.model_uri)
    return info.model_uri


def resume_run(run_id: str):
    """Re-open an existing run (nested if another run is currently active, e.g. the sweep parent)."""
    return mlflow.start_run(run_id=run_id, nested=mlflow.active_run() is not None)


def attach_model_to_run(run_id: str, pipeline: Any, input_example: pd.DataFrame) -> str:
    """Re-open a finished run and log its model (used for the best model of each group)."""
    with resume_run(run_id):
        return log_pipeline_model(pipeline, input_example)


def log_extra_to_run(run_id: str, metrics: Mapping[str, float] | None = None,
                     tags: Mapping[str, str] | None = None, files: Mapping[str, str | Path] | None = None) -> None:
    """Re-open a finished run and append metrics / tags / artifact files (e.g. test results)."""
    with resume_run(run_id):
        if metrics:
            log_metrics_clean(metrics)
        if tags:
            mlflow.set_tags(dict(tags))
        for artifact_dir, path in (files or {}).items():
            mlflow.log_artifact(str(path), artifact_path=artifact_dir or None)


def register_champion(model_uri: str, run_id: str, description: str,
                      name: str = REGISTERED_MODEL_NAME) -> dict[str, Any]:
    """Register the final model in the MLflow Model Registry and alias it ``champion``."""
    client = MlflowClient()
    version = mlflow.register_model(model_uri, name)
    client.update_model_version(name, version.version, description=description)
    client.set_model_version_tag(name, version.version, "source_run_id", run_id)
    client.set_registered_model_alias(name, CHAMPION_ALIAS, version.version)
    return {"name": name, "version": str(version.version), "alias": CHAMPION_ALIAS, "uri": f"models:/{name}@{CHAMPION_ALIAS}"}


def load_sweep_runs(experiment_id: str, sweep_run_id: str) -> pd.DataFrame:
    """All child runs of a selection sweep as a flat table (metrics without a prefix).

    Built from ``MlflowClient.search_runs`` (``mlflow.search_runs`` converts through pandas
    datetime parsing, which crashed natively in this environment).
    """
    client = MlflowClient()
    runs: list[Any] = []
    token: str | None = None
    while True:
        page = client.search_runs(
            [experiment_id],
            filter_string=f"tags.{TAG_STAGE} = '{STAGE_SELECTION}'",
            max_results=500,
            page_token=token,
        )
        runs.extend(page)
        token = page.token
        if not token:
            break
    rows = []
    for r in runs:
        tags, params = r.data.tags, r.data.params
        if tags.get("mlflow.parentRunId") != sweep_run_id:
            continue
        rows.append(
            {
                "run_id": r.info.run_id,
                "name": tags.get("mlflow.runName"),
                "family": tags.get("model_family"),
                "scenario": tags.get("scenario"),
                "features": tags.get("features"),
                "strategy": tags.get("imbalance_strategy"),
                "config_id": tags.get("config_id"),
                "group_best": tags.get("group_best") == "true",
                "model_uri": tags.get("model_uri"),
                "dataset_scenario": params.get("dataset_scenario"),
                "feature_config": params.get("feature_config"),
                **r.data.metrics,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["threshold"] = out["decision_threshold"]
    return out

def find_latest_sweep(client: MlflowClient, experiment_id: str) -> Any:
    """The most recent finished selection sweep (parent run), or None."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.{TAG_SWEEP} = '{STAGE_SELECTION}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0] if runs else None
