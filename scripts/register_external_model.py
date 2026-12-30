"""Inscrit dans MLflow les quatre essais du second moteur et son modèle retenu.

Les modèles et les mesures existent déjà dans ``models/external_fraud`` : rien n'est réentraîné.
Sans effet si le modèle est déjà inscrit.

    python scripts/register_external_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.models.tracking import configure_mlflow, log_evaluation, log_params_clean, register_champion

EXPERIMENT_NAME = "External_Fraud_Detection"
MODEL_NAME = "external-fraud-detector"
MODEL_DIR = Path("models/external_fraud")


def register(model_dir: Path = MODEL_DIR, tracking_uri: str | None = None) -> dict | None:
    """Renvoie la version inscrite, ou ``None`` si le modèle était déjà inscrit."""
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=EXPERIMENT_NAME)
    try:
        MlflowClient().get_registered_model(MODEL_NAME)
        return None
    except MlflowException:
        pass

    selection = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    test = json.loads((model_dir / "test_metrics_final.json").read_text(encoding="utf-8"))
    selected = None
    for path in sorted((model_dir / "experiments").glob("*_metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data["experiment_id"]
        with mlflow.start_run(run_name=name) as run:
            log_params_clean({**data["hyperparameters"], "n_features": data["n_features"], "feature_set": data["feature_set"]})
            log_evaluation("train", data["metrics_train"])
            log_evaluation("val", data["metrics_validation"])
            mlflow.log_metrics({"decision_threshold": data["threshold"]["threshold"], "fit_seconds": data["fit_seconds"]})
            mlflow.set_tags({"model_family": data["family"], "origin": "imported from models/external_fraud"})
            if name == selection["selected_experiment_id"]:
                log_evaluation("test", test["metrics"])
                mlflow.set_tag("selected_for_final", "true")
                model = joblib.load(model_dir / "experiments" / f"{name}.joblib")["model"]
                info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
                selected = (info.model_uri, run.info.run_id, name)
    if selected is None:
        raise RuntimeError("Le modèle retenu est absent des essais.")
    uri, run_id, name = selected
    return register_champion(uri, run_id, f"Second moteur : {name}", name=MODEL_NAME)


if __name__ == "__main__":
    done = register()
    print(f"Inscrit : {MODEL_NAME}, version {done['version']}" if done else f"Déjà inscrit : {MODEL_NAME}")
