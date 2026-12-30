"""Second moteur dans MLflow, et explications demandées à l'API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.prediction.predictor import FraudPredictor
from tests.fake_repository import InMemoryTransactionRepository
from tests.test_api import payload

EXTERNAL = Path("models/external_fraud")
needs_external = pytest.mark.skipif(not (EXTERNAL / "selection.json").is_file(), reason="second modèle absent")
needs_model = pytest.mark.skipif(not Path("models/fraud_model.joblib").is_file(), reason="modèle absent")
EXPERIMENTS = ["XGB_FULL", "XGB_NO_AGE_GENDER", "RF_FULL", "RF_NO_AGE_GENDER"]


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    import mlflow

    from scripts.register_external_model import register

    before = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path_factory.mktemp('mlflow') / 'mlflow.db').as_posix()}"
    first = register(tracking_uri=uri)
    yield uri, first
    mlflow.set_tracking_uri(before)


def runs_by_name(uri):
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("External_Fraud_Detection")
    return {r.info.run_name: r for r in client.search_runs([experiment.experiment_id])}


@needs_external
def test_external_model_is_registered_as_champion(registry):
    from mlflow.tracking import MlflowClient

    uri, first = registry
    version = MlflowClient(tracking_uri=uri).get_model_version_by_alias("external-fraud-detector", "champion")
    assert first["version"] == str(version.version) == "1"
    assert set(runs_by_name(uri)) == set(EXPERIMENTS)


@needs_external
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_logged_metrics_match_the_saved_results(registry, name):
    saved = json.loads((EXTERNAL / "experiments" / f"{name}_metrics.json").read_text(encoding="utf-8"))
    logged = runs_by_name(registry[0])[name].data.metrics
    for key in ("precision", "recall", "pr_auc"):
        assert logged[f"val_{key}"] == pytest.approx(saved["metrics_validation"][key])


@needs_external
def test_only_the_selected_model_has_test_metrics(registry):
    with_test = [n for n, r in runs_by_name(registry[0]).items() if "test_recall" in r.data.metrics]
    assert with_test == ["XGB_FULL"]


@needs_external
def test_registered_model_gives_the_same_scores(registry):
    import joblib
    import mlflow

    saved = joblib.load(EXTERNAL / "experiments" / "XGB_FULL.joblib")
    X = np.random.default_rng(0).random((20, len(saved["feature_columns"])))
    mlflow.set_tracking_uri(registry[0])
    loaded = mlflow.sklearn.load_model("models:/external-fraud-detector@champion")
    assert np.array_equal(loaded.predict_proba(X), saved["model"].predict_proba(X))


@needs_external
def test_registering_twice_changes_nothing(registry):
    from scripts.register_external_model import register

    assert register(tracking_uri=registry[0]) is None
    assert len(runs_by_name(registry[0])) == len(EXPERIMENTS)


@pytest.fixture(scope="module")
def real_client():
    with TestClient(create_app(predictor=FraudPredictor.load(), repository=InMemoryTransactionRepository())) as c:
        c.post("/predict", json=payload(99.99, transaction_id="fraude", V14=-7.3, V10=-6.1, V12=-6.3, V4=4.2))
        c.post("/predict", json=payload(12.5, transaction_id="normal"))
        yield c


@needs_model
@pytest.mark.parametrize(("limit", "status"), [(1, 200), (29, 200), (30, 422), (-1, 422)])
def test_explanation_limit_is_checked(real_client, limit, status):
    r = real_client.get("/transactions/fraude/explanation", params={"limit": limit})
    assert r.status_code == status
    if status == 200:
        assert len(r.json()["top_features"]) == limit


@needs_model
def test_a_normal_payment_can_be_explained_too(real_client):
    r = real_client.get("/transactions/normal/explanation").json()
    assert r["supported"] is True and len(r["top_features"]) == 5


@needs_model
def test_v14_weighs_most_for_a_typical_fraud(real_client):
    top = real_client.get("/transactions/fraude/explanation").json()["top_features"][0]
    assert (top["feature"], top["direction"]) == ("V14", "increases_risk")


@needs_model
def test_same_payment_gets_the_same_explanation(real_client):
    first, second = (real_client.get("/transactions/fraude/explanation").json() for _ in range(2))
    assert first == second
