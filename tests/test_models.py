"""Training, leakage rules, MLflow tracking, persistence and prediction on small synthetic data.

All data are synthetic test fixtures (random numbers with a learnable shift on V1-V3).
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.evaluation.metrics import compute_metrics
from src.models import data as data_module
from src.models import tracking
from src.models.data import load_experiment_data, load_raw_split, load_test_features
from src.models.factory import build_estimator, compute_scale_pos_weight, resample_training_data
from src.models.persistence import clarify_metadata, load_final_model, save_final_model
from src.models.scoring import get_scores
from src.models.specs import FAMILY_IF, FAMILY_RF, FAMILY_XGB, STRATEGY_CLASS_WEIGHT, STRATEGY_NONE, STRATEGY_SMOTE, ModelSpec, candidate_specs, run_name
from src.models.trainer import _run_params, run_selection_sweep, train_candidate
from src.prediction.predictor import FraudPredictor, InvalidTransactionError
from src.prediction.risk import calibrate_risk_config, display_risk_score, risk_to_level
from src.preprocessing.prepare import load_prepared_split, run_preparation
from src.preprocessing.splitting import SCENARIO_DEDUP, SCENARIO_KEEP_ALL
from tests.helpers import make_learnable_frame

SCEN_A, SCEN_B = SCENARIO_KEEP_ALL, SCENARIO_DEDUP
FEATURES = "A_with_time"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_learnable_frame(n=1500, n_fraud=100, seed=5)


@pytest.fixture(scope="module")
def processed(tmp_path_factory, frame) -> str:
    out = tmp_path_factory.mktemp("processed")
    run_preparation(frame, out, seed=42)
    return str(out)


@pytest.fixture(scope="module")
def data_a(frame, processed):
    return load_experiment_data(frame, processed, SCEN_A, FEATURES)


@pytest.fixture(scope="module")
def raw_val(frame, processed):
    """RAW (untransformed) validation rows + labels, as a full pipeline expects them."""
    return load_raw_split(frame, processed, "validation", SCEN_A, FEATURES)


RF_SPEC = ModelSpec(FAMILY_RF, "rf_test", {"n_estimators": 25, "max_depth": 6, "min_samples_leaf": 2})
XGB_SPEC = ModelSpec(FAMILY_XGB, "xgb_test", {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.2, "min_child_weight": 1, "spw_power": 1.0})
IF_SPEC = ModelSpec(FAMILY_IF, "if_test", {"n_estimators": 30, "max_samples": 128}, "unsupervised")


# --- data usage / leakage --------------------------------------------------------------


def test_experiment_data_never_contains_class_or_test_rows(data_a, frame, processed):
    assert "Class" not in data_a.X_train.columns and "Class" not in data_a.X_val.columns
    assert "Class" not in data_a.raw_feature_columns
    test_x, _ = load_prepared_split(frame, processed, "test", SCEN_A, FEATURES)
    assert data_a.sizes["n_train"] + data_a.sizes["n_val"] < len(frame)  # test rows are not loaded
    assert not set(data_a.X_train.index) & set(test_x.index)
    assert not set(data_a.X_val.index) & set(test_x.index)
    assert not set(data_a.X_train.index) & set(data_a.X_val.index)


def test_common_validation_set_is_deduplicated_subset_of_validation(frame, processed):
    d = load_experiment_data(frame, processed, SCEN_A, FEATURES)
    d_b = load_experiment_data(frame, processed, SCEN_B, FEATURES)
    assert len(d.X_val_common) == len(d_b.X_val)          # same rows as scenario B validation
    assert len(d.X_val_common) <= len(d.X_val)
    assert list(d.X_val_common.columns) == list(d.X_val.columns)


def test_preprocessor_scenario_uses_the_requested_preprocessor(frame, processed):
    own, _ = load_prepared_split(frame, processed, "validation", SCEN_B, FEATURES)
    other, _ = load_prepared_split(frame, processed, "validation", SCEN_B, FEATURES, preprocessor_scenario=SCEN_A)
    assert own.shape == other.shape and list(own.columns) == list(other.columns)
    assert not np.allclose(own["Amount"], other["Amount"])  # different scaler statistics (A fitted with duplicates)


def test_scale_pos_weight_is_computed_from_training_labels_only(data_a):
    y_train = data_a.y_train
    expected = (len(y_train) - y_train.sum()) / y_train.sum()
    assert compute_scale_pos_weight(y_train) == pytest.approx(expected)
    est, weighting = build_estimator(XGB_SPEC, y_train, seed=1, n_jobs=1)
    assert weighting["scale_pos_weight"] == pytest.approx(expected)
    assert est.get_params()["scale_pos_weight"] == pytest.approx(expected)
    # Changing validation labels cannot change it: build_estimator only receives y_train.
    _, w_none = build_estimator(XGB_SPEC.with_strategy(STRATEGY_NONE), y_train, seed=1, n_jobs=1)
    assert w_none["scale_pos_weight"] == 1.0
    with pytest.raises(ValueError):
        compute_scale_pos_weight(np.zeros(10))


def test_smote_changes_only_the_training_set(data_a):
    X, y, info = resample_training_data(data_a.X_train, data_a.y_train, STRATEGY_SMOTE, seed=1)
    assert info["resampling"] == "smote" and info["n_fraud_after"] > info["n_fraud_before"]
    assert len(X) > len(data_a.X_train)
    X2, y2, info2 = resample_training_data(data_a.X_train, data_a.y_train, STRATEGY_CLASS_WEIGHT, seed=1)
    assert X2 is data_a.X_train and info2["resampling"] == "none"


def test_smote_candidate_does_not_touch_validation(data_a):
    n_val, n_val_fraud = len(data_a.X_val), int(data_a.y_val.sum())
    res = train_candidate(RF_SPEC.with_strategy(STRATEGY_SMOTE), data_a, seed=3, n_jobs=1)
    assert res.resampling["resampling"] == "smote"
    assert len(data_a.X_val) == n_val and int(data_a.y_val.sum()) == n_val_fraud
    assert res.metrics["val"]["n"] == n_val                      # evaluated on the original, un-resampled validation
    assert res.metrics["train"]["n"] == len(data_a.X_train)      # train metrics on the original training rows


def test_isolation_forest_is_fitted_without_labels(data_a):
    flipped = data_a.y_train.copy()
    flipped[:] = 0  # destroying all labels must not change an unsupervised fit
    est1, _ = build_estimator(IF_SPEC, data_a.y_train, seed=2, n_jobs=1)
    est2, _ = build_estimator(IF_SPEC, flipped, seed=2, n_jobs=1)
    from src.models.factory import fit_estimator

    fit_estimator(IF_SPEC, est1, data_a.X_train, data_a.y_train)
    fit_estimator(IF_SPEC, est2, data_a.X_train, flipped)
    np.testing.assert_allclose(get_scores(est1, data_a.X_val), get_scores(est2, data_a.X_val))


# --- training results ------------------------------------------------------------------


@pytest.mark.parametrize("spec", [RF_SPEC, XGB_SPEC, IF_SPEC], ids=lambda s: s.family)
def test_training_returns_valid_scores_and_validation_threshold(spec, data_a, raw_val):
    res = train_candidate(spec, data_a, seed=7, n_jobs=1)
    assert len(res.val_scores) == len(data_a.X_val)
    assert np.isfinite(res.val_scores).all()
    assert res.threshold.selected_on == "validation"
    # the reported validation metrics use exactly the selected threshold
    assert res.metrics["val"]["threshold"] == pytest.approx(res.threshold.threshold)
    recomputed = compute_metrics(data_a.y_val.to_numpy(), res.val_scores, res.threshold.threshold)
    assert recomputed["f1"] == pytest.approx(res.metrics["val"]["f1"])
    # the pipeline takes RAW features (so the saved model needs no separate preprocessing)
    raw, _ = raw_val
    np.testing.assert_allclose(get_scores(res.pipeline, raw), res.val_scores, rtol=1e-9, atol=1e-12)


def test_supervised_models_learn_the_synthetic_signal(data_a):
    res = train_candidate(RF_SPEC, data_a, seed=7, n_jobs=1)
    assert res.metrics["val"]["pr_auc"] > 0.8        # signal was planted in V1-V3
    assert res.metrics["val"]["recall"] > 0.5


def test_training_is_reproducible_with_the_same_seed(data_a):
    r1 = train_candidate(RF_SPEC, data_a, seed=11, n_jobs=1)
    r2 = train_candidate(RF_SPEC, data_a, seed=11, n_jobs=1)
    np.testing.assert_array_equal(r1.val_scores, r2.val_scores)
    assert r1.threshold.threshold == r2.threshold.threshold
    x1 = train_candidate(XGB_SPEC, data_a, seed=11, n_jobs=1)
    x2 = train_candidate(XGB_SPEC, data_a, seed=11, n_jobs=1)
    np.testing.assert_array_equal(x1.val_scores, x2.val_scores)


def test_different_seeds_can_differ(data_a):
    r1 = train_candidate(RF_SPEC, data_a, seed=1, n_jobs=1)
    r2 = train_candidate(RF_SPEC, data_a, seed=2, n_jobs=1)
    assert not np.array_equal(r1.val_scores, r2.val_scores)


def test_run_names_and_quick_grids():
    name = run_name(XGB_SPEC, SCEN_B, "B_no_time")
    assert name.startswith("XGB | scenario B | no_time | class_weight")
    assert len(candidate_specs(FAMILY_RF, quick=True)) == 1 and len(candidate_specs(FAMILY_RF)) >= 3


# --- the sweep: MLflow content + no test split ------------------------------------------


@pytest.fixture(scope="module")
def sweep(tmp_path_factory, frame, processed):
    """Quick sweep for scenario A, both feature configurations, with a spy on the data loaders."""
    store = tmp_path_factory.mktemp("mlflow")
    uri = "sqlite:///" + (store / "mlflow.db").as_posix()
    experiment_id = tracking.configure_mlflow(tracking_uri=uri, experiment_name="test_experiment")

    requested_splits: list[str] = []
    original_prepared, original_raw = data_module.load_prepared_split, data_module.load_raw_split

    def spy_prepared(df, d, split, *a, **k):
        requested_splits.append(split)
        return original_prepared(df, d, split, *a, **k)

    def spy_raw(df, d, split, *a, **k):
        requested_splits.append(split)
        return original_raw(df, d, split, *a, **k)

    mp = pytest.MonkeyPatch()
    mp.setattr(data_module, "load_prepared_split", spy_prepared)
    mp.setattr(data_module, "load_raw_split", spy_raw)
    try:
        summary = run_selection_sweep(frame, processed, scenarios=(SCEN_A,), feature_configs=("A_with_time", "B_no_time"),
                                      seed=5, n_jobs=1, quick=True, log=lambda *_: None)
    finally:
        mp.undo()
    yield {"summary": summary, "experiment_id": experiment_id, "splits": requested_splits, "uri": uri}
    mlflow.end_run()


def test_selection_sweep_never_requests_the_test_split(sweep):
    assert sweep["splits"], "spy recorded nothing"
    assert set(sweep["splits"]) <= {"train", "validation"}


def test_sweep_creates_expected_runs(sweep):
    # per feature config: 3 families x 1 quick spec + imbalance study (RF, XGB) x (none, smote) = 7 runs
    assert sweep["summary"].n_runs == 14
    runs = tracking.load_sweep_runs(sweep["experiment_id"], sweep["summary"].sweep_run_id)
    assert len(runs) == 14
    assert runs["group_best"].sum() == len(sweep["summary"].group_best_run_ids) == 14
    assert set(runs["strategy"]) == {"class_weight", "none", "smote", "unsupervised"}
    assert set(runs["features"]) == {"with_time", "no_time"}


def test_runs_have_required_params_metrics_and_no_test_metrics(sweep):
    client = MlflowClient()
    run = client.get_run(sweep["summary"].group_best_run_ids[0])
    for key in ("model_name", "dataset_scenario", "feature_config", "imbalance_strategy", "random_seed", "decision_threshold",
                "threshold_selected_on", "uses_time"):
        assert key in run.data.params, key
    assert run.data.params["random_seed"] == "5"
    assert run.data.params["threshold_selected_on"] == "validation"
    for key in ("train_pr_auc", "val_pr_auc", "val_precision", "val_recall", "val_f1", "val_roc_auc", "val_tp", "val_fp", "val_tn", "val_fn", "val_fpr"):
        assert key in run.data.metrics, key
    assert not [k for k in run.data.metrics if k.startswith("test_")]
    assert run.data.tags["test_evaluated"] == "false"
    assert run.info.run_name.count("|") >= 4


def test_runs_store_model_and_validation_artifacts(sweep, raw_val):
    client = MlflowClient()
    rf = next(r for r in sweep["summary"].runs if r["family"] == FAMILY_RF and r["strategy"] == "class_weight")
    paths = {a.path for a in client.list_artifacts(rf["run_id"])}
    assert {"config", "evaluation", "explainability"} <= paths
    evaluation = {a.path for a in client.list_artifacts(rf["run_id"], "evaluation")}
    assert {"evaluation/confusion_matrix_validation.png", "evaluation/pr_curve_validation.png"} <= evaluation
    config = {a.path for a in client.list_artifacts(rf["run_id"], "config")}
    assert "config/training_config.json" in config and "config/environment.json" in config
    uri = client.get_run(rf["run_id"]).data.tags["model_uri"]
    pipeline = mlflow.sklearn.load_model(uri)
    assert len(get_scores(pipeline, raw_val[0].head(5))) == 5


def test_smote_run_records_training_only_resampling(sweep):
    runs = tracking.load_sweep_runs(sweep["experiment_id"], sweep["summary"].sweep_run_id)
    smote_id = runs[runs["strategy"] == "smote"].iloc[0]["run_id"]
    params = MlflowClient().get_run(smote_id).data.params
    assert params["smote_applied_to"] == "training data only"
    assert int(params["n_train_rows_after_resampling"]) > int(params["n_train_rows"])


def test_appending_test_metrics_after_selection(sweep):
    run_id = sweep["summary"].group_best_run_ids[0]
    tracking.log_extra_to_run(run_id, metrics={"test_pr_auc": 0.5}, tags={"test_evaluated": "true"})
    run = MlflowClient().get_run(run_id)
    assert run.data.metrics["test_pr_auc"] == 0.5 and run.data.tags["test_evaluated"] == "true"
    assert "val_pr_auc" in run.data.metrics  # earlier metrics preserved


def test_registry_champion_alias(sweep):
    run_id = sweep["summary"].group_best_run_ids[0]
    uri = MlflowClient().get_run(run_id).data.tags["model_uri"]
    reg = tracking.register_champion(uri, run_id, "unit test", name="fraud-detector-test")
    client = MlflowClient()
    assert client.get_model_version_by_alias("fraud-detector-test", "champion").version == int(reg["version"])


def test_load_test_features_only_for_evaluation(frame, processed):
    parts = load_test_features(frame, processed, SCEN_A, FEATURES)
    assert set(parts) == {"own", "common"} and "Class" not in parts["own"][0].columns


# --- persistence + prediction ------------------------------------------------------------


@pytest.fixture(scope="module")
def saved_model(tmp_path_factory, data_a):
    res = train_candidate(XGB_SPEC, data_a, seed=9, n_jobs=1)
    risk = calibrate_risk_config(res.y_val, res.val_scores, res.threshold.threshold)
    meta = {
        "model_name": "XGBoost", "model_version": "v1", "feature_names": list(data_a.raw_feature_columns),
        "decision_threshold": {"value": res.threshold.threshold, "selected_on": "validation"},
        "risk_config": risk.to_dict(), "score_type": "probability_uncalibrated",
    }
    out = tmp_path_factory.mktemp("models")
    save_final_model(res.pipeline, meta, out)
    return {"dir": out, "result": res, "meta": meta}


def test_model_save_and_reload_reproduce_scores(saved_model, raw_val):
    pipeline, meta = load_final_model(saved_model["dir"])
    assert meta["model_version"] == "v1"
    np.testing.assert_array_equal(get_scores(pipeline, raw_val[0]), saved_model["result"].val_scores)


def test_loading_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_final_model(tmp_path)


def test_predictor_output_fields_and_consistency(saved_model, raw_val):
    p = FraudPredictor.load(saved_model["dir"])
    out = p.predict(raw_val[0].head(40), transaction_ids=[f"t{i}" for i in range(40)])
    assert len(out) == 40 and out[0]["transaction_id"] == "t0"
    for rec in out:
        assert {"prediction", "fraud_prediction", "risk_score", "risk_level", "model_name", "model_version", "decision_threshold",
                "model_score", "score_type"} <= set(rec)
        assert 0 <= rec["risk_score"] <= 100
        assert rec["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
        assert rec["fraud_prediction"] == (rec["model_score"] >= rec["decision_threshold"])
        assert rec["prediction"] == ("SUSPICIOUS" if rec["fraud_prediction"] else "NORMAL")
        assert (rec["risk_score"] >= 50) == rec["fraud_prediction"]  # strict: NORMAL never shows 50.00 or more
        assert rec["model_version"] == "v1"
    order = np.argsort([r["model_score"] for r in out])
    risks = np.array([r["risk_score"] for r in out])[order]
    assert (np.diff(risks) >= -1e-9).all()  # risk score is monotone in the model score


def test_predictor_accepts_dict_and_ignores_class_column(saved_model, raw_val):
    p = FraudPredictor.load(saved_model["dir"])
    row = raw_val[0].iloc[0].to_dict()
    a = p.predict(row)[0]["model_score"]
    b = p.predict({**row, "Class": 1})[0]["model_score"]   # Class must never influence the prediction
    assert a == b


def test_predictor_rejects_bad_input(saved_model, raw_val):
    p = FraudPredictor.load(saved_model["dir"])
    row = raw_val[0].iloc[0].to_dict()
    with pytest.raises(InvalidTransactionError, match="Missing"):
        p.predict({k: v for k, v in row.items() if k != "V1"})
    with pytest.raises(InvalidTransactionError):
        p.predict({**row, "Amount": "abc"})
    with pytest.raises(InvalidTransactionError):
        p.predict({**row, "V2": float("nan")})
    with pytest.raises(InvalidTransactionError):
        p.predict([])


def test_predictor_explanations_for_tree_models(saved_model, raw_val):
    p = FraudPredictor.load(saved_model["dir"])
    out = p.predict(raw_val[0].head(2), explain=True, top_k=3)
    assert len(out[0]["top_features"]) == 3
    assert {"feature"} <= set(out[0]["top_features"][0])


def test_metadata_is_valid_json(saved_model):
    meta = json.loads((saved_model["dir"] / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["decision_threshold"]["selected_on"] == "validation"


# --- post-audit corrections (W1-W6) ---------------------------------------------------------


def _meta(strategy="none"):
    return {
        "model_name": "XGBoost", "model_version": "v1", "dataset_scenario": "A_keep_all", "feature_config": "B_no_time",
        "feature_names": [f"V{i}" for i in range(1, 29)] + ["Amount"], "imbalance_strategy": strategy,
        "hyperparameters": {"n_estimators": "300", "max_depth": "4", "spw_power": "0.5"},
        "decision_threshold": {"value": 0.285, "criterion": "f2", "selected_on": "validation"},
        "risk_config": {"threshold": 0.285}, "test_metrics": {"common": {"pr_auc": 0.84}},
    }


def test_w1_w2_w3_clarified_metadata_for_strategy_none():
    original = _meta("none")
    out = clarify_metadata(original, {"scale_pos_weight": "1.0"}, "abc123", amendment="test amendment", amended_utc="2026-01-01T00:00:00+00:00")
    assert "spw_power" not in out["hyperparameters"]                      # W1: not applied with strategy none
    assert out["class_weighting"] == {"strategy": "none", "spw_power_applied": False, "scale_pos_weight": 1.0}
    assert out["has_time"] is False and out["duplicates_policy"] == "keep_all" and out["scenario_label"] == "A"   # W2
    assert "independent" in out["feature_config_note"]
    assert out["split_assignment_sha256"] == "abc123"                      # W3
    assert out["metadata_amendments"][0]["model_file_changed"] is False and out["metadata_amendments"][0]["threshold_changed"] is False
    # the audit trail must not touch the decision-critical content
    for key in ("decision_threshold", "risk_config", "test_metrics", "model_version", "feature_names"):
        assert out[key] == original[key]
    assert "spw_power" in original["hyperparameters"]                       # input not mutated


def test_w1_class_weight_strategy_keeps_spw_power_and_dedup_policy():
    meta = _meta("class_weight")
    meta["dataset_scenario"] = "B_dedup"
    meta["feature_names"] = ["Time"] + meta["feature_names"]
    out = clarify_metadata(meta, {"scale_pos_weight": "24.1"}, "h")
    assert out["hyperparameters"]["spw_power"] == "0.5"
    assert out["class_weighting"]["spw_power_applied"] is True and out["class_weighting"]["scale_pos_weight"] == 24.1
    assert out["has_time"] is True and out["duplicates_policy"] == "dedup" and out["scenario_label"] == "B"
    assert "metadata_amendments" not in out                                 # no amendment text -> none recorded


def test_w1_new_runs_do_not_record_an_unused_spw_power(data_a):
    weighted = train_candidate(XGB_SPEC, data_a, seed=1, n_jobs=1)                           # class_weight
    plain = train_candidate(XGB_SPEC.with_strategy(STRATEGY_NONE), data_a, seed=1, n_jobs=1)  # none
    assert "hp.spw_power" in _run_params(weighted, "f2") and _run_params(weighted, "f2")["scale_pos_weight"] > 1
    p = _run_params(plain, "f2")
    assert "hp.spw_power" not in p and p["scale_pos_weight"] == 1.0


def test_w3_split_table_hash_is_recorded_and_verified(frame, processed, tmp_path):
    import shutil

    from src.data.report import file_sha256
    from src.models.data import verify_inputs

    meta = json.loads((Path(processed) / "split_metadata.json").read_text(encoding="utf-8"))
    assert meta["split_assignment_sha256"] == file_sha256(Path(processed) / "split_assignment.csv.gz")
    assert verify_inputs(frame, processed)["split_table_hash_matches"] is True

    copy = tmp_path / "processed_copy"
    shutil.copytree(processed, copy)
    m = json.loads((copy / "split_metadata.json").read_text(encoding="utf-8"))
    m["split_assignment_sha256"] = "0" * 64                                   # recorded hash no longer matches the table
    (copy / "split_metadata.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(RuntimeError, match="split table hash"):
        verify_inputs(frame, copy)

    legacy = tmp_path / "processed_legacy"                                   # metadata written before this field existed
    shutil.copytree(processed, legacy)
    m = json.loads((legacy / "split_metadata.json").read_text(encoding="utf-8"))
    del m["split_assignment_sha256"]
    (legacy / "split_metadata.json").write_text(json.dumps(m), encoding="utf-8")
    assert verify_inputs(frame, legacy)["split_table_hash_matches"] is None


@pytest.mark.parametrize(
    "risk, flagged, expected",
    [(49.996, False, 49.99), (49.99999, False, 49.99), (50.0, True, 50.0), (50.004, True, 50.0), (24.996, False, 24.99),
     (74.999, True, 74.99), (75.0, True, 75.0), (12.3456, False, 12.35), (100.0, True, 100.0), (0.0, False, 0.0)],
)
def test_w5_display_rounding_never_crosses_a_boundary(risk, flagged, expected):
    assert display_risk_score(risk, flagged) == expected


def test_w5_display_keeps_level_and_decision_for_every_risk_value():
    rng = np.random.default_rng(0)
    risks = np.concatenate([rng.uniform(0, 100, 20000), 50 - 10 ** -rng.uniform(1, 8, 2000), 25 - 10 ** -rng.uniform(1, 8, 500),
                            75 - 10 ** -rng.uniform(1, 8, 500), [0, 24.9999999, 25, 49.9999999, 50, 74.9999999, 75, 100]])
    for r in risks:
        flagged = r >= 50
        shown = display_risk_score(float(r), bool(flagged))
        assert (shown >= 50) == flagged                                        # NORMAL never shows >= 50.00
        assert str(risk_to_level(shown)) == str(risk_to_level(float(r)))          # displayed value stays in the same level
        assert abs(shown - round(float(r), 2)) <= 0.0100001                     # at most one hundredth away from plain rounding


def test_w5_predictor_end_to_end_boundary_scores():
    class StubPipeline:  # returns the "scores" stored in Amount; only the predictor logic is under test
        steps = [("m", object())]

        def predict_proba(self, X):
            s = X["x"].to_numpy(dtype=float)
            return np.column_stack([1 - s, s])

    thr = 0.285
    risk = calibrate_risk_config(np.array([0] * 90 + [1] * 10), np.r_[np.linspace(0, 0.2, 90), np.linspace(0.3, 0.9, 10)], thr)
    meta = {"model_name": "stub", "model_version": "v0", "feature_names": ["x"], "risk_config": risk.to_dict(),
            "decision_threshold": {"value": thr}, "score_type": "classifier_output_uncalibrated"}
    p = FraudPredictor(StubPipeline(), meta)
    scores = [thr - 1e-3, thr - 1e-4, thr - 5e-5, thr - 1e-9, thr, thr + 1e-9, thr + 5e-5, 0.0, 1.0]
    out = p.predict(pd.DataFrame({"x": scores}))
    for s, rec in zip(scores, out):
        assert rec["fraud_prediction"] == (s >= thr)                              # decision rule unchanged
        assert rec["prediction"] == ("SUSPICIOUS" if s >= thr else "NORMAL")
        assert (rec["risk_score"] >= 50) == rec["fraud_prediction"]
        assert rec["risk_level"] in (("HIGH", "CRITICAL") if s >= thr else ("LOW", "MEDIUM"))
    assert [r["risk_score"] for r in out[:4]] == sorted(r["risk_score"] for r in out[:4])  # still monotone


def test_w6_risk_docstring_states_no_calibration_is_verified():
    from src.prediction import risk

    doc = " ".join(risk.__doc__.split())
    assert "No probability calibration is verified for ANY model" in doc
    assert "whatever its weighting strategy" in doc


@pytest.mark.real_data
def test_delivered_model_metadata_is_consistent_after_audit_fixes():
    """Checks the actual files in models/ (skipped if Phase 4 artefacts are absent)."""
    from src.config import get_settings
    from src.data.report import file_sha256

    s = get_settings()
    meta_path, sel_path = s.model_dir / "model_metadata.json", s.model_dir / "selection.json"
    if not (meta_path.exists() and sel_path.exists()):
        pytest.skip("Phase 4 artefacts not present")
    meta, sel = json.loads(meta_path.read_text(encoding="utf-8")), json.loads(sel_path.read_text(encoding="utf-8"))
    assert meta["decision_threshold"]["value"] == sel["selected"]["decision_threshold"] == meta["risk_config"]["threshold"] == 0.2849845588207245
    assert meta["imbalance_strategy"] == "none" and meta["class_weighting"]["scale_pos_weight"] == 1.0
    assert "spw_power" not in meta["hyperparameters"]
    assert meta["has_time"] is False and meta["duplicates_policy"] == "keep_all" and "Time" not in meta["feature_names"]
    assert meta["split_assignment_sha256"] == file_sha256(s.processed_data_dir / "split_assignment.csv.gz")
    assert json.loads((s.processed_data_dir / "split_metadata.json").read_text(encoding="utf-8"))["split_assignment_sha256"] == meta["split_assignment_sha256"]
    assert meta["metadata_amendments"][0]["model_file_changed"] is False
