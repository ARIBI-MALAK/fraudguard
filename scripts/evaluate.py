"""Phase 4 - final evaluation of the model frozen by scripts/compare_models.py.

Usage:  python scripts/evaluate.py

This is the ONLY script that reads the test split. It requires ``models/selection.json``
(written by compare_models.py from validation data) and never changes the selection:

  1. evaluates the frozen final model on the test set (own test set and the common
     de-duplicated test set) with its validation-selected threshold, plus bootstrap CIs;
  2. evaluates the other group-best candidates on the same test sets for ANALYSIS only
     (they cannot replace the final model);
  3. calibrates the 0-100 risk score on VALIDATION data and checks it on test;
  4. explainability: native + permutation (validation) importance and SHAP;
  5. registers the model in the MLflow Model Registry (alias ``champion``), saves
     ``models/fraud_model.joblib`` + ``models/model_metadata.json`` and checks that the
     reloaded model reproduces the same scores;
  6. writes ``reports/final_evaluation.md`` / ``.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlflow.tracking import MlflowClient  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.data.loader import load_dataset, resolve_dataset_path  # noqa: E402
from src.data.report import file_sha256  # noqa: E402
from src.evaluation.markdown import md_table  # noqa: E402
from src.evaluation.metrics import bootstrap_confidence_intervals, compute_metrics, metrics_to_log  # noqa: E402
from src.evaluation.plots import plot_confusion_matrix, plot_feature_importance, plot_precision_recall_curves  # noqa: E402
from src.explainability.importance import native_importance, permutation_importance_table  # noqa: E402
from src.explainability.shap_explain import compute_shap_values, mean_abs_shap_table, save_shap_summary_plot, shap_sample, supports_shap  # noqa: E402
from src.models import tracking  # noqa: E402
from src.models.data import load_raw_split, load_test_features, verify_inputs  # noqa: E402
from src.models.persistence import clarify_metadata, save_final_model  # noqa: E402
from src.models.scoring import SCORE_TYPE_ANOMALY, get_scores, score_type  # noqa: E402
from src.prediction.predictor import RISK_SCORE_NOTE, FraudPredictor  # noqa: E402
from src.prediction.risk import LEVELS, calibrate_risk_config, risk_to_level, score_to_risk  # noqa: E402
from src.preprocessing.prepare import load_prepared_split  # noqa: E402

MODEL_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost", "isolation_forest": "Isolation Forest"}


def main() -> int:
    settings = get_settings()
    sel_path = settings.model_dir / "selection.json"
    if not sel_path.exists():
        print("ERROR: models/selection.json not found. Run scripts/compare_models.py first "
              "(the model must be chosen on validation data before the test set is touched).", file=sys.stderr)
        return 1
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    comparison_json = settings.reports_dir / "model_comparison.json"
    if hashlib.sha256(comparison_json.read_bytes()).hexdigest() != selection["comparison_report_sha256"]:
        print("ERROR: reports/model_comparison.json changed after the selection was frozen. Re-run compare_models.py.", file=sys.stderr)
        return 1
    sel = selection["selected"]
    final_threshold = float(sel["decision_threshold"])

    csv_path = resolve_dataset_path()
    csv_hash_before = file_sha256(csv_path)
    df = load_dataset(csv_path)
    verify_inputs(df, settings.processed_data_dir, csv_path)
    experiment_id = tracking.configure_mlflow(settings)
    client = MlflowClient()
    env = tracking.environment_info()
    fig_dir = settings.reports_dir / "figures" / "final"
    fig_dir.mkdir(parents=True, exist_ok=True)
    seed = int(client.get_run(selection["sweep_run_id"]).data.params.get("seed", 42))

    # --- 1. Final model on test --------------------------------------------------------
    print(f"Final model (frozen): {sel['label']} | {sel['config_id']} | threshold {final_threshold:.4f}")
    pipeline = mlflow.sklearn.load_model(sel["model_uri"])
    stype = score_type(pipeline)
    test = load_test_features(df, settings.processed_data_dir, sel["dataset_scenario"], sel["feature_config"])
    results: dict[str, dict] = {}
    scores_by_set: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (X, y) in test.items():
        s = get_scores(pipeline, X)
        scores_by_set[name] = (y.to_numpy(), s)
        results[name] = compute_metrics(y.to_numpy(), s, final_threshold)
    cis = {name: bootstrap_confidence_intervals(y, s, final_threshold, n_boot=1000, seed=seed) for name, (y, s) in scores_by_set.items()}

    # validation numbers for the same model (own + common) from MLflow
    run = client.get_run(sel["run_id"])
    val_metrics = {k: v for k, v in run.data.metrics.items() if k.startswith(("val_", "train_"))}

    y_c, s_c = scores_by_set["common"]
    figs = {
        "confusion_matrix_test_common": plot_confusion_matrix(results["common"], f"{sel['label']}\nTEST (de-duplicated) @ {final_threshold:.4g}", fig_dir / "confusion_matrix_test_common.png"),
        "confusion_matrix_test_own": plot_confusion_matrix(results["own"], f"{sel['label']}\nTEST (own set) @ {final_threshold:.4g}", fig_dir / "confusion_matrix_test_own.png"),
        "pr_curve_test": plot_precision_recall_curves(
            [("test (de-duplicated)", y_c, s_c)], fig_dir / "pr_curve_test.png", title=f"Precision-Recall on test - {sel['label']}",
            operating_points=[(results["common"]["recall"], results["common"]["precision"])]),
    }

    # --- 2. Other candidates on test (analysis only) -----------------------------------
    analysis_rows, candidate_test_metrics = [], {}
    for cand in selection["analysis_candidates"]:
        if cand["run_id"] == sel["run_id"]:
            continue
        pipe = mlflow.sklearn.load_model(cand["model_uri"])
        feats = load_test_features(df, settings.processed_data_dir, cand["dataset_scenario"], cand["feature_config"])
        m_common = compute_metrics(feats["common"][1].to_numpy(), get_scores(pipe, feats["common"][0]), float(cand["threshold"]))
        m_own = compute_metrics(feats["own"][1].to_numpy(), get_scores(pipe, feats["own"][0]), float(cand["threshold"]))
        candidate_test_metrics[cand["run_id"]] = (m_own, m_common)
        analysis_rows.append({"model": cand["label"], "test PR-AUC (dedup)": m_common["pr_auc"], "precision": m_common["precision"],
                              "recall": m_common["recall"], "F1": m_common["f1"], "FP": m_common["fp"], "FN": m_common["fn"]})
    analysis = pd.DataFrame(analysis_rows).sort_values("test PR-AUC (dedup)", ascending=False)

    # --- 3. Risk score: calibrated on VALIDATION, checked on test ----------------------
    Xv_raw, yv = load_raw_split(df, settings.processed_data_dir, "validation", sel["dataset_scenario"], sel["feature_config"])
    sv = get_scores(pipeline, Xv_raw)
    if stype == SCORE_TYPE_ANOMALY:
        score_min, score_max = float(sv.min()) - 1e-6, float(sv.max()) + 1e-6
    else:
        score_min, score_max = 0.0, 1.0
    risk_config = calibrate_risk_config(yv.to_numpy(), sv, final_threshold, score_min=score_min, score_max=score_max)
    risk_c = score_to_risk(s_c, risk_config)
    levels_c = risk_to_level(risk_c, risk_config)
    level_table = pd.DataFrame(
        [{"risk level": lv, "transactions": int((levels_c == lv).sum()), "frauds": int(y_c[levels_c == lv].sum()),
          "observed fraud share": float(y_c[levels_c == lv].mean()) if (levels_c == lv).any() else float("nan")} for lv in LEVELS]
    )
    flagged_by_risk = risk_c >= 50
    assert np.array_equal(flagged_by_risk, s_c >= final_threshold), "risk>=50 must equal the model decision"

    # --- 4. Explainability --------------------------------------------------------------
    estimator = pipeline.steps[-1][1]
    Xv, yv_t = load_prepared_split(df, settings.processed_data_dir, "validation", sel["dataset_scenario"], sel["feature_config"])
    explain = {"native": native_importance(estimator, list(Xv.columns))}
    explain["permutation"] = permutation_importance_table(estimator, Xv, yv_t, n_repeats=3, seed=seed, n_jobs=1, max_normal_rows=8000)
    if explain["native"] is not None:
        figs["native_importance"] = plot_feature_importance(explain["native"], f"{sel['label']}: native importance", fig_dir / "native_importance.png")
    figs["permutation_importance"] = plot_feature_importance(
        explain["permutation"], f"{sel['label']}: permutation importance on validation (drop in PR-AUC)", fig_dir / "permutation_importance.png", error_col="std")
    if supports_shap(estimator):
        Xs = shap_sample(Xv, yv_t, n_normal=1500, seed=seed)
        shap_values = compute_shap_values(estimator, Xs)
        explain["shap"] = mean_abs_shap_table(shap_values, list(Xs.columns))
        figs["shap_summary"] = save_shap_summary_plot(shap_values, Xs, fig_dir / "shap_summary.png", f"{sel['label']}: SHAP values (validation sample)")

    # --- 5. Save + register + reload check ---------------------------------------------
    metadata = {
        "model_name": MODEL_NAMES[sel["family"]], "model_family": sel["family"], "label": sel["label"], "config_id": sel["config_id"],
        "model_version": None, "feature_names": list(Xv_raw.columns), "dataset_scenario": sel["dataset_scenario"],
        "feature_config": sel["feature_config"], "imbalance_strategy": sel["strategy"], "score_type": stype,
        "decision_threshold": {"value": final_threshold, "criterion": client.get_run(selection["sweep_run_id"]).data.params.get("threshold_criterion"),
                               "selected_on": "validation"},
        "risk_config": risk_config.to_dict(), "risk_score_note": RISK_SCORE_NOTE,
        "hyperparameters": {k.removeprefix("hp."): v for k, v in run.data.params.items() if k.startswith("hp.")},
        "validation_metrics": val_metrics,
        "test_metrics": {"own": {k: v for k, v in results["own"].items()}, "common": {k: v for k, v in results["common"].items()}},
        "mlflow": {"experiment": settings.mlflow_experiment_name, "tracking_uri": settings.mlflow_tracking_uri, "run_id": sel["run_id"],
                   "sweep_run_id": selection["sweep_run_id"], "model_uri": sel["model_uri"]},
        "seed": seed, "library_versions": env, "dataset_sha256": csv_hash_before,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_rule": selection["rule"],
        "intended_use": "Triage / ranking of transactions on the ULB credit-card dataset. Not a verdict of fraud and not a probability.",
    }

    for old in client.search_runs([experiment_id], filter_string=f"tags.{tracking.TAG_STAGE} = 'final_evaluation'"):
        client.delete_run(old.info.run_id)  # superseded evaluation runs (derived data)
    with mlflow.start_run(run_name=f"FINAL EVALUATION | {sel['label']} | {sel['config_id']}", tags={tracking.TAG_STAGE: "final_evaluation"}) as final_run:
        mlflow.log_params({"source_run_id": sel["run_id"], "model_name": metadata["model_name"], "dataset_scenario": sel["dataset_scenario"],
                           "feature_config": sel["feature_config"], "imbalance_strategy": sel["strategy"], "random_seed": seed,
                           "decision_threshold": final_threshold, "threshold_selected_on": "validation", "selection_frozen_utc": selection["frozen_utc"]})
        tracking.log_metrics_clean(metrics_to_log(results["own"], "test"))
        tracking.log_metrics_clean(metrics_to_log(results["common"], "test_common"))
        tracking.log_metrics_clean({f"test_common_{k}_ci_low": v["ci_low"] for k, v in cis["common"].items()})
        tracking.log_metrics_clean({f"test_common_{k}_ci_high": v["ci_high"] for k, v in cis["common"].items()})
        for p in figs.values():
            mlflow.log_artifact(str(p), artifact_path="final_evaluation")
        tracking.log_dataframe_csv(level_table, "final_evaluation/risk_level_distribution_test.csv")
        for name, table in explain.items():
            if table is not None:
                tracking.log_dataframe_csv(table, f"explainability/{name}_importance.csv")
        tracking.log_json(risk_config.to_dict(), "config/risk_config.json")
        tracking.log_json(env, "config/environment.json")
        final_run_id = final_run.info.run_id

    # test metrics appended to the candidate runs (they now carry train / val / test)
    tracking.log_extra_to_run(sel["run_id"], metrics={**metrics_to_log(results["own"], "test"), **metrics_to_log(results["common"], "test_common")},
                              tags={"test_evaluated": "true", "test_role": "final_model"},
                              files={"final_evaluation": figs["confusion_matrix_test_common"]})
    for cand in selection["analysis_candidates"]:
        if cand["run_id"] in candidate_test_metrics:
            m_own, m_common = candidate_test_metrics[cand["run_id"]]
            tracking.log_extra_to_run(cand["run_id"], metrics={**metrics_to_log(m_own, "test"), **metrics_to_log(m_common, "test_common")},
                                      tags={"test_evaluated": "true", "test_role": "analysis_only"})

    registry = tracking.register_champion(
        sel["model_uri"], sel["run_id"],
        f"{sel['label']} ({sel['config_id']}); threshold {final_threshold:.4f} chosen on validation; frozen {selection['frozen_utc']}.")
    metadata["model_version"] = f"v{registry['version']}"
    metadata["mlflow"]["registered_model"] = registry
    metadata["mlflow"]["final_evaluation_run_id"] = final_run_id
    metadata = clarify_metadata(metadata, run.data.params, file_sha256(settings.processed_data_dir / "split_assignment.csv.gz"))
    paths = save_final_model(pipeline, metadata, settings.model_dir)

    predictor = FraudPredictor.load(settings.model_dir)
    reload_ok = bool(np.allclose(predictor.score(test["common"][0]), s_c, rtol=0, atol=1e-12))
    m_reloaded = compute_metrics(y_c, predictor.score(test["common"][0]), predictor.threshold)
    reload_metrics_ok = all(m_reloaded[k] == results["common"][k] for k in ("tp", "fp", "fn", "tn"))
    example = predictor.predict(test["common"][0].iloc[:3])
    print(f"Reloaded model reproduces test scores exactly: {reload_ok}; same confusion matrix: {reload_metrics_ok}")
    assert reload_ok and reload_metrics_ok, "reloaded model does not reproduce the evaluated scores"

    csv_hash_after = file_sha256(csv_path)
    assert csv_hash_before == csv_hash_after, "raw dataset changed!"

    # --- 6. Reports ---------------------------------------------------------------------
    payload = {
        "created_utc": metadata["created_utc"], "final_model": {k: sel[k] for k in ("label", "config_id", "run_id", "family", "dataset_scenario", "feature_config", "strategy")},
        "decision_threshold": final_threshold, "registry": registry, "final_evaluation_run_id": final_run_id,
        "validation_metrics": val_metrics, "test_metrics": {"own": results["own"], "common": results["common"]},
        "bootstrap_ci": cis, "risk_config": risk_config.to_dict(), "risk_level_distribution_test": level_table.to_dict(orient="records"),
        "other_candidates_test_analysis_only": analysis.to_dict(orient="records"),
        "reload_check": {"scores_identical": reload_ok, "confusion_identical": reload_metrics_ok},
        "example_prediction": example, "files": {k: str(v) for k, v in paths.items()},
        "raw_csv_unchanged": csv_hash_before == csv_hash_after,
    }
    (settings.reports_dir / "final_evaluation.json").write_text(json.dumps(payload, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    (settings.reports_dir / "final_evaluation.md").write_text(
        render_markdown(sel, selection, results, cis, val_metrics, level_table, analysis, explain, figs, risk_config, registry, example, metadata, final_run_id), encoding="utf-8")

    print(f"\nTEST (de-duplicated, {len(y_c):,} rows, {int(y_c.sum())} frauds): PR-AUC {results['common']['pr_auc']:.4f} | "
          f"P {results['common']['precision']:.3f} R {results['common']['recall']:.3f} F1 {results['common']['f1']:.3f} | "
          f"TP {results['common']['tp']} FP {results['common']['fp']} FN {results['common']['fn']} TN {results['common']['tn']}")
    print(f"Registered: {registry['uri']} (version {registry['version']}); saved {paths['model']}")
    print("Wrote reports/final_evaluation.md and .json")
    return 0


def render_markdown(sel, selection, results, cis, val_metrics, level_table, analysis, explain, figs, risk_config, registry, example, metadata, final_run_id) -> str:
    c, o = results["common"], results["own"]
    ci = cis["common"]
    rel = lambda p: "figures/final/" + Path(p).name  # noqa: E731
    L: list[str] = []
    add = L.append
    add("# Final Evaluation Report (test set)")
    add("")
    add(f"_Generated {metadata['created_utc']} UTC. The model, its hyper-parameters and its decision threshold were frozen on **{selection['frozen_utc']}** from validation data "
        "(`models/selection.json`, hash-checked) before this script touched the test split. Nothing below changed the choice._")
    add("")
    add("## 1. Final model")
    add(f"- **{metadata['model_name']}** - {sel['label']} (config `{sel['config_id']}`), imbalance strategy `{sel['strategy']}`")
    add(f"- Registered as `{registry['name']}` version {registry['version']} (alias `{registry['alias']}`); MLflow candidate run `{sel['run_id']}`, evaluation run `{final_run_id}`")
    add(f"- Decision threshold **{sel['decision_threshold']:.4f}** on the model score, selected on validation (criterion {metadata['decision_threshold']['criterion'].upper()}). Prediction = SUSPICIOUS iff score >= threshold.")
    n_own = int(sum(val_metrics[f"val_{k}"] for k in ("tp", "fp", "tn", "fn")))
    n_common = int(sum(val_metrics[f"val_common_{k}"] for k in ("tp", "fp", "tn", "fn")))
    f_own = int(val_metrics["val_tp"] + val_metrics["val_fn"])
    f_common = int(val_metrics["val_common_tp"] + val_metrics["val_common_fn"])
    add(f"- Why this model: {selection['rule']} See `reports/model_comparison.md` for the full comparison.")
    add(f"- **Threshold vs. comparison data (methodological note).** The threshold was optimised (F2) on this model's *own* validation set, which for scenario A **keeps duplicated transactions** "
        f"({n_own:,} rows, {f_own} frauds). Candidates were *compared and ranked* on the **common de-duplicated validation set** ({n_common:,} rows, {f_common} frauds). "
        f"The two sets differ by {n_own - n_common:,} repeated rows ({f_own - f_common} frauds), so the threshold is tuned on slightly different data than the ranking metric. Both are validation data; the test set played no role in either. "
        "Because the shortlisted candidates are statistically tied, the final F2 tie-break (evaluated at a threshold tuned on the same validation data) is slightly optimistic. The threshold was not recomputed or changed.")
    add("")
    add("## 2. Test results")
    add("")
    add(f"Headline set = **de-duplicated test rows** ({c['n']:,} transactions, {c['n_fraud']} frauds): every distinct transaction counts once, so the numbers do not depend on the duplicate scenario. "
        f"The model's own test set ({o['n']:,} rows, {o['n_fraud']} frauds) is shown for completeness.")
    add("")
    rows = []
    for name, m in (("Test - de-duplicated", c), ("Test - own set", o)):
        rows.append({"set": name, "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"], "precision": m["precision"], "recall": m["recall"], "F1": m["f1"], "F2": m["f2"],
                     "TP": m["tp"], "FP": m["fp"], "TN": m["tn"], "FN": m["fn"], "FPR": m["fpr"]})
    rows.append({"set": "Validation - de-duplicated", "PR-AUC": val_metrics.get("val_common_pr_auc"), "ROC-AUC": val_metrics.get("val_common_roc_auc"),
                 "precision": val_metrics.get("val_common_precision"), "recall": val_metrics.get("val_common_recall"), "F1": val_metrics.get("val_common_f1"),
                 "F2": val_metrics.get("val_common_f2"), "TP": int(val_metrics["val_common_tp"]), "FP": int(val_metrics["val_common_fp"]),
                 "TN": int(val_metrics["val_common_tn"]), "FN": int(val_metrics["val_common_fn"]), "FPR": val_metrics.get("val_common_fpr")})
    add(md_table(pd.DataFrame(rows)))
    add("")
    add("**95% bootstrap intervals on the de-duplicated test set** (threshold fixed): "
        + "; ".join(f"{k.replace('_', '-')} {v['estimate']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]" for k, v in ci.items()))
    add("")
    add(f"With only {c['n_fraud']} frauds in the test set, one more or fewer detected fraud moves recall by ~{100 / max(c['n_fraud'], 1):.1f} points; the intervals above show the realistic uncertainty. "
        "The validation-to-test gap should be read against these intervals, not as a precise degradation measure.")
    add("")
    add(f"![Confusion matrix]({rel(figs['confusion_matrix_test_common'])})")
    add("")
    add(f"![PR curve]({rel(figs['pr_curve_test'])})")
    add("")
    add("## 3. Other candidates on test (analysis only - cannot change the choice)")
    add(md_table(analysis.head(15)))
    add("")
    add("Ranking the candidates on test and picking the winner would make the test set a second validation set, so this table is informational. "
        "It shows whether the validation ranking was plausible, not which model to deploy.")
    add("")
    add("## 4. Risk score (0-100)")
    p = risk_config.parameters
    add(f"- Mapping: piecewise-linear and monotone through anchors score {risk_config.score_min:.4g} -> 0, {risk_config.score_medium:.4g} -> 25 ({p['medium_anchor_source']}), "
        f"{risk_config.threshold:.4g} (decision threshold) -> 50, {risk_config.score_critical:.4g} -> 75 ({p['critical_anchor_source']}), {risk_config.score_max:.4g} -> 100. Anchors were calibrated on validation only.")
    add("- Levels: LOW [0,25), MEDIUM [25,50), HIGH [50,75), CRITICAL [75,100]. Risk >= 50 is exactly the model's SUSPICIOUS decision (checked on test).")
    add("- **The risk score is NOT the probability of fraud.** It is a rescaling of the model score. Even when a model was trained without class weighting, no calibration check (reliability curve, isotonic/Platt fit validated on held-out data) was performed, and the fraud rate of this dataset (0.17%) differs from any real portfolio. The number only orders transactions and places them relative to the decision threshold.")
    add("")
    add("Distribution on the de-duplicated test set (observed fraud share per level is an empirical count, not a model output):")
    add("")
    add(md_table(level_table))
    add("")
    add("## 5. Explainability")
    add("V1-V28 are anonymised PCA components: they have **no financial meaning** and importance values cannot be translated into business reasons. They show which components the model relies on, nothing more.")
    add("")
    if explain.get("native") is not None:
        add(f"Native importance ({explain['native']['kind'].iloc[0]}), top 10:")
        add("")
        add(md_table(explain["native"][["feature", "importance"]].head(10)))
        add("")
        add(f"![Native importance]({rel(figs['native_importance'])})")
        add("")
    perm = explain["permutation"]
    add(f"Permutation importance on **validation** (drop in PR-AUC when a feature is shuffled; {int(perm['n_repeats'].iloc[0])} repeats, all frauds + a random sample of normal rows, {int(perm['n_rows'].iloc[0]):,} rows in total), top 10:")
    add("")
    add(md_table(perm[["feature", "importance", "std"]].head(10)))
    add("")
    add(f"![Permutation importance]({rel(figs['permutation_importance'])})")
    add("")
    if "shap" in explain:
        add("SHAP (TreeExplainer on a validation sample: all frauds + 1,500 normal rows), mean |SHAP| top 10:")
        add("")
        add(md_table(explain["shap"].head(10)))
        add("")
        add(f"![SHAP summary]({rel(figs['shap_summary'])})")
        add("")
    add("## 6. Reproducibility and reload")
    add(f"- Seed {metadata['seed']}; library versions saved in `models/model_metadata.json` and in the MLflow runs (`config/environment.json`).")
    add("- `models/fraud_model.joblib` (full pipeline, takes raw features) and `models/model_metadata.json` were reloaded through `FraudPredictor.load()`; the reloaded model reproduced the test scores exactly (max difference <= 1e-12) and the same confusion matrix.")
    add("- Only load `.joblib` / MLflow cloudpickle models that you produced yourself (pickle can execute code).")
    add("")
    add("Example output of `FraudPredictor.predict` for one transaction:")
    add("")
    add("```json")
    add(json.dumps({k: v for k, v in example[0].items()}, indent=2, default=str))
    add("```")
    add("")
    add("## 7. How to reproduce / inspect")
    add("```powershell")
    add("python scripts/train.py            # selection sweep: all runs logged to MLflow (mlruns/)")
    add("python scripts/compare_models.py   # validation-only comparison, freezes models/selection.json")
    add("python scripts/evaluate.py         # test evaluation of the frozen model, registry, models/, reports")
    add("mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # then open http://127.0.0.1:5000")
    add("```")
    add("Run the commands from the project root. Experiment: `Financial_Fraud_Detection`; registered model: `fraud-detector` (alias `champion`).")
    add("")
    add("## 8. Limits")
    add("- The ULB dataset is a two-day extract from September 2013 of European card holders; behaviour in other periods or portfolios is not tested.")
    add("- Few frauds in each split (see intervals); one split and one seed. No cost model was provided, so F2 was a proxy for \"missing fraud is worse than a false alert\".")
    add("- No probability calibration was performed; thresholds may need re-tuning if the fraud rate changes.")
    add("- Feature semantics are anonymised; explanations are statistical, not causal.")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
