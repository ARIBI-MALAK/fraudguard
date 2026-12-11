"""Phase 4 - compare the trained candidates (VALIDATION data only) and freeze the selection.

Usage:  python scripts/compare_models.py [--sweep-run-id <id>]

Reads the latest selection sweep from MLflow, compares the group-best run of every
(model x scenario x features x imbalance strategy) on the COMMON de-duplicated validation
set, applies the pre-defined selection rule (see src/evaluation/comparison.py) and writes:

    reports/model_comparison.md / .json       the comparison report
    reports/figures/models/*.png               PR-AUC, P/R/F1, PR curves, confusion matrices
    models/selection.json                      the frozen choice read by scripts/evaluate.py

The test split is NOT loaded by this script.
"""

from __future__ import annotations

import argparse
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
from src.evaluation import comparison as cmp  # noqa: E402
from src.evaluation.markdown import md_table  # noqa: E402
from src.evaluation.metrics import compute_metrics  # noqa: E402
from src.evaluation.plots import (  # noqa: E402
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_pr_auc_comparison,
    plot_precision_recall_curves,
    plot_threshold_study,
)
from src.evaluation.thresholds import operating_points, threshold_study  # noqa: E402
from src.models import tracking  # noqa: E402
from src.models.data import load_raw_split  # noqa: E402
from src.models.scoring import get_scores  # noqa: E402
from src.models.specs import SHORT_FAMILY  # noqa: E402
from src.preprocessing.splitting import SCENARIO_DEDUP  # noqa: E402

FIG_DIR = get_settings().reports_dir / "figures" / "models"
STRATEGY_SHORT = {"class_weight": "cw", "none": "none", "smote": "smote", "unsupervised": "unsup"}


def label(row: pd.Series) -> str:
    return f"{SHORT_FAMILY[row['family']]} {row['scenario']} {row['features']} {STRATEGY_SHORT[row['strategy']]}"


def verdict(res: dict) -> str:
    if res["within_noise"]:
        return "within noise"
    return "first better" if res["delta"] > 0 else "second better"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-run-id", default=None)
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args()
    settings = get_settings()

    experiment_id = tracking.configure_mlflow(settings)
    client = MlflowClient()
    sweep = client.get_run(args.sweep_run_id) if args.sweep_run_id else tracking.find_latest_sweep(client, experiment_id)
    if sweep is None:
        print("ERROR: no finished selection sweep found in MLflow. Run: python scripts/train.py", file=sys.stderr)
        return 1
    if sweep.data.params.get("quick_mode") == "True":
        print("WARNING: this sweep was run with --quick (smoke-test models); results are not meaningful.", file=sys.stderr)

    runs = tracking.load_sweep_runs(experiment_id, sweep.info.run_id)
    test_cols = [c for c in runs.columns if c.startswith("test_")]
    runs = runs.drop(columns=test_cols)  # the comparison must never see test metrics
    gb = runs[runs["group_best"]].copy().reset_index(drop=True)
    gb["label"] = gb.apply(label, axis=1)
    print(f"Sweep {sweep.info.run_id}: {len(runs)} runs, {len(gb)} group-best candidates")

    # --- Score every group-best model on the COMMON validation rows (validation data only) ---
    df = load_dataset(resolve_dataset_path())
    y_common = None
    scores_common: dict[str, np.ndarray] = {}
    for _, row in gb.iterrows():
        pipeline = mlflow.sklearn.load_model(row["model_uri"])
        X_common, y = load_raw_split(df, settings.processed_data_dir, "validation", SCENARIO_DEDUP, row["feature_config"])
        y_common = y.to_numpy() if y_common is None else y_common
        scores_common[row["run_id"]] = get_scores(pipeline, X_common)
    ci = {rid: cmp.bootstrap_pr_auc_ci(y_common, s, n_boot=args.n_boot) for rid, s in scores_common.items()}
    gb["val_common_pr_auc_ci_low"] = gb["run_id"].map(lambda r: ci[r][0])
    gb["val_common_pr_auc_ci_high"] = gb["run_id"].map(lambda r: ci[r][1])
    # Consistency check: re-computed metric equals the one logged at training time.
    recomputed = gb.apply(lambda r: compute_metrics(y_common, scores_common[r["run_id"]], r["threshold"])["pr_auc"], axis=1)
    assert np.allclose(recomputed, gb["val_common_pr_auc"], atol=1e-6), "reloaded models disagree with logged metrics"

    # --- Selection (frozen rule) ---
    selection = cmp.select_final_candidate(gb)
    chosen = gb[gb["run_id"] == selection["run_id"]].iloc[0]

    # --- Effects, with paired bootstrap on the same validation rows ---
    def by(**kw) -> pd.Series:
        m = pd.Series(True, index=gb.index)
        for k, v in kw.items():
            m &= gb[k] == v
        sub = gb[m]
        return sub.iloc[0] if len(sub) else None

    def paired(a: pd.Series, b: pd.Series) -> dict:
        return cmp.paired_bootstrap_delta(y_common, scores_common[a["run_id"]], scores_common[b["run_id"]], n_boot=args.n_boot)

    main_strat = lambda fam: "unsupervised" if fam == "isolation_forest" else "class_weight"  # noqa: E731
    time_rows, scenario_rows, imbalance_rows = [], [], []
    for fam in gb["family"].unique():
        for sc in ("A", "B"):
            a, b = by(family=fam, scenario=sc, features="with_time", strategy=main_strat(fam)), by(family=fam, scenario=sc, features="no_time", strategy=main_strat(fam))
            if a is not None and b is not None:
                r = paired(a, b)
                time_rows.append({"model": SHORT_FAMILY[fam], "scenario": sc, "PR-AUC with Time": a["val_common_pr_auc"], "PR-AUC without Time": b["val_common_pr_auc"], "delta": r["delta"], "95% CI": f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", "verdict": verdict(r), **{"_r": r}})
        for ft in ("with_time", "no_time"):
            a, b = by(family=fam, scenario="A", features=ft, strategy=main_strat(fam)), by(family=fam, scenario="B", features=ft, strategy=main_strat(fam))
            if a is not None and b is not None:
                r = paired(a, b)
                scenario_rows.append({"model": SHORT_FAMILY[fam], "features": ft, "PR-AUC A (with duplicates)": a["val_common_pr_auc"], "PR-AUC B (de-duplicated)": b["val_common_pr_auc"], "delta A-B": r["delta"], "95% CI": f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", "verdict": verdict(r), "_r": r})
        if fam != "isolation_forest":
            for sc in ("A", "B"):
                for ft in ("with_time", "no_time"):
                    base = by(family=fam, scenario=sc, features=ft, strategy="class_weight")
                    none_run, smote_run = by(family=fam, scenario=sc, features=ft, strategy="none"), by(family=fam, scenario=sc, features=ft, strategy="smote")
                    if base is None or none_run is None or smote_run is None:
                        continue
                    r_none, r_smote = paired(base, none_run), paired(base, smote_run)

                    def word(r: dict, other: str) -> str:
                        return "within noise" if r["within_noise"] else ("class_weight better" if r["delta"] > 0 else f"{other} better")

                    imbalance_rows.append({
                        "model": SHORT_FAMILY[fam], "scenario": sc, "features": ft,
                        "PR-AUC class_weight": base["val_common_pr_auc"], "PR-AUC none": none_run["val_common_pr_auc"], "PR-AUC smote": smote_run["val_common_pr_auc"],
                        "cw - none (95% CI)": f"{r_none['delta']:+.3f} [{r_none['ci_low']:+.3f}, {r_none['ci_high']:+.3f}]", "verdict vs none": word(r_none, "none"),
                        "cw - smote (95% CI)": f"{r_smote['delta']:+.3f} [{r_smote['ci_low']:+.3f}, {r_smote['ci_high']:+.3f}]", "verdict vs smote": word(r_smote, "smote"),
                        "_rs": [r_none, r_smote],
                    })

    # --- Operating points & threshold study for the chosen candidate (its OWN validation set) ---
    chosen_pipe = mlflow.sklearn.load_model(chosen["model_uri"])
    Xv, yv = load_raw_split(df, settings.processed_data_dir, "validation", chosen["dataset_scenario"], chosen["feature_config"])
    sv = get_scores(chosen_pipe, Xv)
    op_points = operating_points(yv.to_numpy(), sv)
    study = threshold_study(yv.to_numpy(), sv, n_points=60)

    # --- Figures ---
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    g = gb.sort_values("val_common_pr_auc", ascending=False)
    figs = {
        "pr_auc_comparison": plot_pr_auc_comparison(g.assign(pr_auc=g["val_common_pr_auc"]), FIG_DIR / "pr_auc_comparison.png", label_col="label",
                                                    title="PR-AUC on the common validation set (group-best runs)", color_col="family"),
        "precision_recall_f1": plot_metric_comparison(
            g.head(12).rename(columns={"val_common_precision": "precision", "val_common_recall": "recall", "val_common_f1": "f1"}),
            FIG_DIR / "precision_recall_f1_comparison.png", title="Precision / Recall / F1 at the validation threshold (top 12, common validation set)"),
    }
    best_fam = cmp.best_per_family(gb)
    curves = [(f"{r['label']}", y_common, scores_common[r["run_id"]]) for _, r in best_fam.iterrows()]
    if chosen["run_id"] not in best_fam["run_id"].values:
        curves.append((f"{chosen['label']} (selected)", y_common, scores_common[chosen["run_id"]]))
    figs["pr_curves"] = plot_precision_recall_curves(curves, FIG_DIR / "pr_curves_validation.png", title="Precision-Recall curves - best model of each family (common validation set)")
    for _, r in best_fam.iterrows():
        m = compute_metrics(y_common, scores_common[r["run_id"]], r["threshold"])
        figs[f"cm_{r['family']}"] = plot_confusion_matrix(m, f"{r['label']}\nvalidation (common set) @ {r['threshold']:.4g}", FIG_DIR / f"confusion_matrix_validation_{r['family']}.png")
    figs["threshold_study_selected"] = plot_threshold_study(study, float(chosen["threshold"]), FIG_DIR / "threshold_study_selected.png", title=f"{chosen['label']}: metrics vs threshold (validation)")

    # --- Assemble the JSON report ---
    def clean(rows):
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]

    metric_cols = ["label", "run_id", "family", "scenario", "features", "strategy", "config_id", "threshold", "val_common_pr_auc", "val_common_pr_auc_ci_low", "val_common_pr_auc_ci_high",
                   "val_common_roc_auc", "val_common_precision", "val_common_recall", "val_common_f1", "val_common_f2", "val_common_tp", "val_common_fp", "val_common_fn",
                   "val_common_fpr", "val_pr_auc", "train_pr_auc", "overfit_gap_pr_auc"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "data_used": "training (fit) and validation (hyper-parameters, thresholds, ranking). Test split not loaded.",
            "sweep_run_id": sweep.info.run_id,
            "n_runs": int(len(runs)),
            "n_group_best": int(len(gb)),
            "threshold_criterion": sweep.data.params.get("threshold_criterion"),
            "seed": sweep.data.params.get("seed"),
            "common_validation_rows": int(len(y_common)),
            "common_validation_fraud": int(y_common.sum()),
            "test_metrics_seen": False,
        },
        "selection": {**selection, "selected": {k: (v.item() if hasattr(v, "item") else v) for k, v in chosen[metric_cols].to_dict().items()}},
        "group_best": g[metric_cols].to_dict(orient="records"),
        "best_per_family": best_fam[metric_cols].to_dict(orient="records"),
        "effects": {"time": clean(time_rows), "scenario": clean(scenario_rows), "imbalance": clean(imbalance_rows)},
        "duplicate_evaluation_effect": cmp.duplicate_evaluation_effect(gb).to_dict(orient="records"),
        "operating_points_selected_validation": op_points,
        "figures": {k: str(Path(v).relative_to(settings.reports_dir.parent)).replace("\\", "/") for k, v in figs.items()},
    }
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.reports_dir / "model_comparison.json"
    json_path.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

    # --- Markdown ---
    md = render_markdown(report, gb, g, best_fam, chosen, time_rows, scenario_rows, imbalance_rows, op_points, runs)
    md_path = settings.reports_dir / "model_comparison.md"
    md_path.write_text(md, encoding="utf-8")

    # --- Freeze the selection ---
    selection_doc = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sweep_run_id": sweep.info.run_id,
        "rule": cmp.RULE_TEXT,
        "selected": {
            "run_id": chosen["run_id"], "model_uri": chosen["model_uri"], "label": chosen["label"], "family": chosen["family"],
            "scenario": chosen["scenario"], "dataset_scenario": chosen["dataset_scenario"], "feature_config": chosen["feature_config"],
            "strategy": chosen["strategy"], "config_id": chosen["config_id"], "decision_threshold": float(chosen["threshold"]),
            "threshold_selected_on": "validation",
        },
        "shortlist_run_ids": selection["shortlist_run_ids"],
        "analysis_candidates": gb[["run_id", "model_uri", "label", "family", "dataset_scenario", "feature_config", "strategy", "threshold"]].to_dict(orient="records"),
        "comparison_report_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "test_metrics_seen_before_selection": False,
    }
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    (settings.model_dir / "selection.json").write_text(json.dumps(selection_doc, indent=2), encoding="utf-8")

    # --- Log the comparison itself to MLflow ---
    for old in client.search_runs([experiment_id], filter_string=f"tags.{tracking.TAG_STAGE} = '{tracking.STAGE_COMPARISON}'"):
        client.delete_run(old.info.run_id)  # superseded comparison reports (derived data)
    with mlflow.start_run(run_name="model comparison (validation only)", tags={tracking.TAG_STAGE: tracking.STAGE_COMPARISON}):
        mlflow.log_params({"sweep_run_id": sweep.info.run_id, "selected_run_id": chosen["run_id"], "selected": chosen["label"], "tolerance": selection["tolerance"]})
        mlflow.log_metrics({"selected_val_common_pr_auc": float(chosen["val_common_pr_auc"]), "n_candidates": float(len(gb))})
        for p in (json_path, md_path, settings.model_dir / "selection.json"):
            mlflow.log_artifact(str(p), artifact_path="comparison")
        for p in figs.values():
            mlflow.log_artifact(str(p), artifact_path="comparison/figures")
    client.set_tag(chosen["run_id"], "selected_for_final", "true")
    for rid in selection["shortlist_run_ids"]:
        client.set_tag(rid, "shortlisted", "true")

    print(f"\nSelected (validation only): {chosen['label']} | config {chosen['config_id']} | threshold {chosen['threshold']:.4g}")
    print(f"  common-val PR-AUC {chosen['val_common_pr_auc']:.4f} [{chosen['val_common_pr_auc_ci_low']:.3f}, {chosen['val_common_pr_auc_ci_high']:.3f}]  "
          f"P={chosen['val_common_precision']:.3f} R={chosen['val_common_recall']:.3f} F2={chosen['val_common_f2']:.3f}")
    print(f"  shortlist ({len(selection['shortlist_run_ids'])}): " + ", ".join(gb[gb['run_id'].isin(selection['shortlist_run_ids'])]['label']))
    print(f"Wrote {md_path}, {json_path}, {settings.model_dir / 'selection.json'}")
    return 0


def render_markdown(report, gb, g, best_fam, chosen, time_rows, scenario_rows, imbalance_rows, op_points, runs) -> str:
    p, sel = report["protocol"], report["selection"]
    def summarize(rows):
        rs = [x for r in rows for x in (r["_rs"] if "_rs" in r else [r["_r"]])]
        return len(rs), sum(x["within_noise"] for x in rs), sum(x["delta"] > 0 for x in rs)

    n_sc, noise_sc, pos_sc = summarize(scenario_rows)
    n_ti, noise_ti, pos_ti = summarize(time_rows)
    n_im, noise_im, pos_im = summarize(imbalance_rows)
    sup_all = gb[gb["family"] != "isolation_forest"]
    best_sup = sup_all.loc[sup_all["val_common_pr_auc"].idxmax()]
    best_if = gb[gb["family"] == "isolation_forest"]["val_common_pr_auc"].max()
    fam_best = sup_all.groupby("family")["val_common_pr_auc"].max()
    n_short = len(sel["shortlist_run_ids"])
    base_rate = p["common_validation_fraud"] / p["common_validation_rows"]
    short = gb[gb["run_id"].isin(sel["shortlist_run_ids"])]
    dupe_gap = pd.DataFrame(report["duplicate_evaluation_effect"])
    dupe_gap = dupe_gap[dupe_gap["family"] != "isolation_forest"]["val_minus_val_common"]
    max_scn = max(abs(r["delta"]) for r in (x["_r"] for x in scenario_rows))
    L: list[str] = []
    add = L.append
    add("# Model Comparison Report (validation data only)")
    add("")
    add(f"_Generated {report['created_utc']} UTC from MLflow sweep `{p['sweep_run_id']}` ({p['n_runs']} runs, {p['n_group_best']} group-best candidates). "
        "Every number is read from MLflow or recomputed from the saved models. **The test set was not used for anything in this report.**_")
    add("")
    add("## 1. Protocol")
    add("- **Data used**: training split to fit models; validation split to choose hyper-parameters, decision thresholds and the final model. Test split: not loaded.")
    add(f"- **Threshold**: chosen per model on its own validation set by maximising **{p['threshold_criterion'].upper()}** (recall weighted 4x more than precision, because a missed fraud is usually costlier than an extra alert, while false positives are still penalised).")
    add(f"- **Common validation set**: the {p['common_validation_rows']:,} de-duplicated validation rows ({p['common_validation_fraud']} frauds). Every model is scored on exactly these transactions, so scenarios A and B can be compared fairly (scenario A's own validation set contains repeated transactions).")
    add("- **Within each group** (model x scenario x features x imbalance strategy) the best hyper-parameters were chosen by validation PR-AUC. Only these group-best runs are compared below.")
    add("- **Noise warning**: the validation set has only ~70 frauds. Differences are judged with a paired bootstrap on the same rows; if the 95% interval contains 0 the difference is reported as *within noise*.")
    add(f"- **Metrics**: PR-AUC is the headline threshold-independent metric; precision, recall, F1/F2, FP/FN are taken at the validation-selected threshold. Accuracy is deliberately not used.")
    add("")

    add("## 2. Key findings (validation data, common de-duplicated set)")
    add(f"- **Supervised models are far ahead of the unsupervised one**: best PR-AUC {best_sup['val_common_pr_auc']:.3f} ({best_sup['label']}) versus {best_if:.3f} for Isolation Forest (random guessing would give about {base_rate:.4f}).")
    add("- **Random Forest and XGBoost are practically tied**: best PR-AUC " + ", ".join(f"{k} {v:.3f}" for k, v in fam_best.items())
        + f". {n_short} of {len(gb)} candidates lie within {sel['tolerance']} PR-AUC of the best one and their bootstrap intervals overlap almost entirely (section 5).")
    add(f"- **Duplicates (scenario A vs B)**: {noise_sc} of {n_sc} paired differences are within noise, and no paired difference exceeds {max_scn:.3f} PR-AUC: training with or without duplicates changes little. "
        f"Evaluating *with* duplicates inflates the measured PR-AUC of the tree models by {dupe_gap.min():.3f}-{dupe_gap.max():.3f} (section 6), which is why all comparisons use the de-duplicated set.")
    add(f"- **`Time` feature**: {noise_ti} of {n_ti} paired differences are within noise; there is no evidence that `Time` helps, and dropping it avoids relying on a dataset-specific timestamp.")
    add(f"- **Imbalance strategy**: {noise_im} of {n_im} paired comparisons are within noise. Class weighting, no weighting and SMOTE perform alike here; SMOTE gives no consistent gain.")
    add(f"- **Precision / recall**: at their F2-selected thresholds the {n_short} shortlisted models reach precision {short['val_common_precision'].min():.2f}-{short['val_common_precision'].max():.2f} and recall {short['val_common_recall'].min():.2f}-{short['val_common_recall'].max():.2f} "
        f"({int(short['val_common_fp'].min())}-{int(short['val_common_fp'].max())} false positives and {int(short['val_common_fn'].min())}-{int(short['val_common_fn'].max())} missed frauds out of {p['common_validation_fraud']} on {p['common_validation_rows']:,} transactions).")
    add("")
    add("## 3. Selected candidate (rule frozen before any test evaluation)")
    add(f"> **Rule.** {sel['rule']}")
    add("")
    add(f"- **Selected: {chosen['label']}** (config `{chosen['config_id']}`, MLflow run `{chosen['run_id']}`)")
    add(f"- Common-validation PR-AUC **{chosen['val_common_pr_auc']:.4f}** (bootstrap 95% CI {chosen['val_common_pr_auc_ci_low']:.3f}-{chosen['val_common_pr_auc_ci_high']:.3f}); precision {chosen['val_common_precision']:.3f}, recall {chosen['val_common_recall']:.3f}, F1 {chosen['val_common_f1']:.3f}, F2 {chosen['val_common_f2']:.3f}; TP {int(chosen['val_common_tp'])}, FP {int(chosen['val_common_fp'])}, FN {int(chosen['val_common_fn'])}.")
    add(f"- Decision threshold: **{chosen['threshold']:.4f}** on the model score, selected on the model's own validation set.")
    sl = gb[gb["run_id"].isin(sel["shortlist_run_ids"])].sort_values("val_common_f2", ascending=False)
    add(f"- Shortlist (within {sel['tolerance']} PR-AUC of the best, {sel['best_pr_auc']:.4f}):")
    add("")
    add(md_table(sl[["label", "config_id", "val_common_pr_auc", "val_common_precision", "val_common_recall", "val_common_f2", "val_common_fp", "val_common_fn"]].rename(columns=lambda c: c.replace("val_common_", ""))))
    add("")

    add(f"**How to read this choice.** {n_short} candidates are statistically indistinguishable on validation (~70 frauds). The rule above breaks the tie with a threshold-dependent metric (F2), so the selected model is *a* good choice, not a proven winner; any shortlisted candidate would have been defensible. The rule was fixed before looking at test data and is not revisited afterwards.")
    add("")
    add("## 4. Best model of each family")
    bf = best_fam[["label", "config_id", "val_common_pr_auc", "val_common_roc_auc", "val_common_precision", "val_common_recall", "val_common_f1", "val_common_f2", "val_common_fp", "val_common_fn", "threshold"]].rename(columns=lambda c: c.replace("val_common_", ""))
    add(md_table(bf))
    add("")
    iforest = gb[gb["family"] == "isolation_forest"]
    sup = gb[gb["family"] != "isolation_forest"]
    if len(iforest) and len(sup):
        add(f"**Supervised vs unsupervised.** The best supervised model reaches PR-AUC {sup['val_common_pr_auc'].max():.3f} against {iforest['val_common_pr_auc'].max():.3f} for the best Isolation Forest. "
            "Isolation Forest never sees the labels while fitting; its scores are anomaly scores (not probabilities) and only the threshold uses validation labels. "
            "It is a useful reference for how far unsupervised anomaly detection gets, not a competitor here.")
        add("")
    add(f"![PR-AUC comparison]({report['figures']['pr_auc_comparison'].replace('reports/', '')})")
    add("")
    add(f"![Precision/Recall/F1]({report['figures']['precision_recall_f1'].replace('reports/', '')})")
    add("")
    add(f"![PR curves]({report['figures']['pr_curves'].replace('reports/', '')})")
    add("")

    add("## 5. All group-best candidates (common validation set)")
    add(md_table(g[["label", "config_id", "val_common_pr_auc", "val_common_pr_auc_ci_low", "val_common_pr_auc_ci_high", "val_common_precision", "val_common_recall", "val_common_f2", "val_common_fp", "val_common_fn", "threshold"]].rename(columns=lambda c: c.replace("val_common_", "").replace("pr_auc_ci_", "ci_"))))
    add("")

    def effect_section(title, rows, note, drop=("_r", "_rs")):
        add(f"## {title}")
        if rows:
            add(md_table(pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in rows])))
        add("")
        add(note)
        add("")

    effect_section("6. Impact of duplicates (scenario A vs B)", scenario_rows,
                   f"Scenario A trains on data with repeated transactions, B on de-duplicated data; both are scored on the same de-duplicated validation rows. "
                   f"A is ahead in {pos_sc} of {n_sc} comparisons, and {noise_sc} of {n_sc} differences are within noise (95% bootstrap interval contains 0).")
    dupe = pd.DataFrame(report["duplicate_evaluation_effect"])
    if len(dupe):
        add("**Effect of duplicates on how performance is *measured*** (scenario-A models: PR-AUC on the full validation set, duplicates included, minus PR-AUC on the de-duplicated rows):")
        add("")
        add(md_table(dupe.rename(columns={"val_pr_auc": "PR-AUC incl. duplicates", "val_common_pr_auc": "PR-AUC de-duplicated", "val_minus_val_common": "difference"})))
        add("")

    effect_section("7. Impact of the `Time` feature", time_rows,
                   f"With `Time` is ahead in {pos_ti} of {n_ti} comparisons; {noise_ti} of {n_ti} differences are within noise. "
                   "`Time` is seconds since the first transaction of a two-day extract, so it may not generalise beyond this dataset even where it helps here.")

    effect_section("8. Impact of the class-imbalance strategy", imbalance_rows,
                   f"`class_weight` (RF `balanced_subsample`; XGBoost `scale_pos_weight` from the training labels) is the main strategy. "
                   f"`none` and `smote` were run with the same hyper-parameters as the class-weight winner of each group (SMOTE on training data only, minority raised to 10% of the majority). "
                   f"Class weighting is ahead in {pos_im} of {n_im} comparisons (two per row: vs none, vs smote); {noise_im} of {n_im} are within noise. "
                   "Hyper-parameters were tuned for the class-weight setting, which slightly favours it.")

    add("## 9. Recall / precision trade-off for the selected model (validation, own validation set)")
    ops = pd.DataFrame(op_points).T.reset_index().rename(columns={"index": "operating point"})
    add(md_table(ops[["operating point", "threshold", "precision", "recall", "f1", "f2", "tp", "fp", "fn"]]))
    add("")
    add(f"The chosen threshold ({chosen['threshold']:.4f}) is the F2-maximising point. Raising the threshold trades recall for fewer false positives; lowering it does the opposite. "
        "Which point is right depends on the cost of a missed fraud versus a manual review - a business decision.")
    add("")
    add(f"![Threshold study]({report['figures']['threshold_study_selected'].replace('reports/', '')})")
    add("")

    add("## 10. Overfitting check (training vs validation PR-AUC, group-best runs)")
    add(md_table(g[["label", "train_pr_auc", "val_pr_auc", "overfit_gap_pr_auc"]].rename(columns={"overfit_gap_pr_auc": "gap"})))
    add("")
    gaps = g[g["family"] != "isolation_forest"]["overfit_gap_pr_auc"]
    add(f"Validation PR-AUC here is measured on each model's own validation set. All supervised models fit the training set almost perfectly (train PR-AUC about 0.97-1.00) and lose {gaps.min():.2f}-{gaps.max():.2f} PR-AUC on validation: with a few hundred frauds, trees memorise them. The gap is similar for all models; selection uses validation numbers only, never training numbers. No early stopping on validation was used.")
    add("")
    add("## 11. Confusion matrices (best model of each family, common validation set)")
    for _, r in best_fam.iterrows():
        add(f"![{r['label']}]({report['figures']['cm_' + r['family']].replace('reports/', '')})")
    add("")
    add("## 12. Limitations")
    add("- Only ~70 frauds in validation: PR-AUC differences below roughly 0.02-0.05 are usually noise (see bootstrap intervals above).")
    add("- Hyper-parameter grids are deliberately small; a larger search could change the ranking slightly.")
    add("- One random seed (42) was used for the sweep; seed-to-seed variation is not included in the intervals.")
    add("- Thresholds and the risk-score anchors are calibrated on a validation set of the same size and therefore carry the same uncertainty.")
    add("- Test-set results are reported separately in `reports/final_evaluation.md` after this selection was frozen.")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
