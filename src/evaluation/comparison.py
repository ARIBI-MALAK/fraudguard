"""Model comparison and the (frozen) final-model selection rule.

Everything here works on VALIDATION results only. The functions receive a table of runs
(one row per group-best run) with validation metrics; the test set is not involved.

SELECTION RULE (fixed before any test metric is looked at)
    1. Pool: the best run of every group (model family x scenario x feature configuration x
       imbalance strategy). Within a group the best hyper-parameters were already chosen by
       validation PR-AUC.
    2. Primary criterion: PR-AUC on the COMMON validation set (the de-duplicated validation
       rows, identical for all scenarios) - threshold-independent and comparable across
       scenarios, and each distinct transaction counts once.
    3. Shortlist: every candidate within ``tolerance`` (default 0.01) of the best PR-AUC.
       Differences smaller than that are inside the noise of a validation set with ~70
       frauds.
    4. Among the shortlist: highest F2 on the common validation set at the validation-chosen
       threshold (F2 weights recall more than precision). Ties: higher precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_TOLERANCE = 0.01

RULE_TEXT = (
    "Pool = best run of each group (model x scenario x features x imbalance strategy). "
    "Rank by PR-AUC on the common de-duplicated validation set; shortlist candidates within "
    f"{DEFAULT_TOLERANCE} PR-AUC of the best; choose the shortlisted candidate with the highest F2 "
    "(validation, at its validation-selected threshold); ties -> higher precision."
)


def select_final_candidate(group_best: pd.DataFrame, tolerance: float = DEFAULT_TOLERANCE) -> dict[str, Any]:
    """Apply the frozen rule to a table of group-best runs. Returns the choice and the shortlist."""
    required = {"run_id", "val_common_pr_auc", "val_common_f2", "val_common_precision"}
    missing = required - set(group_best.columns)
    if missing:
        raise ValueError(f"group_best table is missing columns: {sorted(missing)}")
    if any(c.startswith("test_") for c in group_best.columns):
        raise ValueError("Selection must not use test metrics, but test_* columns were found.")
    if group_best.empty:
        raise ValueError("No candidates to select from.")

    best_ap = group_best["val_common_pr_auc"].max()
    shortlist = group_best[group_best["val_common_pr_auc"] >= best_ap - tolerance].copy()
    shortlist = shortlist.sort_values(["val_common_f2", "val_common_precision"], ascending=False)
    chosen = shortlist.iloc[0]
    return {
        "run_id": chosen["run_id"],
        "best_pr_auc": float(best_ap),
        "tolerance": tolerance,
        "shortlist_run_ids": shortlist["run_id"].tolist(),
        "n_candidates": int(len(group_best)),
        "rule": RULE_TEXT,
    }


def paired_bootstrap_delta(
    y: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 300, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap of PR-AUC(a) - PR-AUC(b) on the SAME rows.

    Returns the observed difference, a 95% percentile interval and the share of resamples in
    which ``a`` beats ``b``. If the interval contains 0, the difference is within noise.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].sum() == 0:
            continue
        deltas.append(average_precision_score(y[idx], scores_a[idx]) - average_precision_score(y[idx], scores_b[idx]))
    deltas = np.asarray(deltas)
    observed = average_precision_score(y, scores_a) - average_precision_score(y, scores_b)
    return {
        "delta": float(observed),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_a_better": float((deltas > 0).mean()),
        "within_noise": bool(np.percentile(deltas, 2.5) <= 0 <= np.percentile(deltas, 97.5)),
    }


def bootstrap_pr_auc_ci(y: np.ndarray, scores: np.ndarray, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --- Effect tables (validation, common set) ------------------------------------------

_KEYS = ["family", "scenario", "features", "strategy"]


def best_per_family(group_best: pd.DataFrame, metric: str = "val_common_pr_auc") -> pd.DataFrame:
    """Best group-best run of each model family."""
    idx = group_best.groupby("family")[metric].idxmax()
    return group_best.loc[idx].sort_values(metric, ascending=False)


def main_strategy_runs(group_best: pd.DataFrame) -> pd.DataFrame:
    """Group-best runs using the main imbalance strategy (class weighting; unsupervised for IF)."""
    return group_best[group_best["strategy"].isin(["class_weight", "unsupervised"])]


def scenario_effect(group_best: pd.DataFrame, metric: str = "val_common_pr_auc") -> pd.DataFrame:
    """A (with duplicates) minus B (de-duplicated) for each family x features, same validation rows."""
    d = main_strategy_runs(group_best)
    piv = d.pivot_table(index=["family", "features"], columns="scenario", values=metric)
    if {"A", "B"} <= set(piv.columns):
        piv["A_minus_B"] = piv["A"] - piv["B"]
    return piv.reset_index()


def time_effect(group_best: pd.DataFrame, metric: str = "val_common_pr_auc") -> pd.DataFrame:
    """with_time minus no_time for each family x scenario, same validation rows."""
    d = main_strategy_runs(group_best)
    piv = d.pivot_table(index=["family", "scenario"], columns="features", values=metric)
    if {"with_time", "no_time"} <= set(piv.columns):
        piv["with_minus_without"] = piv["with_time"] - piv["no_time"]
    return piv.reset_index()


def imbalance_effect(group_best: pd.DataFrame) -> pd.DataFrame:
    """none vs class_weight vs smote for RF / XGBoost (best hyper-parameters of the class-weight group)."""
    d = group_best[group_best["family"].isin(["random_forest", "xgboost"])]
    cols = ["val_common_pr_auc", "val_common_precision", "val_common_recall", "val_common_f2"]
    return (
        d.pivot_table(index=["family", "scenario", "features"], columns="strategy", values=cols)
        .reorder_levels([1, 0], axis=1)
        .sort_index(axis=1)
        .reset_index()
    )


def duplicate_evaluation_effect(group_best: pd.DataFrame) -> pd.DataFrame:
    """How much does evaluating WITH duplicates (scenario A validation) change the measured PR-AUC?

    For scenario-A runs: PR-AUC on the full validation set (duplicates included) minus
    PR-AUC on the de-duplicated validation rows, same model, same threshold.
    """
    d = group_best[(group_best["scenario"] == "A") & group_best["strategy"].isin(["class_weight", "unsupervised"])].copy()
    d["val_minus_val_common"] = d["val_pr_auc"] - d["val_common_pr_auc"]
    return d[["family", "features", "val_pr_auc", "val_common_pr_auc", "val_minus_val_common"]].reset_index(drop=True)
