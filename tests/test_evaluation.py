"""Metrics, threshold selection, risk score and comparison rule (small synthetic arrays)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation import comparison as cmp
from src.evaluation.metrics import bootstrap_confidence_intervals, compute_metrics
from src.evaluation.thresholds import operating_points, select_threshold, threshold_study
from src.prediction.risk import RiskConfig, calibrate_risk_config, is_suspicious, risk_to_level, score_to_risk


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(900, dtype=int), np.ones(60, dtype=int)]
    s = np.r_[rng.beta(1, 8, 900), rng.beta(6, 2, 60)]
    return y, s


# --- metrics ---------------------------------------------------------------------------


def test_metrics_on_hand_computed_example():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    s = np.array([0.1, 0.2, 0.7, 0.3, 0.9, 0.8, 0.4, 0.6])
    m = compute_metrics(y, s, threshold=0.5)  # flagged: idx 2,4,5,7 -> TP=2 FP=2 FN=1 TN=3
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 3)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert m["fpr"] == pytest.approx(2 / 5)
    assert m["n_flagged"] == 4 and m["n_fraud"] == 3 and m["n"] == 8


def test_metrics_aucs_match_sklearn(scored):
    y, s = scored
    m = compute_metrics(y, s, 0.5)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, s))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, s))


def test_metrics_counts_add_up_and_threshold_is_inclusive(scored):
    y, s = scored
    m = compute_metrics(y, s, float(s[0]))
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(y)
    assert m["n_flagged"] == int((s >= s[0]).sum())  # score >= threshold is flagged


def test_metrics_single_class_gives_nan_aucs_not_error():
    m = compute_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5)
    assert np.isnan(m["roc_auc"])
    assert m["tp"] == 0


def test_metrics_reject_shape_mismatch_and_nan():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0.1, 0.2, 0.3]), 0.5)
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0.1, np.nan]), 0.5)


def test_bootstrap_interval_contains_estimate(scored):
    y, s = scored
    ci = bootstrap_confidence_intervals(y, s, 0.5, n_boot=200, seed=1)
    for k, v in ci.items():
        assert v["ci_low"] <= v["estimate"] <= v["ci_high"], k


# --- thresholds ------------------------------------------------------------------------


def test_threshold_is_selected_from_validation_scores_only(scored):
    y, s = scored
    r = select_threshold(y, s, criterion="f2")
    assert r.selected_on == "validation"
    assert 0 < r.threshold < 1
    # The chosen threshold has the best F2 among all candidate thresholds.
    study = threshold_study(y, s, n_points=400)
    assert r.f2 >= study["f2"].max() - 1e-9


def test_threshold_selection_ignores_any_other_data(scored):
    y, s = scored
    base = select_threshold(y, s, criterion="f1").threshold
    # Unrelated extra "test" arrays do not exist in the API: same input -> same output, deterministic.
    assert select_threshold(y.copy(), s.copy(), criterion="f1").threshold == base


def test_recall_at_precision_respects_floor(scored):
    y, s = scored
    r = select_threshold(y, s, criterion="recall_at_precision", min_precision=0.9)
    assert r.precision >= 0.9 or "fell back" in r.note


def test_unknown_criterion_rejected(scored):
    y, s = scored
    with pytest.raises(ValueError):
        select_threshold(y, s, criterion="accuracy")


def test_operating_points_have_expected_keys(scored):
    y, s = scored
    pts = operating_points(y, s)
    assert {"max_f1", "max_f2"} <= set(pts)
    assert pts["max_f2"]["recall"] >= pts["max_f1"]["recall"] - 1e-9  # F2 favours recall


# --- risk score ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def risk_config(scored):
    y, s = scored
    thr = select_threshold(y, s, criterion="f2").threshold
    return calibrate_risk_config(y, s, thr)


def test_risk_score_range_and_monotone(risk_config):
    s = np.linspace(-0.5, 1.5, 500)  # includes out-of-range values: they are clipped
    r = score_to_risk(s, risk_config)
    assert r.min() >= 0 and r.max() <= 100
    assert (np.diff(r) >= -1e-12).all()


def test_threshold_maps_to_50_and_decision_matches(risk_config, scored):
    _, s = scored
    assert score_to_risk(risk_config.threshold, risk_config) == pytest.approx(50.0)
    assert np.array_equal(score_to_risk(s, risk_config) >= 50.0, is_suspicious(s, risk_config))


def test_risk_levels(risk_config):
    levels = risk_to_level(np.array([0.0, 24.99, 25.0, 49.99, 50.0, 74.99, 75.0, 100.0]), risk_config)
    assert list(levels) == ["LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH", "CRITICAL", "CRITICAL"]


def test_risk_config_roundtrip_and_validation(risk_config):
    assert RiskConfig.from_dict(risk_config.to_dict()) == risk_config
    with pytest.raises(ValueError):
        RiskConfig(0.0, 0.6, 0.5, 0.9, 1.0)  # anchors not increasing
    with pytest.raises(ValueError):
        calibrate_risk_config(np.array([0, 1]), np.array([0.2, 0.8]), threshold=1.5)


# --- comparison rule -------------------------------------------------------------------


def _table(rows):
    cols = ["run_id", "val_common_pr_auc", "val_common_f2", "val_common_precision"]
    return pd.DataFrame(rows, columns=cols)


def test_selection_prefers_f2_inside_tolerance_and_ranks_by_pr_auc_outside():
    t = _table([("a", 0.850, 0.70, 0.9), ("b", 0.845, 0.80, 0.8), ("c", 0.700, 0.95, 0.9)])
    out = cmp.select_final_candidate(t, tolerance=0.01)
    assert out["run_id"] == "b"                  # within 0.01 of the best -> higher F2 wins
    assert out["shortlist_run_ids"] == ["b", "a"]  # c is far below on PR-AUC
    assert cmp.select_final_candidate(t, tolerance=0.0)["run_id"] == "a"


def test_selection_ties_broken_by_precision():
    t = _table([("a", 0.85, 0.80, 0.7), ("b", 0.85, 0.80, 0.9)])
    assert cmp.select_final_candidate(t)["run_id"] == "b"


def test_selection_refuses_test_metrics_and_empty_tables():
    t = _table([("a", 0.85, 0.8, 0.9)])
    t["test_pr_auc"] = 0.9
    with pytest.raises(ValueError, match="test"):
        cmp.select_final_candidate(t)
    with pytest.raises(ValueError):
        cmp.select_final_candidate(_table([]))


def test_paired_bootstrap_identical_models_are_within_noise(scored):
    y, s = scored
    r = cmp.paired_bootstrap_delta(y, s, s, n_boot=50)
    assert r["delta"] == 0 and r["within_noise"]


def test_paired_bootstrap_detects_a_clearly_better_model(scored):
    y, s = scored
    rng = np.random.default_rng(1)
    r = cmp.paired_bootstrap_delta(y, s, rng.random(len(y)), n_boot=100)
    assert r["delta"] > 0.3 and not r["within_noise"] and r["p_a_better"] > 0.95


# --- markdown helper ---------------------------------------------------------------------


def test_markdown_table_formats_counts_as_integers():
    from src.evaluation.markdown import md_table

    df = pd.DataFrame({"model": ["a"], "precision": [0.91234567], "fp": [6.0], "fn": [13.0]})
    out = md_table(df)
    assert "| 0.9123 | 6 | 13 |" in out and out.splitlines()[1] == "|---|---|---|---|"
