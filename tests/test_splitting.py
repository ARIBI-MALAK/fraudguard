"""Duplicate-group isolation, split integrity and reproducibility."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.report import file_sha256
from src.data.schema import FEATURE_COLUMNS
from src.preprocessing.features import CONFIG_A, CONFIG_B, FEATURE_CONFIGS
from src.preprocessing.pipeline import load_preprocessor
from src.preprocessing.prepare import (
    ASSIGNMENT_FILE,
    METADATA_FILE,
    load_assignment,
    load_prepared_split,
    preprocessor_dir,
    run_preparation,
)
from src.preprocessing.splitting import (
    SCENARIO_DEDUP,
    SCENARIO_KEEP_ALL,
    SCENARIOS,
    SPLIT_NAMES,
    build_split_assignment,
    compute_group_ids,
    split_row_positions,
    summarize_splits,
    verify_split,
)
from tests.helpers import make_frame


@pytest.fixture(scope="module")
def frame():
    return make_frame(n=4000, n_fraud=200, seed=11)


@pytest.fixture(scope="module")
def assignment(frame):
    return build_split_assignment(frame, seed=42)


# --- Group ids --------------------------------------------------------------------


def test_identical_features_share_a_group_id_regardless_of_label():
    df = make_frame(n=50, n_fraud=5, with_duplicates=False)
    df = pd.concat([df, df.iloc[[3]].assign(Class=1 - df.iloc[3]["Class"])], ignore_index=True)  # same features, other label
    ids = compute_group_ids(df[FEATURE_COLUMNS])
    assert ids[3] == ids[-1]
    assert len(set(ids)) == 50  # 51 rows, 50 distinct feature records


def test_different_rows_get_different_group_ids():
    df = make_frame(n=200, n_fraud=10, with_duplicates=False)
    assert len(set(compute_group_ids(df[FEATURE_COLUMNS]))) == 200


def test_a_single_changed_value_makes_a_new_group():
    df = make_frame(n=20, n_fraud=2, with_duplicates=False)
    dup = df.iloc[[0]].copy()
    dup.loc[dup.index[0], "V14"] += 1e-6
    ids = compute_group_ids(pd.concat([df, dup], ignore_index=True)[FEATURE_COLUMNS])
    assert ids[0] != ids[-1]


def test_group_ids_refuse_the_target_column(frame):
    with pytest.raises(ValueError, match="features only"):
        compute_group_ids(frame)  # contains Class


def test_group_count_matches_duplicate_count(frame):
    ids = compute_group_ids(frame[FEATURE_COLUMNS])
    assert len(frame) - len(set(ids)) == int(frame.duplicated(subset=FEATURE_COLUMNS).sum())


# --- Duplicate group isolation ----------------------------------------------------


def test_no_group_crosses_splits(frame, assignment):
    per_group = assignment.groupby("group_id")["split"].nunique()
    assert (per_group == 1).all()


def test_duplicate_rows_land_in_the_same_split(frame, assignment):
    """Every exact duplicate must be in the same split as its first occurrence."""
    key = frame[FEATURE_COLUMNS].apply(tuple, axis=1)
    first_split = assignment.groupby(key.to_numpy())["split"].agg(lambda s: set(s))
    assert all(len(s) == 1 for s in first_split)


def test_conflicting_label_group_stays_together(frame, assignment):
    """Identical features with different labels must also share a split."""
    g = assignment["group_id"].to_numpy()
    y = frame["Class"].to_numpy()
    mixed_groups = [grp for grp in np.unique(g) if len(set(y[g == grp])) > 1]
    assert mixed_groups, "fixture should contain a conflicting-label group"
    for grp in mixed_groups:
        assert assignment.loc[g == grp, "split"].nunique() == 1


def test_verify_split_passes_on_a_good_split(frame, assignment):
    result = verify_split(frame, assignment)
    assert result["passed"] is True
    assert result["groups_crossing_splits"] == 0
    assert result["identical_feature_records_shared_between_splits"] == 0
    assert result["all_rows_assigned"]


def test_verify_split_detects_leakage_in_a_naive_random_split(frame):
    """Negative control: a plain random row split MUST be reported as leaking."""
    rng = np.random.default_rng(0)
    naive = build_split_assignment(frame, seed=0)
    naive["split"] = pd.Categorical.from_codes(rng.choice(3, size=len(frame), p=[0.7, 0.15, 0.15]), categories=list(SPLIT_NAMES))
    result = verify_split(frame, naive)
    assert result["passed"] is False
    assert result["groups_crossing_splits"] > 0
    assert result["identical_feature_records_shared_between_splits"] > 0


# --- Split integrity --------------------------------------------------------------


def test_every_row_assigned_exactly_once(frame, assignment):
    assert len(assignment) == len(frame)
    assert assignment["row_id"].tolist() == list(range(len(frame)))
    assert assignment["split"].notna().all()
    positions = np.concatenate([split_row_positions(assignment, s) for s in SPLIT_NAMES])
    assert sorted(positions.tolist()) == list(range(len(frame)))  # disjoint and complete


def test_split_sizes_close_to_70_15_15(frame, assignment):
    sizes = assignment["split"].value_counts(normalize=True)
    assert sizes["train"] == pytest.approx(0.70, abs=0.02)
    assert sizes["validation"] == pytest.approx(0.15, abs=0.02)
    assert sizes["test"] == pytest.approx(0.15, abs=0.02)


def test_class_distribution_is_stratified(frame, assignment):
    overall = frame["Class"].mean()
    for split in SPLIT_NAMES:
        rows = frame.iloc[split_row_positions(assignment, split)]
        assert rows["Class"].sum() > 0
        assert rows["Class"].mean() == pytest.approx(overall, rel=0.1)


def test_summary_counts_are_consistent(frame, assignment):
    s = summarize_splits(frame, assignment)
    for scenario in SCENARIOS:
        splits = s[scenario]["splits"]
        for v in splits.values():
            assert v["normal"] + v["fraud"] == v["rows"]
        assert sum(v["rows"] for v in splits.values()) == s[scenario]["total"]["rows"]
    assert s[SCENARIO_KEEP_ALL]["total"]["rows"] == len(frame)
    assert s[SCENARIO_KEEP_ALL]["total"]["fraud"] == int(frame["Class"].sum())


def test_scenario_b_removes_exactly_the_exact_duplicates(frame, assignment):
    n_dup = int(frame.duplicated().sum())
    s = summarize_splits(frame, assignment)
    assert s[SCENARIO_DEDUP]["total"]["rows"] == len(frame) - n_dup
    removed = s["scenario_B_removed_rows"]["total"]
    assert removed["removed_rows"] == n_dup
    assert removed["removed_normal"] + removed["removed_fraud"] == n_dup
    dup_mask = frame.duplicated()
    assert removed["removed_fraud"] == int(frame.loc[dup_mask, "Class"].sum())


def test_scenario_b_is_subset_of_scenario_a_with_same_assignment(assignment):
    for split in SPLIT_NAMES:
        a = set(split_row_positions(assignment, split, SCENARIO_KEEP_ALL).tolist())
        b = set(split_row_positions(assignment, split, SCENARIO_DEDUP).tolist())
        assert b <= a


def test_scenario_b_has_no_duplicate_rows_left(frame, assignment):
    for split in SPLIT_NAMES:
        rows = frame.iloc[split_row_positions(assignment, split, SCENARIO_DEDUP)]
        assert not rows.duplicated().any()


def test_first_occurrence_is_the_one_kept(frame, assignment):
    kept = assignment["kept_in_dedup"].to_numpy()
    assert (kept == ~frame.duplicated(keep="first").to_numpy()).all()


@pytest.mark.parametrize("bad", [(0.5, 0.5), (0.7, 0.2, 0.2), (1.0, 0.0, 0.0), (0.8, 0.1, 0.1, 0.0)])
def test_invalid_fractions_rejected(frame, bad):
    with pytest.raises(ValueError, match="fractions"):
        build_split_assignment(frame, fractions=bad)


def test_unknown_method_and_empty_frame_rejected(frame):
    with pytest.raises(ValueError, match="Unknown split method"):
        build_split_assignment(frame, method="nope")
    with pytest.raises(ValueError, match="empty"):
        build_split_assignment(frame.iloc[0:0])


def test_sgkf_method_is_also_leak_free():
    df = make_frame(n=2000, n_fraud=100, seed=2)
    a = build_split_assignment(df, seed=1, method="sgkf")
    result = verify_split(df, a)
    assert result["passed"] and result["groups_crossing_splits"] == 0
    assert set(a["split"].unique()) == set(SPLIT_NAMES)


def test_limitation_is_reported_when_stratification_is_poor(frame, assignment):
    skewed = assignment.copy()
    fraud_rows = np.flatnonzero(frame["Class"].to_numpy() == 1)
    skewed.loc[fraud_rows, "split"] = "train"  # every fraud in train
    result = verify_split(frame, skewed)
    assert result["stratification_ok"] is False
    assert result["limitations"]


# --- Reproducibility --------------------------------------------------------------


def test_same_seed_gives_identical_split(frame):
    a = build_split_assignment(frame, seed=7)
    b = build_split_assignment(frame, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_split(frame):
    a = build_split_assignment(frame, seed=7)
    b = build_split_assignment(frame, seed=8)
    assert not (a["split"].to_numpy() == b["split"].to_numpy()).all()


def test_split_does_not_depend_on_row_order_of_labels_only_on_seed(frame):
    """Both seeds satisfy the integrity checks (not just a lucky one)."""
    for seed in (1, 2, 3):
        assert verify_split(frame, build_split_assignment(frame, seed=seed))["passed"]


# --- End-to-end artifacts ---------------------------------------------------------


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, frame):
    out = tmp_path_factory.mktemp("processed")
    csv = tmp_path_factory.mktemp("raw") / "data.csv"
    frame.to_csv(csv, index=False)
    sha = file_sha256(csv)
    meta = run_preparation(frame, out, seed=42, source_path=csv)
    return {"out": out, "meta": meta, "csv": csv, "sha": sha}


def test_artifacts_are_written(prepared):
    out = prepared["out"]
    assert (out / ASSIGNMENT_FILE).exists() and (out / METADATA_FILE).exists()
    for scenario in SCENARIOS:
        for config in FEATURE_CONFIGS:
            folder = preprocessor_dir(out, scenario, config)
            assert (folder / "preprocessor.joblib").exists()
            assert (folder / "preprocessing_config.json").exists()


def test_metadata_documents_the_run(prepared):
    meta = prepared["meta"]
    assert meta["random_seed"] == 42 and meta["split_method"] == "cumulative"
    assert meta["verification"]["passed"]
    assert set(meta["scenarios"]) == set(SCENARIOS)
    assert meta["source_csv"]["sha256"] == prepared["sha"]
    saved = json.loads((prepared["out"] / METADATA_FILE).read_text(encoding="utf-8"))
    assert saved["split_summary"] == json.loads(json.dumps(meta["split_summary"]))


def test_source_csv_is_not_modified(prepared):
    assert file_sha256(prepared["csv"]) == prepared["sha"]


def test_run_preparation_does_not_modify_the_dataframe(tmp_path, frame):
    before = frame.copy()
    run_preparation(frame, tmp_path, seed=1)
    pd.testing.assert_frame_equal(frame, before)


def test_saved_assignment_matches_in_memory_assignment(prepared, frame):
    loaded = load_assignment(prepared["out"])
    fresh = build_split_assignment(frame, seed=42)
    pd.testing.assert_frame_equal(loaded, fresh, check_dtype=False, check_categorical=False)


def test_saved_scaler_was_fitted_on_training_rows_only(prepared, frame):
    """The stored scaler statistics must equal the TRAINING-split statistics, not the full-data ones."""
    assignment = load_assignment(prepared["out"])
    for scenario in SCENARIOS:
        train = frame.iloc[split_row_positions(assignment, "train", scenario)]
        cfg = json.loads(
            (preprocessor_dir(prepared["out"], scenario, CONFIG_A) / "preprocessing_config.json").read_text(encoding="utf-8")
        )
        assert cfg["scaler"]["mean"]["Amount"] == pytest.approx(train["Amount"].mean())
        assert cfg["scaler"]["mean"]["Time"] == pytest.approx(train["Time"].mean())
        assert cfg["n_training_rows"] == len(train)
        assert cfg["scaler"]["mean"]["Amount"] != pytest.approx(frame["Amount"].mean(), abs=1e-9)
        assert cfg["duplicate_scenario"] == scenario


def test_load_prepared_split_returns_scaled_features_with_training_statistics(prepared, frame):
    X_train, y_train = load_prepared_split(frame, prepared["out"], "train", SCENARIO_KEEP_ALL, CONFIG_A)
    X_val, y_val = load_prepared_split(frame, prepared["out"], "validation", SCENARIO_KEEP_ALL, CONFIG_A)
    assert list(X_train.columns) and "Class" not in X_train.columns
    assert abs(X_train["Amount"].mean()) < 1e-9          # training data is exactly centred...
    assert abs(X_val["Amount"].mean()) > 1e-9            # ...validation data is not (no refit on it)
    assert len(X_train) == len(y_train) and len(X_val) == len(y_val)
    assert set(y_train.unique()) <= {0, 1}


def test_load_prepared_split_config_b_has_no_time(prepared, frame):
    X, _ = load_prepared_split(frame, prepared["out"], "test", SCENARIO_DEDUP, CONFIG_B)
    assert "Time" not in X.columns and X.shape[1] == 29


def test_load_prepared_split_unscaled(prepared, frame):
    X, _ = load_prepared_split(frame, prepared["out"], "test", SCENARIO_KEEP_ALL, CONFIG_A, transform=False)
    pos = split_row_positions(load_assignment(prepared["out"]), "test")
    pd.testing.assert_frame_equal(X, frame.iloc[pos][FEATURE_COLUMNS])


def test_load_prepared_split_rejects_a_different_dataset(prepared, frame):
    with pytest.raises(ValueError, match="rows"):
        load_prepared_split(frame.iloc[:100], prepared["out"], "train", SCENARIO_KEEP_ALL, CONFIG_A)


def test_preparation_is_reproducible(tmp_path, frame):
    run_preparation(frame, tmp_path / "one", seed=5)
    run_preparation(frame, tmp_path / "two", seed=5)
    pd.testing.assert_frame_equal(load_assignment(tmp_path / "one"), load_assignment(tmp_path / "two"))
    for scenario in SCENARIOS:
        for config in FEATURE_CONFIGS:
            c1 = json.loads((preprocessor_dir(tmp_path / "one", scenario, config) / "preprocessing_config.json").read_text(encoding="utf-8"))
            c2 = json.loads((preprocessor_dir(tmp_path / "two", scenario, config) / "preprocessing_config.json").read_text(encoding="utf-8"))
            assert c1 == c2
            p1 = load_preprocessor(preprocessor_dir(tmp_path / "one", scenario, config))
            p2 = load_preprocessor(preprocessor_dir(tmp_path / "two", scenario, config))
            X = frame[FEATURE_CONFIGS[config]]
            pd.testing.assert_frame_equal(p1.transform(X), p2.transform(X))


@pytest.mark.real_data
def test_real_dataset_split_is_leak_free_and_stratified():
    """Runs on the real CSV (skipped if it is not present)."""
    from src.config import get_settings
    from src.data.loader import load_dataset

    path = get_settings().dataset_path
    if not path.exists():
        pytest.skip(f"Real dataset not found at {path}")
    df = load_dataset(path)
    a = build_split_assignment(df, seed=42)
    result = verify_split(df, a)
    assert result["passed"] and result["stratification_ok"]
    s = summarize_splits(df, a)
    assert s["groups"]["n_groups"] == 283_726
    assert s["scenario_B_removed_rows"]["total"] == {"removed_rows": 1081, "removed_normal": 1062, "removed_fraud": 19}
