"""Feature selection, target separation, scaling and leakage-free fitting."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.schema import FEATURE_COLUMNS, V_COLUMNS
from src.preprocessing.features import (
    CONFIG_A,
    CONFIG_B,
    FEATURE_CONFIGS,
    get_feature_columns,
    prepare_xy,
    select_features,
    separate_target,
)
from src.preprocessing.pipeline import (
    build_preprocessor,
    fit_preprocessor,
    get_feature_names_out,
    load_preprocessor,
    save_preprocessor,
)
from tests.helpers import make_frame


@pytest.fixture(scope="module")
def frame():
    return make_frame(n=1000, n_fraud=50, seed=3)


# --- Feature selection ------------------------------------------------------------


def test_config_a_is_time_v_amount():
    cols = get_feature_columns(CONFIG_A)
    assert cols == ["Time", *V_COLUMNS, "Amount"] == FEATURE_COLUMNS
    assert len(cols) == 30


def test_config_b_has_no_time():
    cols = get_feature_columns(CONFIG_B)
    assert cols == [*V_COLUMNS, "Amount"]
    assert "Time" not in cols and len(cols) == 29


def test_no_config_contains_the_target():
    assert all("Class" not in cols for cols in FEATURE_CONFIGS.values())


def test_unknown_config_rejected():
    with pytest.raises(ValueError, match="Unknown feature configuration"):
        get_feature_columns("C")


@pytest.mark.parametrize("config", [CONFIG_A, CONFIG_B])
def test_select_features_returns_exact_columns_in_order(frame, config):
    X = select_features(frame, config)
    assert list(X.columns) == FEATURE_CONFIGS[config]
    assert len(X) == len(frame)


def test_select_features_returns_a_copy(frame):
    X = select_features(frame, CONFIG_A)
    X.iloc[0, 0] = -999
    assert frame.iloc[0]["Time"] != -999


def test_select_features_missing_column(frame):
    with pytest.raises(ValueError, match="missing feature columns"):
        select_features(frame.drop(columns=["V7"]), CONFIG_A)


# --- Target separation ------------------------------------------------------------


def test_target_separation(frame):
    X, y = prepare_xy(frame, CONFIG_A)
    assert "Class" not in X.columns
    assert y.name == "Class" and y.dtype == "int64"
    pd.testing.assert_series_equal(y, frame["Class"].astype("int64"))
    assert set(y.unique()) <= {0, 1}


def test_separate_target_requires_class_column(frame):
    with pytest.raises(ValueError, match="Class"):
        separate_target(frame.drop(columns=["Class"]))


# --- Scaling behaviour ------------------------------------------------------------


def test_time_and_amount_are_standardised_v_unchanged(frame):
    X, _ = prepare_xy(frame, CONFIG_A)
    out = fit_preprocessor(X, CONFIG_A).transform(X)

    assert isinstance(out, pd.DataFrame)
    for col in ("Time", "Amount"):
        assert abs(out[col].mean()) < 1e-9
        assert out[col].std(ddof=0) == pytest.approx(1.0, abs=1e-9)
    for col in V_COLUMNS:  # untouched
        np.testing.assert_array_equal(out[col].to_numpy(), X[col].to_numpy())


def test_config_b_scales_only_amount(frame):
    X, _ = prepare_xy(frame, CONFIG_B)
    pipe = fit_preprocessor(X, CONFIG_B)
    out = pipe.transform(X)
    assert "Time" not in out.columns
    assert abs(out["Amount"].mean()) < 1e-9
    assert sorted(get_feature_names_out(pipe)) == sorted(FEATURE_CONFIGS[CONFIG_B])


def test_output_feature_names_are_preserved_and_complete(frame):
    X, _ = prepare_xy(frame, CONFIG_A)
    pipe = fit_preprocessor(X, CONFIG_A)
    out = pipe.transform(X)
    assert list(out.columns) == get_feature_names_out(pipe)
    assert set(out.columns) == set(FEATURE_COLUMNS)
    assert out.shape == X.shape


def test_preprocessor_does_not_modify_its_input(frame):
    X, _ = prepare_xy(frame, CONFIG_A)
    before = X.copy()
    fit_preprocessor(X, CONFIG_A).transform(X)
    pd.testing.assert_frame_equal(X, before)


def test_fit_rejects_target_in_features(frame):
    with pytest.raises(ValueError, match="Class"):
        fit_preprocessor(frame[[*FEATURE_COLUMNS, "Class"]], CONFIG_A)


def test_fit_rejects_columns_not_matching_config(frame):
    with pytest.raises(ValueError, match="do not match"):
        fit_preprocessor(select_features(frame, CONFIG_B), CONFIG_A)


# --- No preprocessing leakage -----------------------------------------------------


def test_scaler_learns_from_training_data_only():
    """Validation data with a very different distribution must NOT influence the scaler."""
    frame = make_frame(n=600, n_fraud=30, seed=5, with_duplicates=False)
    train = frame.iloc[:400]
    valid = frame.iloc[400:].copy()
    valid["Amount"] = valid["Amount"] + 10_000  # strongly shifted

    X_train, _ = prepare_xy(train, CONFIG_A)
    X_valid, _ = prepare_xy(valid, CONFIG_A)
    pipe = fit_preprocessor(X_train, CONFIG_A)
    scaler = pipe.named_steps["preprocess"].named_transformers_["scale_time_amount"]

    amount_pos = list(scaler.feature_names_in_).index("Amount")
    assert scaler.mean_[amount_pos] == pytest.approx(train["Amount"].mean())
    pooled_mean = pd.concat([train["Amount"], valid["Amount"]]).mean()
    assert abs(scaler.mean_[amount_pos] - pooled_mean) > 1000  # clearly not fitted on valid data

    seen_before = scaler.n_samples_seen_
    out = pipe.transform(X_valid)
    assert scaler.n_samples_seen_ == seen_before          # transform() never refits
    assert out["Amount"].mean() > 10                      # shifted data stays shifted (not re-centred)


def test_build_preprocessor_is_unfitted():
    pipe = build_preprocessor(CONFIG_A)
    with pytest.raises(Exception):  # sklearn NotFittedError
        pipe.transform(make_frame(50, 5, with_duplicates=False)[FEATURE_COLUMNS])


# --- Saving / loading -------------------------------------------------------------


def test_save_and_load_preprocessor_roundtrip(frame, tmp_path):
    X, _ = prepare_xy(frame, CONFIG_A)
    pipe = fit_preprocessor(X, CONFIG_A)
    paths = save_preprocessor(pipe, tmp_path / "p", CONFIG_A, extra={"duplicate_scenario": "A_keep_all"})

    loaded = load_preprocessor(tmp_path / "p")
    pd.testing.assert_frame_equal(loaded.transform(X), pipe.transform(X))

    cfg = json.loads(paths["config"].read_text(encoding="utf-8"))
    assert cfg["input_columns"] == FEATURE_COLUMNS
    assert cfg["scaled_columns"] == ["Time", "Amount"]
    assert set(cfg["output_feature_names"]) == set(FEATURE_COLUMNS)
    assert cfg["scaler"]["mean"]["Amount"] == pytest.approx(X["Amount"].mean())
    assert cfg["fitted_on"] == "training split only"
    assert cfg["duplicate_scenario"] == "A_keep_all"


def test_load_preprocessor_missing_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        load_preprocessor(tmp_path)
