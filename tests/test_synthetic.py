import pandas as pd
import pytest

from src.config import get_settings
from src.data.schema import FEATURE_COLUMNS, validate_schema
from src.data.synthetic import (
    PROFILE_ANOMALOUS,
    PROFILE_TYPICAL,
    generate_synthetic_transactions,
    save_synthetic_dataset,
    to_api_payloads,
)


def test_shape_and_columns():
    df = generate_synthetic_transactions(200, seed=1)
    assert len(df) == 200
    assert list(df.columns) == [*FEATURE_COLUMNS, "is_synthetic", "synthetic_profile"]
    assert not df[FEATURE_COLUMNS].isna().any().any()


def test_never_contains_class_label():
    df = generate_synthetic_transactions(50, seed=1)
    assert "Class" not in df.columns


def test_all_rows_labelled_synthetic():
    df = generate_synthetic_transactions(50, seed=1)
    assert df["is_synthetic"].all()
    assert set(df["synthetic_profile"]) <= {PROFILE_TYPICAL, PROFILE_ANOMALOUS}


def test_anomalous_fraction_is_respected():
    df = generate_synthetic_transactions(200, anomalous_fraction=0.25, seed=3)
    assert (df["synthetic_profile"] == PROFILE_ANOMALOUS).sum() == 50
    assert (generate_synthetic_transactions(20, anomalous_fraction=0, seed=3)["synthetic_profile"] == PROFILE_TYPICAL).all()
    assert (generate_synthetic_transactions(20, anomalous_fraction=1, seed=3)["synthetic_profile"] == PROFILE_ANOMALOUS).all()


def test_reproducible_with_same_seed_and_different_otherwise():
    a = generate_synthetic_transactions(30, seed=7)
    b = generate_synthetic_transactions(30, seed=7)
    c = generate_synthetic_transactions(30, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a[FEATURE_COLUMNS].equals(c[FEATURE_COLUMNS])


def test_value_ranges_are_sane():
    df = generate_synthetic_transactions(500, seed=2)
    assert (df["Amount"] >= 0).all()
    assert df["Time"].between(0, 172_800).all()
    assert df["Time"].is_monotonic_increasing


@pytest.mark.parametrize("n", [0, -5, 1.5, "10"])
def test_invalid_n_rejected(n):
    with pytest.raises(ValueError):
        generate_synthetic_transactions(n)


@pytest.mark.parametrize("fraction", [-0.1, 1.1])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError):
        generate_synthetic_transactions(10, anomalous_fraction=fraction)


def test_synthetic_features_match_model_schema_without_metadata():
    df = generate_synthetic_transactions(10, seed=1)
    # Feature part validates against the inference schema (no Class needed).
    assert validate_schema(df[FEATURE_COLUMNS], require_target=False) == []


def test_api_payloads_are_flagged_synthetic_and_label_free():
    df = generate_synthetic_transactions(5, seed=1)
    payloads = to_api_payloads(df)
    assert len(payloads) == 5
    for p in payloads:
        assert set(p) == {*FEATURE_COLUMNS, "is_synthetic"}
        assert p["is_synthetic"] is True
        assert "Class" not in p
        assert all(isinstance(p[c], float) for c in FEATURE_COLUMNS)


def test_api_payloads_missing_columns():
    with pytest.raises(ValueError):
        to_api_payloads(pd.DataFrame({"Time": [1.0]}))


def test_save_writes_csv_in_given_location(tmp_path):
    df = generate_synthetic_transactions(10, seed=1)
    out = save_synthetic_dataset(df, tmp_path / "synth.csv")
    assert out.exists()
    assert len(pd.read_csv(out)) == 10


def test_save_refuses_real_dataset_locations():
    df = generate_synthetic_transactions(5, seed=1)
    raw_dir = get_settings().raw_data_dir
    with pytest.raises(ValueError, match="separate"):
        save_synthetic_dataset(df, raw_dir / "anything.csv")
    with pytest.raises(ValueError, match="separate"):
        save_synthetic_dataset(df, raw_dir.parent / "synthetic" / "creditcard.csv")


def test_save_refuses_frames_not_marked_synthetic(tmp_path):
    df = generate_synthetic_transactions(5, seed=1).drop(columns=["is_synthetic"])
    with pytest.raises(ValueError, match="is_synthetic"):
        save_synthetic_dataset(df, tmp_path / "x.csv")


def test_generator_never_reads_the_real_dataset(monkeypatch):
    """Synthetic generation must be fully independent of the real CSV."""

    def boom(*args, **kwargs):
        raise AssertionError("generator must not read any CSV")

    monkeypatch.setattr(pd, "read_csv", boom)
    generate_synthetic_transactions(10, seed=1)
