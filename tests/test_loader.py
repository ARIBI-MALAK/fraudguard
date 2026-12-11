import pytest

from src.data.loader import load_dataset, split_features_target
from src.data.report import file_sha256
from src.data.schema import (
    FEATURE_COLUMNS,
    DatasetError,
    DatasetNotFoundError,
    DatasetSchemaError,
)
from src.data.synthetic import generate_synthetic_transactions


def test_missing_file_gives_helpful_error(tmp_path):
    missing = tmp_path / "nope.csv"
    with pytest.raises(DatasetNotFoundError) as exc:
        load_dataset(missing)
    msg = str(exc.value)
    assert str(missing) in msg
    assert "kaggle.com/datasets/mlg-ulb/creditcardfraud" in msg
    assert "data" in msg  # tells the user where to place it


def test_directory_path_rejected(tmp_path):
    with pytest.raises(DatasetError, match="not a file"):
        load_dataset(tmp_path)


def test_empty_file_rejected(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(empty)


def test_valid_csv_loads(valid_csv, valid_frame):
    df = load_dataset(valid_csv)
    assert df.shape == valid_frame.shape
    assert list(df.columns) == list(valid_frame.columns)


def test_quoted_class_column_is_parsed_as_numeric(tmp_path, valid_frame):
    """The real CSV stores Class as quoted text ("0"); it must still load as numbers."""
    path = tmp_path / "quoted.csv"
    valid_frame.to_csv(path, index=False, quoting=1)  # QUOTE_ALL
    df = load_dataset(path)
    assert df["Class"].dtype.kind in "if"
    assert set(df["Class"].unique()) <= {0, 1}


def test_nrows(valid_csv):
    assert len(load_dataset(valid_csv, nrows=10)) == 10


def test_wrong_columns_rejected_at_header(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(DatasetSchemaError) as exc:
        load_dataset(path)
    assert "missing_columns" in str(exc.value)
    assert "unexpected_columns" in str(exc.value)


def test_invalid_class_values_rejected(tmp_path, valid_frame):
    valid_frame.loc[2, "Class"] = 7
    path = tmp_path / "badclass.csv"
    valid_frame.to_csv(path, index=False)
    with pytest.raises(DatasetSchemaError, match="invalid_class_values"):
        load_dataset(path)


def test_non_numeric_value_rejected(tmp_path, valid_frame):
    path = tmp_path / "text.csv"
    valid_frame.to_csv(path, index=False)
    # corrupt one numeric cell in the first data line
    lines = path.read_text().splitlines()
    parts = lines[1].split(",")
    parts[1] = "not_a_number"
    lines[1] = ",".join(parts)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(DatasetSchemaError, match="invalid_dtype"):
        load_dataset(path)


def test_synthetic_data_is_rejected_as_real_dataset(tmp_path):
    """Synthetic and real data must never be mixed up."""
    path = tmp_path / "synthetic.csv"
    generate_synthetic_transactions(10, seed=1).to_csv(path, index=False)
    with pytest.raises(DatasetSchemaError) as exc:
        load_dataset(path)
    assert "synthetic_data_detected" in str(exc.value)


def test_validate_false_skips_checks(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("a,b\n1,2\n")
    assert list(load_dataset(path, validate=False).columns) == ["a", "b"]


def test_loading_does_not_modify_file(valid_csv):
    before = file_sha256(valid_csv)
    mtime = valid_csv.stat().st_mtime_ns
    load_dataset(valid_csv)
    assert file_sha256(valid_csv) == before
    assert valid_csv.stat().st_mtime_ns == mtime


def test_split_features_target_never_leaks_class(valid_frame):
    X, y = split_features_target(valid_frame)
    assert list(X.columns) == FEATURE_COLUMNS
    assert "Class" not in X.columns
    assert y.name == "Class" and len(X) == len(y)


def test_split_features_target_missing_column(valid_frame):
    with pytest.raises(DatasetSchemaError):
        split_features_target(valid_frame.drop(columns=["V3"]))


@pytest.mark.real_data
def test_real_dataset_loads_and_is_valid():
    """Runs against the real data/raw/creditcard.csv (skipped if it is not there)."""
    from src.config import get_settings

    path = get_settings().dataset_path
    if not path.exists():
        pytest.skip(f"Real dataset not found at {path}")
    df = load_dataset(path)
    assert df.shape == (284_807, 31)  # published size, verified against the actual file
    assert int((df["Class"] == 1).sum()) == 492
    assert set(df["Class"].unique()) == {0, 1}
