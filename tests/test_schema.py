import numpy as np
import pytest

from src.data.schema import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DatasetSchemaError,
    assert_valid_schema,
    validate_schema,
)


def codes(issues):
    return {i.code for i in issues}


def test_column_definitions():
    assert len(FEATURE_COLUMNS) == 30  # Time + V1..V28 + Amount
    assert FEATURE_COLUMNS[0] == "Time" and FEATURE_COLUMNS[-1] == "Amount"
    assert "V1" in FEATURE_COLUMNS and "V28" in FEATURE_COLUMNS
    assert TARGET_COLUMN == "Class"
    assert TARGET_COLUMN not in FEATURE_COLUMNS  # the target is never an input feature
    assert EXPECTED_COLUMNS == [*FEATURE_COLUMNS, "Class"]


def test_valid_frame_has_no_issues(valid_frame):
    assert validate_schema(valid_frame) == []
    assert_valid_schema(valid_frame)  # must not raise


def test_column_order_is_not_enforced(valid_frame):
    shuffled = valid_frame[list(reversed(valid_frame.columns))]
    assert validate_schema(shuffled) == []


def test_missing_column_detected(valid_frame):
    issues = validate_schema(valid_frame.drop(columns=["V5", "Amount"]))
    assert "missing_columns" in codes(issues)
    assert "V5" in issues[0].message and "Amount" in issues[0].message


def test_missing_target_only_allowed_when_not_required(valid_frame):
    no_target = valid_frame.drop(columns=["Class"])
    assert "missing_columns" in codes(validate_schema(no_target))
    assert validate_schema(no_target, require_target=False) == []


def test_unexpected_column_detected(valid_frame):
    valid_frame["Extra"] = 1
    assert "unexpected_columns" in codes(validate_schema(valid_frame))


def test_synthetic_marker_columns_are_flagged(valid_frame):
    valid_frame["is_synthetic"] = True
    assert "synthetic_data_detected" in codes(validate_schema(valid_frame))


def test_non_numeric_dtype_detected(valid_frame):
    valid_frame["Amount"] = valid_frame["Amount"].astype(str)
    valid_frame.loc[0, "Amount"] = "abc"
    issues = validate_schema(valid_frame)
    assert "invalid_dtype" in codes(issues)
    assert "Amount" in next(i for i in issues if i.code == "invalid_dtype").message


def test_boolean_column_rejected(valid_frame):
    valid_frame["V1"] = True
    assert "invalid_dtype" in codes(validate_schema(valid_frame))


@pytest.mark.parametrize("bad", [2, -1, 0.5])
def test_invalid_class_values_detected(valid_frame, bad):
    valid_frame["Class"] = valid_frame["Class"].astype("float64")
    valid_frame.loc[3, "Class"] = bad
    assert "invalid_class_values" in codes(validate_schema(valid_frame))


def test_nan_class_is_invalid(valid_frame):
    valid_frame["Class"] = valid_frame["Class"].astype("float64")
    valid_frame.loc[0, "Class"] = np.nan
    assert "invalid_class_values" in codes(validate_schema(valid_frame))


def test_float_zero_one_class_is_valid(valid_frame):
    valid_frame["Class"] = valid_frame["Class"].astype("float64")
    assert validate_schema(valid_frame) == []


def test_empty_dataset_detected(valid_frame):
    assert "empty_dataset" in codes(validate_schema(valid_frame.iloc[0:0]))


def test_assert_valid_schema_raises_with_all_issues(valid_frame):
    bad = valid_frame.drop(columns=["V1"])
    bad["Extra"] = 0
    with pytest.raises(DatasetSchemaError) as exc:
        assert_valid_schema(bad, source="x.csv")
    msg = str(exc.value)
    assert "missing_columns" in msg and "unexpected_columns" in msg and "x.csv" in msg
    assert len(exc.value.issues) == 2
