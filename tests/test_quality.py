import numpy as np
import pandas as pd

from src.data.quality import check_data_quality
from src.data.report import build_report, file_sha256, render_markdown


def codes(report):
    return {i.code for i in report.issues}


def test_clean_frame_has_no_issues(valid_frame):
    r = check_data_quality(valid_frame)
    assert r.is_valid and r.issues == []
    assert r.stats["missing_values_total"] == 0
    assert r.stats["duplicate_rows"] == 0
    assert r.stats["class_counts"] == {"0": 45, "1": 5}
    assert r.stats["fraud_rate_pct"] == 10.0


def test_missing_values_reported_as_warning(valid_frame):
    valid_frame.loc[1, "V2"] = np.nan
    valid_frame.loc[2, "V2"] = np.nan
    valid_frame.loc[3, "Amount"] = np.nan
    r = check_data_quality(valid_frame)
    assert r.is_valid  # warning only
    assert r.stats["missing_values_by_column"] == {"V2": 2, "Amount": 1}
    assert "missing_values" in codes(r)


def test_duplicates_are_reported_but_not_removed(valid_frame):
    with_dups = pd.concat([valid_frame, valid_frame.iloc[[0, 10, 10]]], ignore_index=True)
    snapshot = with_dups.copy()
    r = check_data_quality(with_dups)
    assert r.stats["duplicate_rows"] == 3
    assert "duplicate_rows" in codes(r)
    assert r.is_valid
    pd.testing.assert_frame_equal(with_dups, snapshot)  # input untouched
    assert len(with_dups) == len(valid_frame) + 3


def test_duplicates_by_class(valid_frame):
    dup = pd.concat([valid_frame, valid_frame.iloc[[0, 20]]], ignore_index=True)  # row 0 is fraud, 20 normal
    r = check_data_quality(dup)
    assert r.stats["duplicate_rows_by_class"] == {"1": 1, "0": 1}


def test_invalid_class_is_blocking_error(valid_frame):
    valid_frame.loc[0, "Class"] = 3
    r = check_data_quality(valid_frame)
    assert not r.is_valid
    assert "invalid_class_values" in {i.code for i in r.errors}
    # distribution only counts valid 0/1 values
    assert r.stats["class_counts"]["1"] == 4


def test_unexpected_and_missing_columns_are_errors(valid_frame):
    r = check_data_quality(valid_frame.drop(columns=["V9"]).assign(Foo=1))
    assert {"missing_columns", "unexpected_columns"} <= {i.code for i in r.errors}


def test_infinite_and_negative_values_warn(valid_frame):
    valid_frame.loc[0, "V1"] = np.inf
    valid_frame.loc[1, "Amount"] = -5.0
    r = check_data_quality(valid_frame)
    assert r.stats["infinite_values_by_column"] == {"V1": 1}
    assert r.stats["negative_amount_count"] == 1
    assert {"infinite_values", "negative_amount"} <= codes(r)


def test_single_class_warns(valid_frame):
    valid_frame["Class"] = 0
    r = check_data_quality(valid_frame)
    assert "single_class" in codes(r)
    assert r.stats["imbalance_ratio_normal_per_fraud"] is None


def test_non_numeric_column_does_not_crash_checks(valid_frame):
    valid_frame["V1"] = valid_frame["V1"].astype(str)
    r = check_data_quality(valid_frame)
    assert "invalid_dtype" in {i.code for i in r.errors}


def test_report_build_and_render(valid_csv, valid_frame):
    report = build_report(valid_frame, source_path=valid_csv)
    assert report["shape"] == {"rows": 50, "columns": 31}
    assert report["source"]["sha256"] == file_sha256(valid_csv)
    md = render_markdown(report)
    assert "Duplicate rows (reported only, NOT removed)" in md
    assert "Fraud rate" in md and "10.0%" in md
