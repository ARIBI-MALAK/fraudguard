"""EDA statistics and charts (on small test frames)."""

import json

import numpy as np
import pytest

from src.data import eda
from src.data.schema import FEATURE_COLUMNS
from tests.helpers import make_frame

eda.use_headless_backend()


@pytest.fixture(scope="module")
def frame():
    return make_frame(n=600, n_fraud=30, seed=4)


def test_class_stats_are_computed_from_data(frame):
    s = eda.compute_class_stats(frame)
    assert s["fraud"] == int(frame["Class"].sum())
    assert s["normal"] == len(frame) - s["fraud"]
    assert s["fraud_pct"] == pytest.approx(100 * s["fraud"] / len(frame), abs=1e-3)
    assert s["normal_per_fraud"] == pytest.approx(s["normal"] / s["fraud"], abs=0.01)


def test_duplicate_stats_match_pandas(frame):
    d = eda.compute_duplicates(frame)
    mask = frame.duplicated()
    assert d["duplicate_rows"] == int(mask.sum())
    assert d["duplicates_fraud"] == int(frame.loc[mask, "Class"].sum())
    assert d["duplicates_normal"] + d["duplicates_fraud"] == d["duplicate_rows"]
    assert d["distinct_feature_records"] == len(frame) - int(frame.duplicated(subset=FEATURE_COLUMNS).sum())
    assert d["largest_group_size"] >= 18
    assert d["groups_with_conflicting_labels"] >= 1  # fixture contains one


def test_missing_stats(frame):
    broken = frame.copy()
    broken.loc[0, "V3"] = np.nan
    assert eda.compute_missing(frame)["total_missing"] == 0
    m = eda.compute_missing(broken)
    assert m["total_missing"] == 1 and m["columns_with_missing"] == {"V3": 1}


def test_feature_separation_is_sorted_and_complete(frame):
    sep = eda.compute_feature_separation(frame)
    assert set(sep["feature"]) == set(FEATURE_COLUMNS)
    assert sep["std_mean_diff"].abs().is_monotonic_decreasing


def test_feature_separation_finds_an_injected_signal():
    df = make_frame(n=1000, n_fraud=50, seed=1, with_duplicates=False)
    df.loc[df["Class"] == 1, "V5"] += 5.0
    assert eda.compute_feature_separation(df).iloc[0]["feature"] == "V5"


def test_correlation_with_class_excludes_target_itself(frame):
    c = eda.compute_correlations(frame)
    assert "Class" not in c["top_with_class"]
    assert c["matrix"].shape == (31, 31)


def test_outlier_rates_are_percentages(frame):
    o = eda.compute_outliers(frame)
    assert len(o) == 30
    assert o[["outlier_pct_all", "outlier_pct_normal", "outlier_pct_fraud"]].ge(0).all().all()
    assert o[["outlier_pct_all", "outlier_pct_normal", "outlier_pct_fraud"]].le(100).all().all()


def test_time_bins_cover_all_rows(frame):
    t = eda.compute_time_stats(frame, n_bins=8)
    assert sum(b["rows"] for b in t["bins"]) == len(frame)
    assert sum(b["fraud"] for b in t["bins"]) == int(frame["Class"].sum())


def test_eda_results_are_json_serialisable(frame):
    results = eda.eda_results(frame)
    json.dumps(results)  # must not raise
    assert results["class"]["fraud"] == int(frame["Class"].sum())


def test_eda_does_not_modify_the_data(frame):
    before = frame.copy()
    eda.eda_results(frame)
    assert frame.equals(before)


@pytest.mark.parametrize("name", list(eda.CHARTS))
def test_every_chart_is_saved_as_png(name, frame, tmp_path):
    plot_fn, filename = eda.CHARTS[name]
    fig = plot_fn(frame, save_to=tmp_path / filename)
    eda.plt.close(fig)
    saved = tmp_path / filename
    assert saved.exists() and saved.stat().st_size > 1000
    assert saved.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
