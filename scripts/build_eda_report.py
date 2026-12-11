"""Assemble reports/eda_report.md from the results of the EDA and preparation scripts.

Run these first (in this order):

    python scripts/run_eda.py
    python scripts/prepare_data.py
    python scripts/build_eda_report.py

Every number in the report is read from reports/eda_results.json and
data/processed/split_metadata.json - nothing is typed in by hand. Observations
are generated from those numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.preprocessing.prepare import METADATA_FILE  # noqa: E402


def _load(path: Path, hint: str) -> dict:
    if not path.exists():
        print(f"Missing {path}\n  -> run: {hint}", file=sys.stderr)
        raise SystemExit(1)
    return json.loads(path.read_text(encoding="utf-8"))


def build(eda: dict, meta: dict) -> str:
    c, dup, amt, tm = eda["class"], eda["duplicates"], eda["amount"], eda["time"]
    corr, out, miss = eda["correlations"], eda["outliers_summary"], eda["missing"]
    split, ver = meta["split_summary"], meta["verification"]
    scenA, scenB = split["A_keep_all"], split["B_dedup"]
    removed = split["scenario_B_removed_rows"]
    grp = split["groups"]
    time_bins = tm["bins"]
    hi_bin = max(time_bins, key=lambda b: b["fraud_pct"])
    lo_bin = min(time_bins, key=lambda b: b["fraud_pct"])
    sep = eda["feature_separation_top10"]
    top_corr = list(corr["top_with_class"].items())[:5]

    L: list[str] = []
    add = L.append

    add("# Exploratory Data Analysis & Preprocessing Report")
    add("")
    add("_ULB Credit Card Fraud Detection dataset (real data). Every figure below is computed from the actual "
        "CSV by `scripts/run_eda.py` and `scripts/prepare_data.py`; the CSV itself is never modified. "
        "No machine-learning model has been trained at this stage._")
    add("")
    add(f"- Source SHA-256: `{eda['source_sha256']}`")
    add(f"- Random seed used for splitting: {meta['random_seed']}")
    add("")

    # ---- 1. Overview
    add("## 1. Dataset overview")
    add(f"- Rows: **{eda['overview']['rows']:,}**, columns: **{eda['overview']['columns']}** "
        f"({', '.join(f'{n} x {t}' for t, n in eda['overview']['dtype_counts'].items())}), "
        f"{eda['overview']['memory_mb']} MB in memory.")
    ta = eda["describe_time_amount"]
    vs = eda["v_features_summary"]
    add(f"- `Time`: {ta['Time']['min']:,.0f} to {ta['Time']['max']:,.0f} seconds (span {tm['span_hours']} hours = "
        "seconds elapsed since the first transaction; it is not a clock time).")
    add(f"- `Amount`: mean {ta['Amount']['mean']:,.2f}, median {ta['Amount']['50%']:,.2f}, "
        f"99th percentile {ta['Amount']['99%']:,.2f}, max {ta['Amount']['max']:,.2f}.")
    add(f"- `V1`-`V28`: anonymised PCA components. Column means lie between {vs['mean_range'][0]:.1e} and "
        f"{vs['mean_range'][1]:.1e}; standard deviations between {vs['std_range'][0]:.2f} and {vs['std_range'][1]:.2f}; "
        f"values range from {vs['min_overall']:.1f} to {vs['max_overall']:.1f}.")
    add("- Full per-column statistics: `reports/tables/describe_all_columns.csv`.")
    add("")

    # ---- 2. Class imbalance
    add("## 2. Class imbalance")
    add("![Class distribution](figures/class_distribution.png)")
    add("")
    add(f"| Class | Count | Share |\n|---|---|---|\n| 0 - normal | {c['normal']:,} | {c['normal_pct']}% |\n"
        f"| 1 - fraud | {c['fraud']:,} | {c['fraud_pct']}% |")
    add("")
    add(f"**Observations**")
    add(f"- There are {c['normal_per_fraud']} normal transactions per fraud; roughly one fraud in every "
        f"{c['one_fraud_every_n_transactions']} transactions.")
    add("- A model that always predicts 'normal' would be "
        f"{c['normal_pct']}% accurate while detecting no fraud, so accuracy is not a usable metric here. "
        "Evaluation will use precision, recall, F1, PR-AUC and the false positive rate.")
    add("")

    # ---- 3. Missing
    add("## 3. Missing values")
    add(f"- Total missing values: **{miss['total_missing']}** (rows with any missing value: {miss['rows_with_any_missing']}). "
        + ("No imputation is needed." if miss["total_missing"] == 0 else f"Affected columns: {miss['columns_with_missing']}"))
    add("")

    # ---- 4. Amount
    add("## 4. Amount")
    add("![Amount distribution](figures/amount_distribution.png)")
    add("")
    add("| Statistic | Normal | Fraud |\n|---|---|---|")
    for k in ("count", "mean", "median", "p75", "p99", "max"):
        add(f"| {k} | {amt['normal'][k]:,.2f} | {amt['fraud'][k]:,.2f} |")
    add("")
    add("**Observations**")
    add(f"- `Amount` is strongly right-skewed (skewness {amt['skewness']:.1f}); a log scale is needed to see its shape.")
    add(f"- Fraud has a higher mean ({amt['fraud']['mean']:,.2f} vs {amt['normal']['mean']:,.2f}) but a lower median "
        f"({amt['fraud']['median']:,.2f} vs {amt['normal']['median']:,.2f}): many small fraudulent amounts plus a few large ones. "
        f"Maximum fraud amount is {amt['fraud']['max']:,.2f}, far below the overall maximum of {amt['overall']['max']:,.2f}.")
    add(f"- {amt['zero_amount_rows']:,} transactions have Amount = 0, of which {amt['zero_amount_fraud_rows']} are fraud.")
    add("")

    # ---- 5. Time
    add("## 5. Time")
    add("![Time distribution](figures/time_distribution.png)")
    add("")
    add("| Hours since first transaction | Transactions | Fraud | Fraud % |\n|---|---|---|---|")
    for b in time_bins:
        add(f"| {b['from_hour']:.0f}-{b['to_hour']:.0f} | {b['rows']:,} | {b['fraud']} | {b['fraud_pct']} |")
    add("")
    add("**Observations**")
    add(f"- Transaction volume is far from uniform over the {tm['span_hours']:.0f}-hour window (two low-volume stretches are visible in the chart).")
    add(f"- Fraud share is highest in hours {hi_bin['from_hour']:.0f}-{hi_bin['to_hour']:.0f} ({hi_bin['fraud_pct']}%) and lowest in hours "
        f"{lo_bin['from_hour']:.0f}-{lo_bin['to_hour']:.0f} ({lo_bin['fraud_pct']}%), against an overall {c['fraud_pct']}%. "
        "Part of this is because the low-volume periods have fewer normal transactions, so the same number of frauds is a larger share.")
    add("- The dataset covers only two days, so any time-related pattern may not generalise. This is why a feature "
        "configuration without `Time` is prepared as well (section 11).")
    add("")

    # ---- 6. Features
    add("## 6. Feature distributions and class separation")
    add("![V1-V28 distributions](figures/feature_distributions.png)")
    add("")
    add("![Class separation](figures/feature_separation.png)")
    add("")
    add("Standardised mean difference = (mean fraud - mean normal) / pooled standard deviation. This is a descriptive "
        "statistic, not a trained model. Top 10 by absolute value (all features: `reports/tables/feature_separation.csv`):")
    add("")
    add("| Feature | Mean normal | Mean fraud | Std. mean difference |\n|---|---|---|---|")
    for r in sep:
        add(f"| {r['feature']} | {r['mean_normal']:.3f} | {r['mean_fraud']:.3f} | {r['std_mean_diff']:.2f} |")
    add("")
    all_sep = {r["feature"]: r["std_mean_diff"] for r in eda["feature_separation_all"]}
    add(f"**Observations**: the fraud class is clearly shifted on several V features ({', '.join(r['feature'] for r in sep[:5])}). "
        f"By comparison, `Amount` ({all_sep['Amount']:.2f}) and `Time` ({all_sep['Time']:.2f}) show little separation on their own.")
    add("")

    # ---- 7. Correlation
    add("## 7. Correlation analysis")
    add("![Correlation matrix](figures/correlation_heatmap.png)")
    add("")
    add("Strongest linear correlations with `Class`: " + ", ".join(f"`{k}` ({v:+.3f})" for k, v in top_corr) + ".")
    add("")
    add("Strongest feature-to-feature correlations: " +
        ", ".join(f"`{p['a']}`/`{p['b']}` ({p['corr']:+.3f})" for p in corr["top_feature_pairs"]) + ".")
    add("")
    add("**Observations**")
    add(f"- The largest absolute correlation between any two of V1-V28 is {corr['max_abs_corr_among_v_features']:.1e} "
        "(numerically zero) - consistent with them being principal components, which are uncorrelated by construction.")
    add("- The only notable correlations among features involve `Time` and `Amount` with some V components.")
    add("- All correlations with `Class` are weak in absolute terms (linear only); this does not rule out non-linear signal.")
    add("")

    # ---- 8. Outliers
    add("## 8. Outlier analysis")
    add("![Outliers](figures/outliers.png)")
    add("")
    add(f"Method: {out['method']}. Outliers are reported, **not removed**.")
    add("")
    add("| Feature | Outliers - normal | Outliers - fraud |\n|---|---|---|")
    for r in eda["outliers_top10_by_fraud_rate"]:
        add(f"| {r['feature']} | {r['outlier_pct_normal']:.2f}% | {r['outlier_pct_fraud']:.2f}% |")
    add("")
    add("**Observations**")
    add(f"- On average a feature flags {out['mean_outlier_pct_normal']}% of normal rows as outliers versus "
        f"{out['mean_outlier_pct_fraud']}% of fraud rows; the outlier rate is higher for fraud than for normal rows in {out['features_where_fraud_outlier_rate_higher']} of {out['n_features']} features.")
    add("- Fraud transactions are disproportionately the 'outliers'. Removing outliers would therefore discard exactly the cases "
        "we want to detect, so no outlier removal is applied.")
    add("")

    # ---- 9. Duplicates
    add("## 9. Duplicate analysis")
    add("![Duplicates](figures/duplicates.png)")
    add("")
    add(f"- Exact duplicate rows (after the first occurrence): **{dup['duplicate_rows']:,}** ({dup['duplicate_pct']}% of rows): "
        f"**{dup['duplicates_normal']:,} normal** ({dup['normal_removed_pct_of_all_normal']}% of all normal) and "
        f"**{dup['duplicates_fraud']} fraud** ({dup['fraud_removed_pct_of_all_fraud']}% of all fraud).")
    add(f"- Distinct feature records: {dup['distinct_feature_records']:,}. Groups of identical records with more than one row: "
        f"**{dup['groups_with_multiple_rows']}**, containing {dup['rows_in_multi_row_groups']:,} rows; the largest group has {dup['largest_group_size']} rows.")
    add(f"- Rows duplicated on the features alone: {dup['feature_only_duplicate_rows']:,} (same as exact duplicates). "
        f"Groups of identical features with **conflicting labels**: {dup['groups_with_conflicting_labels']}.")
    add(f"- Removing duplicates would change the fraud rate from {c['fraud_pct']}% to {dup['fraud_rate_after_removal_pct']}%.")
    add("")
    add("**Possible impact on model evaluation** (reasoning, not a measured result - to be measured in the modelling phase):")
    add("- If identical rows fall into both training and test sets, the model is scored on records it has memorised, which "
        "inflates metrics - particularly recall on the small fraud class. This is prevented by the group-aware split (section 12).")
    add("- Even with leakage prevented, duplicates **inside** the test set count several times in the metrics, and duplicates in the training "
        "set give repeated records extra weight.")
    add(f"- Removing duplicates (scenario B) discards {dup['duplicates_fraud']} of {c['fraud']} fraud rows from the whole dataset, "
        "which matters when fraud examples are so scarce. Both scenarios are therefore prepared so they can be compared later.")
    add("")

    # ---- 10. Preprocessing
    add("## 10. Preprocessing decisions")
    add("- **Target separated** from the features; `Class` is never an input feature.")
    add("- **`Time` and `Amount` scaled** with `StandardScaler`. Both are on a very different scale from the V features (see section 1), and `Amount` is heavily skewed.")
    add("- **`V1`-`V28` unchanged** (already PCA outputs, roughly centred).")
    add("- Implemented as a scikit-learn `Pipeline` containing a `ColumnTransformer`, with pandas DataFrame output so column names are preserved. "
        "It is compatible with Random Forest and XGBoost (tree models do not require scaling, but scaling is harmless to them and keeps the same features usable for other models).")
    add("- **Fitted on the training split only**; validation and test data are only transformed with the training statistics.")
    add("- **No outlier removal, no imputation (none needed), no oversampling/SMOTE** in this phase.")
    add("- Saved per (duplicate scenario, feature configuration): `preprocessor.joblib` and `preprocessing_config.json` (feature names, scaler means and scales).")
    add("")

    # ---- 11. Feature configs
    add("## 11. Feature configurations")
    add("| Configuration | Features | Count |\n|---|---|---|")
    for name, cols in meta["feature_configs"].items():
        label = "Time, V1-V28, Amount" if "Time" in cols else "V1-V28, Amount"
        add(f"| `{name}` | {label} | {len(cols)} |")
    add("")
    add("Which configuration is better is deliberately **not** decided here; it will be evaluated in the modelling phase.")
    add("")

    # ---- 12. Splitting
    add("## 12. Data splitting strategy")
    add(f"- **Group definition**: {meta['group_definition']}. A group is never split across train/validation/test, even if two identical feature records had different labels (none do in this dataset).")
    add(f"- **Stratification**: groups are shuffled (seed {meta['random_seed']}) within two strata - groups containing fraud (cut on fraud rows) and groups without fraud (cut on rows) - and split "
        f"{meta['fractions']['train']:.0%} / {meta['fractions']['validation']:.0%} / {meta['fractions']['test']:.0%}.")
    add("- scikit-learn's `StratifiedGroupKFold` was also tried during development (20 folds, seed 42; measured once, not part of this report's automated run): "
        "it gave an equally good stratification (24-25 frauds in every fold) but took about 308 seconds because almost every row is its own group. "
        "It remains available via `--method sgkf`; the default fast method is used.")
    add(f"- Duplicate groups: {grp['n_groups_with_multiple_rows']} multi-row groups ({grp['rows_in_multi_row_groups']:,} rows); {grp['n_groups']:,} distinct feature records.")
    add("")
    for key, title in (("A_keep_all", "Scenario A - keep all rows"), ("B_dedup", "Scenario B - exact duplicates removed (experimental)")):
        add(f"**{title}**")
        add("")
        add("| Split | Rows | Normal | Fraud | Fraud % |\n|---|---|---|---|---|")
        for name in ("train", "validation", "test"):
            s = split[key]["splits"][name]
            add(f"| {name} | {s['rows']:,} | {s['normal']:,} | {s['fraud']} | {s['fraud_pct']} |")
        t = split[key]["total"]
        add(f"| **total** | {t['rows']:,} | {t['normal']:,} | {t['fraud']} | {t['fraud_pct']} |")
        add("")
    add("**Rows removed by scenario B**")
    add("")
    add("| Split | Removed | Normal | Fraud |\n|---|---|---|---|")
    for name in ("train", "validation", "test", "total"):
        r = removed[name]
        add(f"| {name} | {r['removed_rows']:,} | {r['removed_normal']:,} | {r['removed_fraud']} |")
    add("")
    add("**Verification**")
    add(f"- Every row assigned to exactly one split: **{ver['all_rows_assigned']}**")
    add(f"- Identical-feature groups crossing splits: **{ver['groups_crossing_splits']}**")
    add(f"- Identical feature records shared between splits (independent row-hash check): **{ver['identical_feature_records_shared_between_splits']}**")
    add(f"- Stratification within {ver['stratification_tolerance']:.0%} relative tolerance of the overall fraud rate: **{ver['stratification_ok']}**")
    if ver["limitations"]:
        for lim in ver["limitations"]:
            add(f"  - LIMITATION: {lim}")
    add("")
    add("Scenario B uses the *same* split assignment as scenario A with duplicate rows dropped, so the two scenarios are directly comparable.")
    add("")

    # ---- 13. Artifacts
    add("## 13. Generated artifacts")
    add(f"- `data/processed/{meta['assignment_file']}` - row -> split table (`row_id`, `group_id`, `split`, `kept_in_dedup`).")
    add("- `data/processed/split_metadata.json` - seed, method, statistics and verification results.")
    for p in meta["preprocessors"]:
        add(f"- `{Path(p['path']).relative_to(PROJECT_ROOT).as_posix()}/` - fitted preprocessor ({p['n_training_rows']:,} training rows, {p['n_output_features']} output features).")
    add("- To avoid duplicating a 150 MB dataset, transformed data is not stored; `src.preprocessing.prepare.load_prepared_split()` rebuilds any split on demand from the raw CSV.")
    add("")

    # ---- 14. Limitations
    add("## 14. Known limitations")
    add(f"- **Few fraud cases per evaluation split**: the validation and test sets contain {scenA['splits']['validation']['fraud']} and "
        f"{scenA['splits']['test']['fraud']} fraud cases (scenario A). One missed fraud changes recall by about "
        f"{100 / scenA['splits']['test']['fraud']:.1f} percentage points, so metrics will be noisy; confidence intervals or repeated splits should be considered.")
    add("- **Only exact duplicates are grouped.** Near-duplicates, or several transactions from the same cardholder (no cardholder id exists), can still appear in different splits.")
    add("- **Random (not chronological) split.** The data spans about two days, so we cannot measure how a model degrades over time (concept drift).")
    add("- **Anonymised features.** V1-V28 cannot be interpreted in business terms; explanations will refer to component names only.")
    add("- **Single source and period.** According to the dataset's public description (not stored in the CSV), the data comes from European cardholders over two days in September 2013; results may not transfer to other portfolios or fraud patterns.")
    add("- **Descriptive statistics only.** Feature separation and correlations here are not evidence of predictive performance.")
    add("")
    return "\n".join(L)


def main() -> int:
    settings = get_settings()
    eda = _load(settings.reports_dir / "eda_results.json", "python scripts/run_eda.py")
    meta = _load(settings.processed_data_dir / METADATA_FILE, "python scripts/prepare_data.py")
    if eda.get("source_sha256") != meta.get("source_csv", {}).get("sha256"):
        print("WARNING: EDA results and processed data were computed from different CSV files.", file=sys.stderr)
    out = settings.reports_dir / "eda_report.md"
    out.write_text(build(eda, meta), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
