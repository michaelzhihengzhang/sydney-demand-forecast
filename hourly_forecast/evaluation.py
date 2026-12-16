"""Comparable weekly scores and auditable exports for the 2024 evaluation."""

import pandas as pd

from .algorithms import LABELS, PEAK_LABELS
from .features import DEFAULT_FEATURE_SET, FEATURE_SETS
from .forecasting import backtest, metrics
from .peaks import backtest_peaks

METHODS = LABELS | PEAK_LABELS
PEAK_MAE = "Peak MAE (MW)"
HOURLY_MAE = "Mean weekly hourly MAE (MW)"
TIME_MAE = "Peak time MAE (h)"
REGRESSORS = ("ridge", "forecast", "xgboost", "lightgbm")


def _hourly_run(hourly, feature_set):
    return backtest(hourly.actual_mw, start="2024-01-01", end="2024-12-23",
                    temperature=hourly.temp_c, feature_set=feature_set, compare=True, return_skipped=True)


def evaluate(hourly):
    """Use the full hourly feature set, retaining eligible issues with partial recent history."""
    weeks, skipped = _hourly_run(hourly, DEFAULT_FEATURE_SET)
    return weeks.join(backtest_peaks(hourly, weeks.index)), skipped


def common_weeks(*runs, methods=METHODS):
    """Use the same weeks for every model and scenario in a comparison."""
    required = ["actual_mw", *(f"{method}_mw" for method in methods)]
    common = runs[0].index
    for weeks in runs:
        common = common.intersection(weeks.dropna(subset=required).index)
    if common.empty:
        raise ValueError("No shared weeks for the requested comparisons.")
    return common


def feature_ablation(hourly, full_results):
    """Refit each cumulative feature set on identical weeks and reuse the main full-model run."""
    runs = {}
    for stage in FEATURE_SETS:
        runs[stage] = full_results if stage == DEFAULT_FEATURE_SET else _hourly_run(hourly, stage)[0]
    shared = common_weeks(full_results).intersection(common_weeks(*runs.values(), methods=LABELS))
    if shared.empty:
        raise ValueError("No common weeks between the main report and feature comparison.")

    reference = runs["base"].loc[shared]
    rows = []
    for stage, run in runs.items():
        sample = run.loc[shared]
        if not sample.actual_mw.equals(reference.actual_mw):
            raise ValueError("Actual weekly peaks must match across all feature sets.")
        scores = metrics(sample)
        for name in REGRESSORS:
            score = scores.loc[name]
            hourly_error = f"{name}_hourly_mae"
            rows.append({
                "feature_set": stage, "feature_count": len(FEATURE_SETS[stage]),
                "model": "histgb" if name == "forecast" else name, "weeks": len(shared),
                "hourly_mae_mw": score[HOURLY_MAE], "peak_mae_mw": score[PEAK_MAE],
                "peak_mape_pct": score["Peak MAPE (%)"], "peak_time_mae_h": score[TIME_MAE],
                "hourly_wins_vs_base": int((sample[hourly_error] < reference[hourly_error]).sum()),
            })
    summary = pd.DataFrame(rows)
    for target in ("hourly", "peak"):
        errors = summary[f"{target}_mae_mw"]
        grouped = errors.groupby(summary.model)
        summary[f"{target}_gain_vs_base_pct"] = 100 * (1 - errors / grouped.transform("first"))
        summary[f"{target}_gain_vs_previous_pct"] = 100 * (1 - errors / grouped.shift())
    return summary


def export_results(folder, monday, prediction, daily, peak, weeks, skipped, *, ablation=None):
    """Keep the original hourly and peak schemas. Also include skipped weeks in the audit file."""
    folder.mkdir(exist_ok=True, parents=True)
    stamp = pd.Timestamp(monday).date().isoformat()
    prediction.rename(columns={"forecast_mw": "histgb_mw"}).to_csv(
        folder / f"hourly_comparison_{stamp}.csv", float_format="%.2f")
    totals = pd.Series({"week_uncorrected": peak.raw_mw, "week": peak.peak_mw})
    pd.concat([daily.set_axis(daily.index.strftime("%Y-%m-%d")), totals]).rename_axis("period").rename(
        "peak_mw").to_csv(folder / f"peak_forecast_{stamp}.csv", float_format="%.2f")

    ledger = weeks.rename(columns=lambda col: col.replace("forecast_", "histgb_")).copy()
    ledger["status"] = "scored"
    ledger.loc[ledger.recent_missing_hours.gt(0), "status"] = "scored_with_gaps"
    ledger.loc[~ledger.index.isin(common_weeks(weeks)), "status"] = "partial_methods"
    audit = skipped.rename(columns={"missing_hours": "skipped_missing_hours"}).copy()
    audit["status"] = "skipped_" + audit.pop("reason")
    ledger = pd.concat([ledger, audit]).sort_index()
    ledger = ledger[["status"] + ledger.columns.drop("status").tolist()]
    ledger.to_csv(folder / "weekly_backtest_2024.csv", float_format="%.6f")
    if ablation is not None:
        ablation.to_csv(folder / "hourly_feature_ablation_2024.csv", index=False, float_format="%.6f")
